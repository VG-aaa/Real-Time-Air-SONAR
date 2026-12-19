"""Acoustic ranging with synthetic echoes by default and optional live audio."""
import argparse
import csv
import sys
import time
import threading
from collections import deque

import numpy as np
from scipy.signal import chirp, correlate, find_peaks
from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg

# ============================================================
# Basic helper functions
# ============================================================


def sound_speed(temp_c=21.0):
    return 331.3 + 0.606 * float(temp_c)


def zscore(x):
    x = np.asarray(x, dtype=np.float64).flatten()
    x = x - np.mean(x)
    s = np.std(x)
    if s < 1e-9:
        return x
    return x / s


def distance_to_samples(distance_m, fs, temp_c=21.0):
    return int(round((2.0 * float(distance_m) / sound_speed(temp_c)) * fs))


def samples_to_distance(samples, fs, temp_c=21.0):
    return sound_speed(temp_c) * (float(samples) / fs) / 2.0


# ============================================================
# Air SONAR main system
# ============================================================


class AirSonarSystem(QtCore.QObject):
    data_ready = QtCore.pyqtSignal(dict)
    status_ready = QtCore.pyqtSignal(str)
    error_ready = QtCore.pyqtSignal(str)

    def __init__(self, live=False):
        super().__init__()

        # Audio parameters
        self.sample_rate = 44100
        self.channels = 1
        self.ping_duration = 0.10
        self.record_duration = 0.35
        self.ping_interval = 0.40
        self.amplitude = 0.10
        self.temp_c = 21.0

        # Chirp frequency: 1000-5000 Hz
        self.f0 = 1000
        self.f1 = 5000

        # Search range. For a 30 cm wall test, use 0.20-1.50 m.
        self.min_range_m = 0.20
        self.max_range_m = 1.50

        # Peak detection and smoothing
        self.threshold_factor = 4.0
        self.history = deque(maxlen=3)
        self.last_valid_distance = None
        self.last_raw_lag = None
        self.last_corr_data = None

        # Calibration: raw_lag - physical_echo_lag
        self.delay_offset_samples = 0.0
        self.calibrated = False

        self.running = False
        self.worker_thread = None

        self.live = live
        self.rng = np.random.default_rng(2026)
        self.frame = 0

    # --------------------------------------------------------
    # Signal generation
    # --------------------------------------------------------

    def generate_ping_signal(self):
        n = int(self.sample_rate * self.ping_duration)
        t = np.linspace(0, self.ping_duration, n, endpoint=False)

        ping = chirp(t, f0=self.f0, f1=self.f1, t1=self.ping_duration, method="linear")
        window = np.hanning(len(ping))
        ping = self.amplitude * ping * window
        return ping.astype(np.float32)

    # --------------------------------------------------------
    # Audio input/output
    # --------------------------------------------------------

    def synthetic_echo(self, ping, target_m, offset=0):
        """Return one delayed replica with additive noise, without audio I/O."""
        frame = self.rng.normal(0, 0.012, int(self.sample_rate * self.record_duration))
        start = offset + distance_to_samples(target_m, self.sample_rate, self.temp_c)
        frame[start:start + len(ping)] += 0.45 * ping
        return frame

    def play_and_record(self, ping_signal):
        if not self.live:
            target = 0.82 + 0.34 * np.sin(self.frame * 0.13)
            self.frame += 1
            return self.synthetic_echo(ping_signal, target)

        import sounddevice as sd
        n_record = int(self.sample_rate * self.record_duration)
        playback = np.zeros(n_record, dtype=np.float32)
        n = min(len(ping_signal), n_record)
        playback[:n] = ping_signal[:n]

        recorded = sd.playrec(
            playback,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocking=True,
        )
        sd.stop()
        return recorded[:, 0].astype(np.float32)

    # --------------------------------------------------------
    # Distance calculation
    # --------------------------------------------------------

    def calculate_distance(self, recorded_signal, ping_signal):
        self.last_raw_lag = None
        self.last_corr_data = None
        if len(recorded_signal) < len(ping_signal):
            return None

        ping_norm = zscore(ping_signal)
        recorded_norm = zscore(recorded_signal)

        # Cross-correlation / matched filtering
        corr = correlate(recorded_norm, ping_norm, mode="full", method="auto")
        corr = np.abs(corr) / max(len(ping_norm), 1)
        lags = np.arange(-len(ping_norm) + 1, len(recorded_norm))

        # Direct sound and very short delay are ignored.
        ignore_samples = int(0.001 * self.sample_rate)

        raw_min = int(round(self.delay_offset_samples + distance_to_samples(self.min_range_m, self.sample_rate, self.temp_c)))
        raw_max = int(round(self.delay_offset_samples + distance_to_samples(self.max_range_m, self.sample_rate, self.temp_c)))
        raw_min = max(raw_min, ignore_samples)
        raw_max = max(raw_max, raw_min + 10)

        mask = (lags >= raw_min) & (lags <= raw_max)
        if not np.any(mask):
            return None

        lag_window = lags[mask]
        corr_window = corr[mask]

        # Robust threshold: median + factor * MAD
        med = np.median(corr_window)
        mad = np.median(np.abs(corr_window - med)) + 1e-12
        height = med + self.threshold_factor * mad

        peak_distance = max(1, int(0.001 * self.sample_rate))
        peaks, props = find_peaks(corr_window, height=height, distance=peak_distance)

        if len(peaks) == 0:
            # If no peak passes the threshold, only accept the max if it is clearly above noise.
            max_idx = int(np.argmax(corr_window))
            if corr_window[max_idx] < height:
                self.last_corr_data = (lag_window, corr_window, None)
                return None
            chosen_idx = max_idx
        else:
            heights = props.get("peak_heights", corr_window[peaks])

            # If we already have a stable previous distance, prefer a nearby peak.
            if self.last_valid_distance is not None:
                previous_raw_lag = self.delay_offset_samples + distance_to_samples(
                    self.last_valid_distance, self.sample_rate, self.temp_c
                )
                peak_lags = lag_window[peaks]
                distance_error = np.abs(peak_lags - previous_raw_lag)
                normalized_height = heights / (np.max(heights) + 1e-12)
                score = distance_error - 30.0 * normalized_height
                chosen_idx = int(peaks[int(np.argmin(score))])
            else:
                # First detection: use the strongest peak inside the valid distance range.
                chosen_idx = int(peaks[int(np.argmax(heights))])

        raw_lag = int(lag_window[chosen_idx])
        echo_lag = raw_lag - self.delay_offset_samples

        if echo_lag <= ignore_samples:
            self.last_corr_data = (lag_window, corr_window, raw_lag)
            return None

        distance_m = samples_to_distance(echo_lag, self.sample_rate, self.temp_c)
        if not (self.min_range_m <= distance_m <= self.max_range_m):
            self.last_corr_data = (lag_window, corr_window, raw_lag)
            return None

        self.last_raw_lag = raw_lag
        self.last_corr_data = (lag_window, corr_window, raw_lag)
        return float(distance_m)

    # --------------------------------------------------------
    # Calibration
    # --------------------------------------------------------

    def calibrate_to_known_distance(self, known_distance_m):
        if self.last_raw_lag is None:
            return False, "No valid peak has been detected yet."

        expected_lag = distance_to_samples(known_distance_m, self.sample_rate, self.temp_c)
        self.delay_offset_samples = float(self.last_raw_lag - expected_lag)
        self.calibrated = True

        # Reset smoothing after calibration.
        self.history.clear()
        self.last_valid_distance = known_distance_m
        return True, f"Calibration set. Offset = {self.delay_offset_samples:.1f} samples."

    # --------------------------------------------------------
    # Worker loop
    # --------------------------------------------------------

    def start(self):
        if self.running:
            return
        self.running = True
        self.worker_thread = threading.Thread(target=self.worker_loop, daemon=True)
        self.worker_thread.start()

    def stop(self):
        self.running = False

    def worker_loop(self):
        self.status_ready.emit("Running")
        ping_signal = self.generate_ping_signal()

        while self.running:
            t0 = time.time()
            try:
                recorded_signal = self.play_and_record(ping_signal)
                distance = self.calculate_distance(recorded_signal, ping_signal)

                if distance is None:
                    # Keep previous value.
                    if self.last_valid_distance is None:
                        display_distance = 0.0
                        valid = False
                    else:
                        display_distance = self.last_valid_distance
                        valid = False
                else:
                    self.history.append(distance)
                    display_distance = float(np.median(np.asarray(self.history)))
                    self.last_valid_distance = display_distance
                    valid = True

                result = {
                    "time": time.time(),
                    "distance": display_distance,
                    "valid": valid,
                    "raw_lag": self.last_raw_lag,
                    "offset_samples": self.delay_offset_samples,
                    "calibrated": self.calibrated,
                    "frame_time": time.time() - t0,
                    "corr_data": self.last_corr_data,
                }
                self.data_ready.emit(result)

            except Exception as e:
                self.running = False
                self.error_ready.emit(str(e))
                break

            used = time.time() - t0
            sleep_time = max(0.05, self.ping_interval - used)
            time.sleep(sleep_time)

        self.status_ready.emit("Stopped")

    def close(self):
        self.stop()
        if self.worker_thread:
            self.worker_thread.join(timeout=1.0)


class AirSonarGUI(QtWidgets.QMainWindow):
    def __init__(self, live=False):
        super().__init__()
        self.setWindowTitle("Air SONAR  |  " + ("Live audio" if live else "Synthetic demo"))
        self.resize(1100, 650)
        pg.setConfigOption("foreground", "#A3BED5")
        self.setStyleSheet("QMainWindow {background: #F1F6FA} QLabel {color: #17354F} QPushButton {background: #246096; color: white; border-radius: 4px; padding: 7px} QPushButton:disabled {background: #CCD9E5; color: #3B5369} QDoubleSpinBox {padding: 4px}")

        self.sonar = AirSonarSystem(live)
        self.sonar.data_ready.connect(self.on_data)
        self.sonar.status_ready.connect(self.on_status)
        self.sonar.error_ready.connect(self.on_error)

        self.start_time = None
        self.x_data = []
        self.y_data = []
        self.log_rows = []

        self.build_ui()
        if not live:
            self.info_label.setText("Synthetic demo  •  No microphone or speaker access")
            self.cal_btn.setEnabled(False)
            self.known_box.setEnabled(False)

    def build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        panel = QtWidgets.QGroupBox("Control")
        panel.setFixedWidth(310)
        form = QtWidgets.QFormLayout(panel)

        self.min_box = QtWidgets.QDoubleSpinBox()
        self.min_box.setRange(0.05, 20.0)
        self.min_box.setValue(0.20)
        self.min_box.setSingleStep(0.05)
        self.min_box.setSuffix(" m")

        self.max_box = QtWidgets.QDoubleSpinBox()
        self.max_box.setRange(0.10, 25.0)
        self.max_box.setValue(1.50)
        self.max_box.setSingleStep(0.05)
        self.max_box.setSuffix(" m")

        self.amp_box = QtWidgets.QDoubleSpinBox()
        self.amp_box.setRange(0.05, 0.90)
        self.amp_box.setValue(0.10)
        self.amp_box.setSingleStep(0.05)

        self.known_box = QtWidgets.QDoubleSpinBox()
        self.known_box.setRange(0.05, 20.0)
        self.known_box.setValue(0.30)
        self.known_box.setSingleStep(0.05)
        self.known_box.setSuffix(" m")

        self.start_btn = QtWidgets.QPushButton("Start")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.clear_btn = QtWidgets.QPushButton("Clear")
        self.save_btn = QtWidgets.QPushButton("Save CSV")
        self.cal_btn = QtWidgets.QPushButton("Set current distance")

        self.stop_btn.setEnabled(False)

        self.start_btn.clicked.connect(self.start_sonar)
        self.stop_btn.clicked.connect(self.stop_sonar)
        self.clear_btn.clicked.connect(self.clear_plot)
        self.save_btn.clicked.connect(self.save_csv)
        self.cal_btn.clicked.connect(self.calibrate)

        self.status_label = QtWidgets.QLabel("Ready")
        self.distance_label = QtWidgets.QLabel("Distance: -- m")
        self.distance_label.setStyleSheet("font-size: 20px; font-weight: bold;")
        self.info_label = QtWidgets.QLabel("Use 0.20-1.50 m for 30 cm test.\nCalibrate at known 0.30 m first.")
        self.info_label.setWordWrap(True)

        form.addRow("Min range:", self.min_box)
        form.addRow("Max range:", self.max_box)
        form.addRow("Amplitude:", self.amp_box)
        form.addRow("Known distance:", self.known_box)
        form.addRow(self.start_btn, self.stop_btn)
        form.addRow(self.clear_btn, self.save_btn)
        form.addRow(self.cal_btn)
        self.status_label.setWordWrap(True)
        form.addRow(self.status_label)
        form.addRow(self.distance_label)
        form.addRow(self.info_label)

        plot_area = QtWidgets.QWidget()
        plot_layout = QtWidgets.QVBoxLayout(plot_area)

        self.plot = pg.PlotWidget(title="Real-time Air Sonar - Distance: -- meters")
        self.plot.setLabel("left", "Distance", units="meters")
        self.plot.setLabel("bottom", "Time", units="seconds")
        self.plot.setYRange(0, 2.5)
        self.plot.setXRange(0, 10)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setBackground("#13263b")
        self.curve = self.plot.plot(pen=pg.mkPen("#66CEFF", width=2), symbol="o", symbolSize=5, symbolBrush="#66CEFF")

        self.corr_plot = pg.PlotWidget(title="Cross-correlation peak view")
        self.corr_plot.setLabel("left", "Normalized correlation")
        self.corr_plot.setLabel("bottom", "Distance", units="m")
        self.corr_plot.setYRange(0, 1.05)
        self.corr_plot.showGrid(x=True, y=True, alpha=0.3)
        self.corr_plot.setBackground("#13263b")
        self.corr_curve = self.corr_plot.plot(pen=pg.mkPen("#66CEFF", width=2))
        self.peak_curve = self.corr_plot.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#FFB562")

        plot_layout.addWidget(self.plot, stretch=3)
        plot_layout.addWidget(self.corr_plot, stretch=2)

        layout.addWidget(panel)
        layout.addWidget(plot_area, stretch=1)

    def apply_parameters(self):
        self.sonar.min_range_m = float(self.min_box.value())
        self.sonar.max_range_m = float(self.max_box.value())
        self.sonar.amplitude = float(self.amp_box.value())
        if self.sonar.max_range_m <= self.sonar.min_range_m:
            self.sonar.max_range_m = self.sonar.min_range_m + 0.1
            self.max_box.setValue(self.sonar.max_range_m)

    def start_sonar(self):
        self.apply_parameters()
        self.sonar.history.clear()
        self.sonar.start()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText("Running")

    def stop_sonar(self):
        self.sonar.stop()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("Stopping...")

    def clear_plot(self):
        self.start_time = None
        self.x_data.clear()
        self.y_data.clear()
        self.log_rows.clear()
        self.curve.setData([], [])
        self.corr_curve.setData([], [])
        self.peak_curve.setData([], [])
        self.distance_label.setText("Distance: -- m")
        self.sonar.history.clear()
        self.sonar.last_valid_distance = None
        self.sonar.last_raw_lag = None

    def calibrate(self):
        known = float(self.known_box.value())
        ok, msg = self.sonar.calibrate_to_known_distance(known)
        self.info_label.setText(msg)
        if ok:
            self.status_label.setText("Calibrated")

    def save_csv(self):
        if not self.log_rows:
            QtWidgets.QMessageBox.information(self, "Save CSV", "No data to save.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save CSV", "air_sonar_log.csv", "CSV Files (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["time_s", "distance_m", "valid", "raw_lag", "offset_samples"])
            writer.writeheader()
            writer.writerows(self.log_rows)
        QtWidgets.QMessageBox.information(self, "Save CSV", f"Saved:\n{path}")

    def on_data(self, result):
        if self.start_time is None:
            self.start_time = result["time"]
        t = result["time"] - self.start_time
        d = float(result["distance"])

        self.x_data.append(t)
        self.y_data.append(d)
        while self.x_data and self.x_data[-1] - self.x_data[0] > 120:
            self.x_data.pop(0)
            self.y_data.pop(0)

        self.curve.setData(self.x_data, self.y_data)
        self.plot.setXRange(0, max(10, self.x_data[-1] + 5))
        self.plot.setYRange(0, self.sonar.max_range_m + 0.1)
        self.plot.setTitle(f"Real-time Air Sonar - Distance: {d:.2f} meters")
        self.distance_label.setText(f"Distance: {d:.3f} m")

        self.log_rows.append({
            "time_s": t,
            "distance_m": d,
            "valid": result["valid"],
            "raw_lag": result["raw_lag"],
            "offset_samples": result["offset_samples"],
        })

        corr_data = result.get("corr_data")
        if corr_data is not None:
            lag_window, corr_window, raw_lag = corr_data
            if len(corr_window) > 0:
                # Convert raw lag axis to calibrated distance axis.
                distance_axis = [samples_to_distance(lag - self.sonar.delay_offset_samples, self.sonar.sample_rate, self.sonar.temp_c) for lag in lag_window]
                corr_display = corr_window - np.min(corr_window)
                corr_display = corr_display / (np.max(corr_display) + 1e-12)
                self.corr_curve.setData(distance_axis, corr_display)
                self.corr_plot.setXRange(self.sonar.min_range_m, self.sonar.max_range_m)
                if raw_lag is not None:
                    peak_distance = samples_to_distance(raw_lag - self.sonar.delay_offset_samples, self.sonar.sample_rate, self.sonar.temp_c)
                    peak_index = int(np.argmin(np.abs(lag_window - raw_lag)))
                    peak_y = float(corr_display[peak_index])
                    self.peak_curve.setData([peak_distance], [peak_y])
                else:
                    self.peak_curve.setData([], [])

        if result["valid"]:
            self.status_label.setText("Running | valid echo")
        else:
            self.status_label.setText("Running | no new peak, keeping last value")

    def on_status(self, text):
        self.status_label.setText(text)
        if text == "Stopped":
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)

    def on_error(self, text):
        self.status_label.setText("Error")
        self.info_label.setText(text)
        print(text)

    def closeEvent(self, event):
        self.sonar.close()
        event.accept()


# ============================================================
# Main
# ============================================================


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use speaker and microphone after Start")
    args = parser.parse_args()
    app = QtWidgets.QApplication([sys.argv[0]])
    pg.setConfigOptions(antialias=True)
    gui = AirSonarGUI(args.live)
    gui.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
