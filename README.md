# Real-time air sonar

**Python · SciPy · PyQt5 · PyQtGraph**

Estimate the distance to a reflector using an audible chirp and a microphone. The desktop app shows a rolling distance trace alongside the correlation peaks that explain each estimate. A synthetic mode lets you inspect the signal processing without audio hardware.

![Synthetic target moving between 0.48 and 1.16 metres, with the selected peak highlighted on the lower plot](docs/demo.png)

*Desktop app running on simulated echoes. The orange marker identifies the selected peak. The upper plot smooths the last three valid estimates.*

## Try it without a microphone

Use Python 3.10–3.12 in a fresh environment. Run these commands from the repository folder.

```bash
python -m pip install -r requirements.txt
python sonar.py
```

Click **Start**. The demo adds a delayed copy of the transmitted chirp to seeded Gaussian noise. Watch the peak move as the simulated reflector changes distance. Click **Stop** to freeze the trace or **Save CSV** to export the session.

## How the range estimate works

1. Generate a 100 ms linear chirp from 1 to 5 kHz, apply a Hann window and sample at 44.1 kHz.
2. Standardise the received and reference signals, then compute the absolute cross-correlation with SciPy.
3. Search the configured distance window (default 0.20–1.50 m). Use the median plus four median absolute deviations as the detection threshold. Once tracking begins, favour strong peaks near the last estimate.
4. Subtract the calibrated audio delay and convert the remaining lag to distance. The factor of two accounts for the outward and return paths.

```text
distance_m = sound_speed_m_s × (peak_lag_samples − offset_samples) / (2 × sample_rate_hz)
```

The default temperature is 21 °C. When detection fails, the display holds the previous estimate or starts at zero. Filter exported data by **valid = True** before analysing it.

## Live audio

```bash
python -m pip install -r requirements-live.txt
python sonar.py --live
```

On Linux, install the PortAudio runtime if required. Select the intended default input and output in your operating system. Start with low speaker volume. Click **Start** to play audible chirps and capture short microphone frames. Place a flat reflector at a measured distance. Once a stable peak appears, enter the known distance and click **Set current distance**. Check a second distance before relying on the reading.

The app processes frames locally in memory. It does not save audio or send measurements over the network. CSV export is manual and includes elapsed time, displayed distance, validity, raw lag and calibration offset. Keep private measurements outside the repository.

## Verification and limits

Run the [tests](test_sonar.py) with no audio hardware:

```bash
python -m unittest -v
```

The tests cover delayed echoes, silence, a known delay offset, demo isolation and a mock audio loopback. In the seeded single-echo test the [estimator](sonar.py) returned the following values.

| Simulated distance | Estimated distance |
|---:|---:|
| 0.30 m | 0.3003 m |
| 0.60 m | 0.6007 m |
| 1.20 m | 1.2014 m |

These values check sample-delay conversion in a controlled simulation. Physical accuracy remains unverified. Audio latency, direct speaker leakage, reflections and microphone processing can shift the selected peak. Calibration requires a detectable echo inside the search window. The strongest reflection may come from a different surface.
