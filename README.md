# SignWear AI

**A wearable glove that translates sign language into emergency dispatch alerts — when the network is down, the lights are out, and there's no one around to interpret.**

> USAII Global AI Hackathon 2026 — Track: AI for Social Good / Hardware Innovation

Built by **Abdellah Slimani** (AI Architecture & Systems Integration), **Sami el Amraoui** (Hardware & Firmware), **Adam Alaouri** (UI/UX & Cloud), **Hala Mekkawi** (Biomedical Engineering & Outreach).

---

## The problem

When infrastructure collapses — earthquakes, floods, fires — Deaf and non-verbal individuals lose the two channels emergency services rely on most: voice calls and readable text typed under pressure. Studies cited in our research point to rescue delays of up to **+300%** for non-verbal individuals during the critical "golden hour." SignWear AI exists to close that gap: a glove that recognizes a distress gesture and turns it directly into a structured dispatch alert, with no phone, no app, and no intermediary required.

## What's in this repository

This repo is the **software / AI reference implementation** of SignWear AI: a full, runnable simulation of the sensor-to-dispatch pipeline, plus an interactive operator dashboard. It does not require the physical glove — synthetic sensor data stands in for the hardware so the concept can be evaluated, demoed, and extended by anyone with Python and a browser.

```mermaid
flowchart LR
    A[5x Flex Sensors\n+ 6-axis IMU] -->|raw, 200Hz| B[Signal Processing\nADC calib \u2192 drift removal \u2192 Kalman]
    B --> C[LSTM Classifier\nfrom-scratch NumPy]
    C --> D{Confidence\n\u2265 85%?}
    D -->|no| F[Tagged for\nhuman review]
    D -->|yes| H[Haptic pulse +\n3s hold/confirm]
    H -->|confirmed| E[Auto-dispatch\nGPS + BLE/LoRa, encrypted]
    H -->|not held| X[Discarded\nfalse-trigger]
    E --> G[Operator Console]
    F --> G
```

Two gates, not one: the **confidence gate** (model uncertain → flag for a
human instead of guessing) and the **user-confirmation gate** (model
confident, but the wearer must hold the gesture or press the glove's
physical button within 3 seconds before anything transmits — so a single
accidental high-confidence detection can't fire an alert with no human
intent behind it).

**Three ways to explore it:**

1. **Python simulation** (`simulation/`) — generates synthetic glove sensor data for 6 gesture classes, runs it through the same signal-processing stages described in the hardware spec, trains a sequence classifier, and applies the two-gate dispatch logic (confidence + user confirmation).
2. **Web dashboard** (`dashboard/` + `api/`) — a Flask-backed operator console with:
   - A **boot sequence** on load — a brief command-console initialization animation (click to skip).
   - A **live 3D glove visualization** (Three.js) — a jointed hand rig built from rounded cylinder "bones" and sphere "ball joints" (not flat boxes), with physically-based materials, soft hemisphere + rim lighting, and atmospheric fog for depth. When you trigger a gesture, the fingers actually bend joint-by-joint and the wrist tilts in sync with the simulated sensor data, with the flex-sensor strips lighting up cyan as each finger curls, set on a holographic grid platform. Drag to rotate, scroll to zoom.
   - A **haptic confirmation gate** — for any gesture above the 85% threshold, a "hold to confirm" countdown simulates the real glove's 3-second haptic-pulse confirmation window before the alert actually transmits.
   - **Synthesized audio cues** (Web Audio API, no sound files) — a rising chime on auto-dispatch, a soft tone for pending review / confirmation timeout, a click for UI interaction.
   - A **confidence gate gauge** and live sensor telemetry chart.
   - A **dispatch record** panel showing the structured alert payload — including a simulated GPS fix and an illustrative encrypted-payload preview — with a human-confirm button when the gesture falls below the 85% gate.
   - A **disaster scenario mode** — launches 4-6 independent simulated incidents across a stylized city map (zoned, with blocks and a river), each independently classified and dispatch-gated, for a real multi-incident "command center" view.
   - An **incident detail modal** — click any pin, scenario card, or history entry to see its full dispatch JSON and replay its gesture on the 3D glove.
   - A running **alert history log** for the session.
3. **ESP32-S3 firmware** (`firmware/`) — a structurally complete C++ skeleton (PlatformIO) implementing the same pipeline for real hardware: flex/IMU sampling, on-device Kalman smoothing, TFLite Micro inference, the confidence + haptic-confirmation gates, GPS, and LoRa transmission. **Not validated against physical hardware** — see `firmware/README.md` for exactly what that means before you flash it.

## Why a from-scratch NumPy LSTM?

The target deployment chip is an ESP32-S3 (512KB SRAM) — it will never run PyTorch or TensorFlow. Any production model has to be small and auditable. `simulation/lstm_numpy.py` implements the LSTM forward pass, backpropagation-through-time, and an Adam optimizer in plain NumPy, so the reference math is exactly what an embedded port would replicate in C/C++. No framework, no black box.

## Repository structure

```
signwear-ai/
├── simulation/
│   ├── sensor_simulator.py   # synthetic flex + IMU gesture generator (6 classes)
│   ├── signal_processing.py  # ADC calibration, drift removal, Kalman smoothing
│   ├── lstm_numpy.py         # from-scratch LSTM (forward/backward/Adam)
│   ├── dataset.py            # train/test split builder
│   ├── train.py              # trains the model, saves weights + report
│   ├── dispatch.py           # confidence + haptic-confirmation gates, GPS, encrypted preview
│   ├── pipeline.py           # end-to-end orchestration
│   └── cli_demo.py           # colored terminal demo
├── api/
│   └── server.py             # Flask backend, serves the dashboard + /api/simulate
├── dashboard/
│   ├── index.html, style.css, app.js   # operator console (dark/gold/cyan brand)
│   ├── hand3d.js                        # procedural 3D glove, driven by live sensor data
│   ├── audio.js                         # synthesized SFX (Web Audio API, no sound files)
│   └── assets/                          # logo marks
├── firmware/                  # ESP32-S3 C++ skeleton (PlatformIO) -- see firmware/README.md
│   ├── platformio.ini
│   ├── src/                   # main.cpp, config.h, kalman_filter.h, model_data.h
│   └── scripts/convert_model.py
├── models/                   # trained weights (lstm_weights.npz, norm_stats.npz)
├── results/                  # training_report.md + confusion_matrix.png
├── tests/
│   └── test_pipeline.py      # unittest suite (no pytest dependency needed)
├── requirements.txt
└── LICENSE
```

## Quickstart

```bash
git clone <your-repo-url>
cd signwear-ai
pip install -r requirements.txt

# 1. Train the gesture classifier (~3 seconds, pure NumPy)
python simulation/train.py

# 2. Try the terminal demo
python simulation/cli_demo.py --gesture FIRE
python simulation/cli_demo.py --gesture random

# 3. Launch the operator dashboard
python api/server.py
# then open http://localhost:5000
```

A pretrained model and training report are already committed under `models/` and `results/`, so the dashboard works immediately even before you run `train.py` yourself.

## Dashboard tour

| Panel | What it shows |
|---|---|
| **Boot sequence** | A short "system initializing" overlay on load — click anywhere to skip. |
| **Trigger a gesture** | Fire any of the 6 gesture classes, or a random one, against the trained model. |
| **Live gesture render** | A procedural 3D glove (Three.js) animates the actual finger-curl and wrist-motion data for that simulated gesture — not a canned animation, the same `(50, 11)` sensor frames feeding the classifier also drive the 3D pose, on a holographic grid platform. |
| **Confidence gate** | The classifier's top-class confidence on an arc gauge, with the 85% threshold marked. |
| **Haptic confirmation gate** | For gestures above 85% confidence, a "Hold to confirm" countdown (3s, with a pulsing 📳 icon) simulates the real glove's physical confirmation step before the alert transmits. Let it expire instead of clicking and watch the alert get cancelled. |
| **Dispatch record** | The structured alert payload — including a simulated GPS fix and an illustrative encrypted-payload preview once dispatched. Below the confidence gate, a "Confirm & dispatch" button stands in for the human-in-the-loop operator fallback (a separate gate from the haptic one above). |
| **Disaster scenario** | Launches 4-6 independent simulated incidents across a zoned city map (residential / industrial / riverfront) over a few seconds — a stress-test view of what an operator screen looks like during a real mass-casualty event. |
| **Incident detail modal** | Click any pin, scenario card, or history row to see the full JSON dispatch payload and replay that exact gesture on the 3D glove. |
| **Alert history** | Running log of every alert fired this session. |
| **Audio cues** | Synthesized chimes (Web Audio API, no audio files) mark auto-dispatch vs. pending-review outcomes. |

## The gesture vocabulary

| Gesture | Hand shape | Motion signature | Dispatch alert |
|---|---|---|---|
| `HELP` | Open hand, fingers spread | Slow lateral wave | General Distress |
| `FIRE` | Index + middle flicking | Sharp repeated jerks | Fire Emergency |
| `INJURED` | Closed fist, held | Static + tremor | Medical Emergency — Injury |
| `TRAPPED` | Thumb + pinky curled | Press-down then hold | Structural Entrapment |
| `FLOOD` | Loose, relaxed curl | Rolling pitch/roll | Flood / Water Rescue |
| `CALM` | Resting hand | Idle | *(no alert — negative class)* |

`CALM` exists specifically to validate that the system doesn't fire false alerts on an ordinary resting hand — a direct software test of the "zero tolerated false alert" design principle.

## The two safety gates

**Gate 1 — confidence:** the system never auto-dispatches below 85% confidence. Below that line, it always defers to a human operator rather than guessing.

**Gate 2 — haptic user confirmation:** even above 85%, a real distress signal isn't transmitted until the wearer holds the gesture or presses the glove's physical confirm button within a 3-second window (simulated in the dashboard as a "Hold to confirm" countdown). This is what stops one accidental high-confidence detection from firing an alert nobody actually meant to send.

```mermaid
flowchart TD
    P[LSTM output: class + confidence] --> Q{confidence >= 85%?}
    Q -- No --> S[PENDING_HUMAN_REVIEW\nstill forwarded, operator must confirm]
    Q -- Yes --> R{held / confirmed\nwithin 3s?}
    R -- No --> T[CONFIRMATION_TIMEOUT\nnothing transmitted]
    R -- Yes --> U[AUTO_DISPATCHED\nGPS + encrypted, sent via BLE/LoRa]
```

You can see all three outcomes live in the dashboard — trigger several gestures and watch the gauge, the confirm countdown, and the status badge react.

## Benchmark results

See [`results/training_report.md`](results/training_report.md) for the full report and confusion matrix.

**Read this carefully before quoting these numbers anywhere:** the current benchmark shows 100% test accuracy. That is expected, not impressive — `sensor_simulator.py` uses deterministic per-class motion templates, which makes the synthetic classes more separable than real signers ever would be. This number demonstrates that the *pipeline* (signal processing → LSTM → dispatch gate) is wired correctly end to end. It is **not** a real-world recognition accuracy claim. Replace the synthetic generator with real glove recordings across multiple signers before using any accuracy figure in a pitch deck or paper.

## Hardware this simulates

| Component | Spec |
|---|---|
| Flex sensors | 5x (thumb 75mm, index 95mm, middle 100mm, ring 95mm, pinky 80mm), 10kΩ → 45kΩ |
| IMU | 6-axis, ±4g accel, ±1000°/s gyro, 200Hz, 12-bit ADC |
| MCU | ESP32-S3, dual-core 240MHz, 512KB SRAM + 8MB PSRAM |
| Connectivity | BLE 5.2 (primary) + LoRa mesh, 10km fallback range |
| Textile | 85% ballistic nylon / 15% spandex |
| Battery | 1200mAh, 48h continuous wear, USB-C solar/dynamo recharge |

This repository's `simulation/` and `dashboard/` are the software counterpart to that hardware spec. `firmware/` now contains a structurally complete ESP32-S3 C++ skeleton implementing the same pipeline for real hardware — but it has not been validated against physical hardware in this repository; see `firmware/README.md` for exactly what that means.

## Roadmap

1. **Manufacturing & cost** — optimize textile and electronics for cost-controlled production.
2. **Regulatory compliance** — bring the device up to emergency-equipment standards for global deployment.
3. **Vision** — make gestural distress communication a recognized standard across emergency response systems worldwide.

## Disclaimer

This is a hackathon prototype. The dashboard and CLI demo run entirely on synthetic data and are not connected to any real emergency dispatch service. Do not use this software to make real safety decisions.

## License

MIT — see [LICENSE](LICENSE).
