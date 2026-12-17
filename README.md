# 🛡️ Project Panopticon: Intelligent Exam Proctoring

**EduGuard AI · Machine Learning Division · Capstone: Boss Level**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-time--series-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E?logo=scikitlearn&logoColor=white)
![Notebook](https://img.shields.io/badge/Deliverable-Jupyter%20Notebook-F37626?logo=jupyter&logoColor=white)
![Precision](https://img.shields.io/badge/Precision-92.7%25-brightgreen)
![Innocents accused](https://img.shields.io/badge/Innocent%20students%20accused-0%20%2F%2012-brightgreen)

> A time-series classifier that flags a student **only when it is highly certain**, so a sneeze, a keyboard glance or reading a question aloud no longer wrecks an academic career.

---

## 📖 The Scenario

Universities use EduGuard to monitor remote final exams through eye movements, background audio and system logs. The current system flags thousands of innocent students and the universities are threatening to cancel their contracts.

**Mission:** build a pipeline that detects genuine suspicious behaviour while mathematically minimising false accusations.

| Cost | Impact |
|---|---|
| ❌ False Negative (missed cheater) | Hurts exam integrity |
| 🚨 **False Positive (innocent student accused)** | **Destroys an academic career**, so this is what we optimise against |

---

## 🧭 Pipeline at a Glance

```mermaid
flowchart LR
    A[🎥 video_telemetry.csv<br/>1 row / sec / student] --> M
    B[🖱️ system_events.csv<br/>only when events happen] --> M
    M[⏱️ Trap 1<br/>merge_asof<br/>nearest second] --> C[🔧 Trap 2<br/>interpolate + ffill<br/>repair dropouts]
    C --> D[📈 Trap 3<br/>10s / 30s rolling<br/>features]
    D --> E[🌲 HistGradientBoosting<br/>class-weighted]
    E --> F[🎯 Trap 4<br/>predict_proba +<br/>precision-first threshold]
    F --> G[👩‍⚖️ Sustained-run rule<br/>≥ 8 s in a row]
    G --> H[📋 Human reviewer queue]
```

---

## 🪤 The Four Deadly Traps and How They're Solved

| # | Trap | Solution | Notebook section |
|---|---|---|---|
| 1 | **Asynchronous merge** (1 Hz video vs. irregular events) | `pd.merge_asof(direction="nearest", tolerance=1s, by="student_id")`, then per-second event counts | §2 |
| 2 | **Connection dropped** (blocks of `NaN`) | Linear interpolation for gaps ≤ 10 s; 3 s forward-fill then the student's own median for longer gaps; `is_missing` and `dropout_len` kept as features | §3 |
| 3 | **Micro-movement noise** | Trailing 10 s / 30 s rolling mean, max, std and sum features, plus an off-screen streak counter | §4 |
| 4 | **False accusations** | `predict_proba()` + a threshold tuned on a validation Precision-Recall curve (target ≥ 90% precision, with a 2-point safety margin) | §5–6 |

### 1️⃣ Asynchronous merge
A normal `merge` on timestamps finds **0 matches**. `merge_asof` snaps all **527 / 527** events to the nearest video second *of the same student*. Events are merged into the video timeline (not the reverse), so no event is duplicated onto two neighbouring seconds.

### 2️⃣ Connection dropped
Dropping `NaN` rows would shred the exam timeline, so the notebook repairs them instead. **30,735 missing sensor cells → 0, with 100% of rows kept.**

| Outage length | Strategy | Why |
|---|---|---|
| ≤ 10 s | Linear interpolation | A straight line is a fair estimate for short gaps |
| > 10 s | Forward-fill 3 s, then the student's own median | Never invent a long "gaze path"; fall back to an *innocent* baseline |

<p align="center"><img src="images/trap2_outage_repair.png" width="720" alt="Outage repair for the student with the longest dropout"></p>

### 3️⃣ Micro-movement noise
One second off-screen is a keyboard glance; fifteen seconds is a pattern. The model sees the *last 10 / 30 seconds*, not single frames.

| Group | Features |
|---|---|
| 👀 Gaze | `off_screen_mean_10`, `off_screen_mean_30`, `gaze_dev_mean_10`, `gaze_dev_max_10`, `off_streak` |
| 🗣️ Head | `yaw_abs_mean_10` |
| 🔊 Audio | `audio_mean_10` (whispering), `audio_max_10` (a sneeze is high max, low mean), `audio_std_10` |
| 🖱️ System events | `tab_switch_30`, `copy_paste_30` |
| 📡 Data quality | `missing_frac_10`, `dropout_len` |

<p align="center"><img src="images/trap3_noise_suppression.png" width="720" alt="Raw signal vs 10-second rolling mean for a cheating student"></p>

### 4️⃣ False accusations: replacing `.predict()`
`.predict()` silently uses a 0.50 cut-off, and class weighting inflates probabilities further, so "50%" does **not** mean "50% sure." Instead:

1. Train with `compute_sample_weight("balanced")` to handle the **~1.6% positive rate**.
2. Get `predict_proba()` scores.
3. Pick the **lowest threshold above which precision stays ≥ 92% for all higher thresholds** (monotone-safe, so one lucky spike can't set it), using the **validation** set only.
4. If no threshold can reach the target, default to 0.99 (flag nobody rather than accuse an innocent).

---

## 📊 Results (held-out test students)

| Metric (per second) | Default `.predict()` (0.50) | ✅ Panopticon threshold (0.956) |
|---|---:|---:|
| Precision | 0.731 | **0.927** |
| Recall | 0.966 | 0.903 |
| F1 | 0.832 | 0.915 |
| False positives (seconds) | 136 | **27** (−80%) |
| False negatives (seconds) | 13 | 37 |

**Trade-off accepted by design:** recall drops by about 6 points so that false accusations fall by 80%.

<p align="center"><img src="images/precision_recall_curve.png" width="860" alt="Precision-Recall curve with custom operating point"></p>

### 👩‍⚖️ Student-level outcome
A student is escalated to a human reviewer only if the model flags **≥ 8 consecutive seconds**.

| Policy | Innocent students accused | Cheaters escalated |
|---|---:|---:|
| Default `.predict()` | 2 / 12 | 8 / 8 |
| **Custom threshold + sustained rule** | **0 / 12** | **8 / 8** |

<p align="center"><img src="images/student_level_outcome.png" width="360" alt="Student-level confusion matrix"></p>

PR-AUC: **0.913** (validation) and **0.961** (test).

---

## 🧱 Design Principles

- 🕰️ **Causal features:** every rolling window is trailing, so the model could run live without seeing the future.
- 🧑‍🎓 **Split by student, not by row:** train 60% / validation 20% / test 20%, stratified by "is a cheater," so adjacent seconds of one student can't leak across sets.
- 🎚️ **Tune on validation, report on test:** the threshold never sees the test set.
- 🤝 **Humans stay in the loop:** the model only queues cases for review. Nobody is penalised automatically.

---

## 🚀 Getting Started

```bash
# 1. Clone and enter the project
git clone https://github.com/Vaibhavsable451/Project-Panopticon-Intelligent-Exam-Proctoring.git
cd Project-Panopticon-Intelligent-Exam-Proctoring

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebook top to bottom (optional)
jupyter notebook Project_Panopticon.ipynb
```

### 💬 Notebook-grounded assistant

The Streamlit frontend sends questions to a FastAPI backend. The backend retrieves
relevant source cells from `Project_Panopticon.ipynb` and calls Groq's
OpenAI-compatible Chat Completions API using `openai/gpt-oss-120b`. Retrieved
notebook context is capped at an estimated 6,000 tokens; the estimate uses four
characters per token, so it is a budget estimate rather than tokenizer output.

Set `GROQ_API_KEY` in the local `.env` file (copy `.env.example` if needed).
The `.env` file is ignored by Git; never commit your actual key.

```powershell
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY to your Groq API key
uvicorn api:app --reload
```

In another terminal, launch the frontend:

```powershell
streamlit run app.py
```

Optional environment settings are `GROQ_MODEL` (defaults to
`openai/gpt-oss-120b`), `GROQ_BASE_URL` (defaults to
`https://api.groq.com/openai/v1`), `NOTEBOOK_PATH` (defaults to the project
notebook), and `PANOPTICON_API_URL` (defaults to `http://127.0.0.1:8000`).
The API health check is available at `/health`.

For Streamlit Community Cloud, deploy the FastAPI backend as a separate web
service. Set `GROQ_API_KEY` in that backend service's environment, then add the
backend's public URL in the Streamlit app's **Settings → Secrets**:

```toml
PANOPTICON_API_URL = "https://your-public-api-host"
```

Confirm `https://your-public-api-host/health` responds before testing the chat.
The local `127.0.0.1` default only works when both services run on the same
machine; it does not point from Streamlit Cloud to your development computer.

For Render, connect this GitHub repository and create a Blueprint from
`render.yaml`. Set the newly rotated `GROQ_API_KEY` when prompted, deploy, and
copy the service's HTTPS URL into `PANOPTICON_API_URL` in Streamlit Secrets.
The free service may sleep when idle, so the first request can take longer.

### 📂 Project structure

```
project-panopticon/
├── Project_Panopticon.ipynb      # Notebook-based ML pipeline
├── api.py                        # FastAPI + Groq Chat Completions
├── app.py                        # Streamlit frontend
├── rag.py                        # Notebook source retrieval + context budget
├── render.yaml                   # Render FastAPI service configuration
├── requirements.txt
├── tests/
│   └── test_rag.py
├── README.md
├── images/                       # Plots shown in this README
├── precision_recall_curve.png    # Saved by the notebook
└── data/                         # Created on first run
    ├── video_telemetry.csv
    └── system_events.csv
```

### 🗃️ Data schema

| File | Columns | Granularity |
|---|---|---|
| `video_telemetry.csv` | `student_id`, `timestamp`, `gaze_x`, `gaze_y`, `head_yaw`, `head_pitch`, `audio_rms`, `label` | 1 row / second / student |
| `system_events.csv` | `student_id`, `timestamp`, `event_type` (`tab_switch` / `copy_paste`) | Only when an event occurs |

If these files are missing, the notebook **simulates** realistic data with the same schema: 100 students, 25-minute exams, benign look-alikes (sneezes, reading aloud, keyboard glances, thinking stares, stretching), random connection dropouts and about 35% cheaters. To use real data, drop in files with the same columns and everything downstream runs unchanged.

---

## ⚠️ Limitations and Next Steps

- **Results come from simulated data.** Real exam telemetry will be noisier, so re-validate the threshold before any deployment.
- **Calibration:** wrap the model in `CalibratedClassifierCV` for a literal "90% probability" meaning. The empirical-precision threshold used here already meets the business requirement directly.
- **Fairness audit:** before launch, measure false-positive rates by device type, bandwidth, lighting and accessibility needs (e.g. students who read aloud or have involuntary movements). `missing_frac_10` and `dropout_len` exist partly so poor connections aren't punished.
- **Production:** the features are causal, so the same logic can run as a streaming job with a 30-second buffer per student.

---

## 🧰 Tech Stack

`Python` · `pandas` · `NumPy` · `Matplotlib` · `scikit-learn` · `FastAPI` · `Streamlit` · `Groq`

---

<p align="center">Built for the <b>EduGuard AI</b> capstone · Precision first, because careers are on the line. 🎓</p>
