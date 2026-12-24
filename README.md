# Bayesian Behavioral Changepoint Detector

[![Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-GitHub_Pages-34d399?style=for-the-badge)](https://tanveerd1.github.io/bayesian-behavioral-changepoint-detector/)
[![GitHub Repo](https://img.shields.io/badge/Source_Code-GitHub-111827?style=for-the-badge&logo=github)](https://github.com/TanveerD1/bayesian-behavioral-changepoint-detector)
[![Python](https://img.shields.io/badge/Python-CPU--Only_NumPy%2FSciPy-38bdf8?style=for-the-badge)](requirements.txt)

- **Live Interactive Dashboard:** https://tanveerd1.github.io/bayesian-behavioral-changepoint-detector/
- **Repository:** https://github.com/TanveerD1/bayesian-behavioral-changepoint-detector

---

## Business Problem

Product, growth, and retention teams routinely monitor daily engagement KPIs with static thresholds or lagging monthly churn reports. That creates two costly blind spots:

1. **Delayed detection of structural shifts:** Macro product releases, pricing changes, or external shocks trigger abrupt or gradual regime shifts long before rolling monthly averages stabilize.
2. **Conflating macro shocks with individual churn:** Naive user-level anomaly alerts flood Customer Success teams with false alarms whenever a platform-wide event shifts the entire cohort's baseline.

This repository delivers a **pure NumPy/SciPy, CPU-only Bayesian & HMM monitoring pipeline** that detects cohort-level structural changepoints online, classifies latent behavioral regimes, and raises **cohort-detrended early-warning churn alerts** weeks before users go inactive.

---

## Bayesian & HMM Methodology

### 1. Bayesian Online Changepoint Detection (Adams & MacKay 2007)
- Models sequential cohort engagement with a **Normal-Inverse-Gamma (NIG)** conjugate prior and exact **Student-*t* predictive likelihoods** (`scipy.stats.t.logpdf`) evaluated entirely in log-space via `logsumexp`.
- Maintains the full `180 × 180` posterior run-length probability matrix `P(r_t | x_{1:t})` under a constant hazard rate `H = 1/45`.
- Because constant-hazard exact inference satisfies `P(r_t = 0 | x_{1:t}) ≡ H` identically, changepoints are extracted cleanly via:
  - Immediate one-step confirmation mass **`P(r_t = 1 | x_{1:t})`** for abrupt step shifts (Days 26 and 96).
  - Sharp **expected run-length collapse** (`E[r_{t-1}] - E[r_t]`) for gradual drift ramps (Day 136 *Fatigue Decay*).

### 2. 4-State Gaussian Hidden Markov Model (Pure NumPy/SciPy)
- Implements numerically stable **log-space Baum-Welch EM** (with multi-start quantile initialization, variance floor, and Dirichlet transition smoothing) and **Viterbi dynamic programming** decoding with zero external HMM dependencies (`hmmlearn` not required).
- States are ordered strictly by descending emission mean into the four canonical lifecycle regimes:
  1. **Onboarding Honeymoon Spike**
  2. **Stable Habit Plateau**
  3. **Sudden External Shock Drop**
  4. **Gradual Fatigue Decay**

### 3. Label-Free Cohort-Detrended User Early-Warning Alerts
- Across `N = 500` longitudinal users (`90,000` user-day observations), computes each user's daily residual relative to the **label-free daily median of all active users** (no target leakage from churn status).
- Estimates each user's personal baseline offset and robust scale (MAD) strictly from the Day 1–25 warm-up stabilization window, then scores online truncated NIG-BOCPD run-length resets coupled with sustained downward shift confirmation.

---

## Simulated Benchmark Results

Benchmark evaluated on a reproducible 180-day synthetic cohort (`seed = 42`, `N = 500` users, `140` churning with staggered pre-churn drift windows of 11–26 days):

| Component | Metric | Value | Notes |
| :--- | :--- | :---: | :--- |
| **BOCPD (H = 1/45)** | True vs. Detected Shifts | `D26, D96, D136` → **`D26, D96, D143`** | **0 false alarms** across 180 days |
| **BOCPD (H = 1/45)** | Detection Error (Abs) | **`2.33 days` MAE** (`max = 7 d`) | `Δ = 0d` (D26), `0d` (D96), `+7d` (D143) |
| **4-State Gaussian HMM** | Regime Recovery Accuracy | **`96.67%`** | Macro F1 = **`0.965`** (EM converged in 7 iters) |
| **User Early-Warning Alerts** | Precision / Recall / **F1** | **`90.9%` / `100.0%` / `0.952`** | `TP=140, FP=14, FN=0, TN=346` |
| **User Early-Warning Alerts** | Median Lead Time | **`14.0 days` before churn** | IQR: `9–18 days` |

### Learned HMM Regime Parameters

| State | Behavioral Regime | Learned Mean (`μ`) | Learned Std (`σ`) | Self-Transition `P(k→k)` |
| :---: | :--- | :---: | :---: | :---: |
| 0 | Honeymoon Spike | 77.90 | 2.31 | 0.960 |
| 1 | Habit Plateau | 55.60 | 1.13 | 0.986 |
| 2 | External Shock | 35.16 | 3.40 | 0.978 |
| 3 | Fatigue Decay | 19.09 | 5.01 | 0.976 |

---

## Visual Results

### BOCPD Cohort Engagement & Posterior Run-Length Matrix
![BOCPD Run-Length Heatmap](outputs/bocpd_run_length_heatmap.png)

### 4-State Gaussian HMM Regimes & User-Level Early-Warning Churn Alerts
![HMM Regimes and Churn Alerts](outputs/hmm_regimes_and_churn_alerts.png)

---

## Architecture Diagram

```mermaid
flowchart LR
    A["data/generate_synthetic_data.py<br/>180d × 500 users (seed=42)"] --> B["data/cohort_daily_series.csv"]
    A --> C["data/longitudinal_user_engagement.csv"]
    A --> D["data/ground_truth_regimes.csv"]

    B --> E["BOCPD Engine<br/>Adams & MacKay (2007)<br/>NIG + Student-t (log-space)"]
    B --> F["4-State Gaussian HMM<br/>Pure NumPy/SciPy EM + Viterbi"]
    C --> G["Cohort-Detrended<br/>Per-User NIG-BOCPD Alerts"]

    E --> H["outputs/<br/>PNG (1200×700) + Plotly HTML<br/>CSV · JSON · summary_report.md"]
    F --> H
    G --> H

    H --> I["docs/index.html<br/>Dark-Slate GitHub Pages Dashboard"]
```

---

## Data Provenance, Assumptions & Limitations

1. **Synthetic Data Provenance (`seed = 42`):** All engagement curves and user panels are synthetically generated in `data/generate_synthetic_data.py` with fixed random seed `42` to allow exact end-to-end verification against known ground-truth regime transitions (Days 26, 96, 136) and user-level staggered churn drift dates. No real customer PII is used.
2. **Conditional Independence & Gaussian Emission Assumptions:** Both the conjugate NIG-BOCPD model and the 4-state Gaussian HMM assume conditionally independent, roughly Gaussian observations within each regime. Real-world behavioral telemetry (e.g., counts, sessions, DAU ratios) often exhibits autocorrelation, heavy tails, or zero-inflation, which would warrant Poisson-Gamma, Negative Binomial, or AR(1) likelihood extensions.
3. **Constant Hazard Rate Sensitivity (`H = 1/45`):** Fixing a single constant hazard rate imposes a geometric prior over expected regime duration (`45` days). Lower `H` reduces false alarms during stable plateaus but increases detection delay on gradual transitions; higher `H` detects faint drifts faster at the expense of over-segmenting volatile periods.
4. **False-Alarm vs. Detection-Delay Trade-off:** In the user-level early-warning engine, requiring multi-day confirmation (`consecutive_down`, rolling negative z-score, and short-run Bayesian mass) intentionally sacrifices a few days of lead time to suppress spurious alerts from 1–2 day dips (keeping `FP = 14 / 360 = 3.9%`). Production teams should calibrate this threshold against retention-outreach unit economics.
5. **Seasonality & Calendar Detrending in Production:** The synthetic series omits weekday/weekend cycles, holidays, and marketing promos. Before deploying BOCPD or HMMs on live product logs, apply STL/Fourier or day-of-week baseline detrending so predictable Friday/Sunday dips are not flagged as structural regime shifts.

---

## Quickstart Commands

```powershell
# 1. Clone and enter repository
git clone https://github.com/TanveerD1/bayesian-behavioral-changepoint-detector.git
cd bayesian-behavioral-changepoint-detector

# 2. Install CPU-only dependencies
pip install -r requirements.txt

# 3. Generate reproducible synthetic data (180 days × 500 users)
python data/generate_synthetic_data.py

# 4. Run BOCPD, 4-State Gaussian HMM, early-warning churn alerting, and export visuals + docs/
python src/pipeline.py
```

Key generated artifacts:
- `outputs/bocpd_run_length_heatmap.png` & `.html`
- `outputs/hmm_regimes_and_churn_alerts.png` & `.html`
- `outputs/detected_changepoints.csv`
- `outputs/user_early_warning_alerts.csv`
- `outputs/summary_metrics.json` & `outputs/summary_report.md`
- `docs/index.html` (ready for GitHub Pages deployment from `/docs`)

---

*Built by [TanveerD1](https://github.com/TanveerD1) · SFU B.A. Psych · USIU-Africa B.Sc. Data Science*
