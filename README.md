# Bayesian Behavioral Changepoint Detector

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/bayesian-behavioral-changepoint-detector/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/bayesian-behavioral-changepoint-detector](https://github.com/TanveerD1/bayesian-behavioral-changepoint-detector)

### Quick-Jump Table of Contents
- [2. TL;DR Executive Summary (30-Second Read)](#2-tldr-executive-summary-30-second-read)
- [3. The Real-World Business Problem (In Plain English)](#3-the-real-world-business-problem-in-plain-english)
- [4. The Psychology Behind Human Behavior Here](#4-the-psychology-behind-human-behavior-here)
- [5. Data Science Translated (Zero-Jargon Dictionary)](#5-data-science-translated-zero-jargon-dictionary)
- [6. Step-by-Step Pipeline Walkthrough (Input → Output)](#6-step-by-step-pipeline-walkthrough-input--output)
- [7. Visual Results & "How to Read Every Chart" Guide](#7-visual-results--how-to-read-every-chart-guide)
- [8. Benchmark Results & Concrete ROI Impact](#8-benchmark-results--concrete-roi-impact)
- [9. Data Provenance, Honest Limitations & 3-Command Quickstart](#9-data-provenance-honest-limitations--3-command-quickstart)

---

## 2. TL;DR Executive Summary (30-Second Read)

- **What it is:** An automated early-warning radar that spots *the exact day* your whole user base shifts behavior (such as a sudden drop after a bad product update or gradual fatigue), labels what lifecycle phase the product is in, and flags *individual customers* headed toward cancellation—without spamming your team during platform-wide events.
- **Who it is for:** CEOs, VP of Product, Customer Success Directors, Retention Teams, and NGO Program Managers monitoring recurring user, subscriber, or beneficiary engagement over time.
- **What goes in:** Two CSV spreadsheets covering 180 days across 500 users (`data/cohort_daily_series.csv` for daily group averages and `data/longitudinal_user_engagement.csv` for 90,000 individual user-day rows).
- **What comes out:** A dated log of platform-wide regime shifts (`outputs/detected_changepoints.csv`), a per-user churn-risk alert list (`outputs/user_early_warning_alerts.csv`), an interactive dashboard (`docs/index.html`), two static executive charts (`outputs/*.png`), and summary reports (`outputs/summary_metrics.json`, `outputs/summary_report.md`).
- **Bottom-line business impact:** Detects major shifts in **2.33 days average error** (exact **0-day delay** on abrupt drops, **0 false alarms** over 180 days), classifies product phases at **96.7% accuracy**, and catches **100.0% of churning users (140/140)** with a **median 14.0-day head start** before they cancel (only 14 false alarms out of 360 healthy users, `F1 = 0.952`).

---

## 3. The Real-World Business Problem (In Plain English)

Teams tracking daily product metrics or customer health run straight into two expensive blind spots:

1. **Monthly averages discover trouble far too late:** By the time a monthly retention report turns red, customers have already disengaged and started cancelling. Relying on lagging reports means teams diagnose fires weeks after the spark.
2. **Naive customer alerts cry wolf whenever the whole platform dips:** Suppose a pricing change, server outage, or seasonal slowdown drops *everyone's* activity by 15 points on Tuesday. A basic alert tool lights up 400 accounts as "high churn risk" all at once—burying your Customer Success team in false alarms so they miss the handful of accounts quietly slipping away before their renewal date.

This engine solves both problems together: it **spots macro shifts in real time**, names the behavioral phase your cohort is experiencing, and **subtracts the macro trend** before flagging individual accounts so outreach goes strictly to truly at-risk customers.

---

## 4. The Psychology Behind Human Behavior Here

Human engagement rarely moves in straight lines—it progresses through recognizable psychological phases, all four of which appear in this 180-day benchmark:

1. **Onboarding Honeymoon Spike (Days 1–25, avg score `77.9`):**
   - *Psychology:* **Novelty Effect & Exploration.** New users explore enthusiastically right after signup, creating artificially high early usage that naturally cools off once curiosity fades. Confusing honeymoon activity with permanent loyalty leads to wildly optimistic forecasts.
2. **Stable Habit Plateau (Days 26–95, avg score `55.6`):**
   - *Psychology:* **Habit Formation & Routine Stability.** Once novelty ends, retained users lock into predictable routines with very tight variance (`std = 1.12`). Changes away from this steady baseline are high-signal warnings.
3. **Sudden External Shock (Days 96–135, avg score `35.2`):**
   - *Psychology:* **Disruption & Loss of Trust.** A sudden friction event (pricing shock, breaking redesign, outage, or competing launch) knocks *the entire cohort* down overnight with noticeably choppier day-to-day behavior (`std = 3.40`).
4. **Gradual Fatigue Decay (Days 136–180, avg score `19.1`):**
   - *Psychology:* **Eroding Motivation & Quiet Quitting.** Unlike a sudden shock, fatigue creeps in slowly—day after day of slightly shorter sessions and higher variance (`std = 5.03`). Humans rarely notice a 1-point daily slide until morale has already collapsed.

---

## 5. Data Science Translated (Zero-Jargon Dictionary)

**Everyday Analogy:** Picture a building's smart smoke & thermostat system. **BOCPD** is the alarm checking every single day whether the room's temperature pattern just reset to a brand-new baseline. The **4-State HMM** is the status screen labeling the room as *"Overheated Launch"*, *"Comfortable Cruise"*, *"Broken Window"*, or *"Slowly Freezing"*. And **Cohort-Detrended Alerting** checks whether *one specific apartment* is freezing *even relative to all its neighbors*—so it doesn't blame a broken heater on every tenant during a city-wide cold snap.

| Technical Term | Plain-English Meaning | Why It Matters Financially |
| :--- | :--- | :--- |
| **BOCPD (Bayesian Online Changepoint Detection)** | A live day-by-day detector that measures the chance a brand-new behavior pattern just started today. | Catches abrupt drops on **Day 0** (`0-day error` on D26 & D96) and gradual slides within a week (`+7d` on D136) with **0 false alarms**. |
| **Run Length (`r_t`)** | How many consecutive days the current pattern has been running steady. | A sudden drop in run length (e.g., from `67` days straight down to `1` day) is unmistakable proof that something changed. |
| **Constant Hazard Rate (`H = 1/45`)** | Your baseline expectation of roughly how often a major shift happens (about once every 45 days here). | Tunes the balance between catching subtle problems fast and avoiding jumpy false alarms during normal noise. |
| **Normal-Inverse-Gamma (NIG) / Student-*t*** | Fast probability math that tracks both the average *and* spread of daily engagement—even with very few days of new data. | Runs purely on standard CPU hardware in milliseconds without black-box deep learning or GPUs. |
| **4-State Gaussian HMM (Baum-Welch + Viterbi)** | A timeline-labeling model that sorts every day into one of four recurring phases while remembering which phases typically follow one another. | Reaches **96.7% phase accuracy** (174/180 days correct) so leadership tracks product health in plain labels, not raw jagged lines. |
| **Cohort-Median Detrending** | Subtracting the *daily average/median of all active users* from each individual user's score before testing for churn. | Eliminates mass false alarms during platform-wide events—keeping false positives down to just **3.9%** (`14 / 360`). |
| **Lead Time Before Churn** | How many days *before* a customer actually cancels the system raises a warning flag. | A **14.0-day median head start** gives Customer Success two full weeks to intervene and save the account. |

---

## 6. Step-by-Step Pipeline Walkthrough (Input → Output)

```mermaid
flowchart LR
    A1["cohort_daily_series.csv<br/>(180 daily rows)"] --> B["BOCPD Engine<br/>Run-length resets<br/>H = 1/45"]
    A1 --> C["4-State Gaussian HMM<br/>Baum-Welch + Viterbi<br/>(Pure NumPy/SciPy)"]
    A2["longitudinal_user_engagement.csv<br/>(90,000 user-day rows)"] --> D["Cohort-Median Detrending<br/>+ Per-User NIG-BOCPD<br/>Early-Warning Alerts"]
    B --> E["detected_changepoints.csv<br/>& bocpd_run_length_heatmap.png"]
    C & D --> F["user_early_warning_alerts.csv<br/>& hmm_regimes_and_churn_alerts.png"]
    B & C & D --> G["summary_metrics.json,<br/>summary_report.md & docs/"]
```

1. **Step 1 — Ingest Two Time-Series Tables:**
   - `data/cohort_daily_series.csv` (`180` rows): `day`, `cohort_engagement_score`, `all_users_mean_engagement`, `cohort_std`, `cohort_median`, `active_users`, `est_daily_sessions_per_100`, and ground-truth labels (`true_regime_id`, `true_regime_name`, `is_true_changepoint`) used only for grading accuracy.
   - `data/longitudinal_user_engagement.csv` (`90,000` rows = `500` users × `180` days): `user_id`, `day`, `engagement_score`, `is_active`, `global_regime_id`, plus ground-truth evaluation columns (`will_churn`, `drift_start_day`, `churn_day`).
2. **Step 2 — Run Live Cohort Changepoint Detection (`BOCPD`):** Reads one day at a time and updates the full `180 × 180` posterior probability grid of how long the current regime has lasted. Flags abrupt shifts using immediate reset mass `P(r_t = 1)` and gradual drifts using sharp drops in expected run length `E[r_t]`.
3. **Step 3 — Decode Lifecycle Phases (`4-State HMM`):** Fits 4 Gaussian regimes via pure NumPy/SciPy EM (converges in just **7 iterations**) and uses Viterbi decoding to assign each of the 180 days to *Honeymoon Spike*, *Habit Plateau*, *External Shock*, or *Fatigue Decay*.
4. **Step 4 — Strip Macro Shocks & Flag Individual Churners:** Computes each user's daily gap versus the *label-free* population median of all active users (never peeking at who actually churns). Learns each user's personal normal level during the Day 1–25 warm-up, then watches for sustained downward drift using per-user BOCPD resets.
5. **Step 5 — Export Executive Deliverables (`outputs/`):**
   - `outputs/detected_changepoints.csv` — Exact true vs. detected shift days, error in days, reset probabilities, and run-length collapse stats.
   - `outputs/user_early_warning_alerts.csv` — Alert day, outcome (`TP`/`FP`/`FN`/`TN`), lead time before churn, and lag after drift started for all 500 users.
   - `outputs/bocpd_run_length_heatmap.png` & `.html` — Static and interactive cohort-shift radar charts.
   - `outputs/hmm_regimes_and_churn_alerts.png` & `.html` — Static and interactive lifecycle-phase and early-warning lead-time charts.
   - `outputs/summary_metrics.json` & `outputs/summary_report.md` — Verified precision, recall, F1, HMM parameters, and confusion matrix.

---

## 7. Visual Results & "How to Read Every Chart" Guide

### Chart 1: BOCPD Cohort Engagement & Posterior Run-Length Matrix

![BOCPD Run-Length Heatmap](outputs/bocpd_run_length_heatmap.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Top panel:* **Horizontal axis** = Day (`1` to `180`). **Vertical axis** = Cohort Engagement Index (`0` = completely inactive, `100` = peak engagement).
  - *Bottom panel (Heatmap):* **Horizontal axis** = Day (`1` to `180`). **Vertical axis** = Run Length `r_t` (how many consecutive days the current pattern has lasted without resetting). Color shows probability intensity on a log scale (**dark purple/black** = high certainty; **pale yellow** = near zero).
- **What to Look For:**
  - *Top panel colored zones & lines:* Four shaded lifecycle phases (*green* Honeymoon, *blue* Habit Plateau, *amber* External Shock, *pink* Fatigue Decay). Compare **gray dashed lines** (true shifts: Days `26`, `96`, `136`) against **green dotted lines** (model detections: **`D26 Δ=+0d`**, **`D96 Δ=+0d`**, **`D143 Δ=+7d`**). Zero stray green lines appear anywhere else!
  - *Bottom panel "sawtooth" collapses:* Watch the bright **sky-blue line (`Expected Run Length`)** climb smoothly upward like a ramp for 25 days, then **crash vertically straight to `0` on Day 26**, climb for 70 days, **crash straight to `0` on Day 96**, and break sharply again around **Day 143** as gradual fatigue overwhelms the old regime.
- **Business Decision Rule:**
  - **Vertical cliff drop to near zero (`D26`, `D96`):** Treat as an **abrupt structural shift**—immediately audit recent product releases, pricing updates, outages, or marketing-channel mix changes from that exact day.
  - **Multi-day downward bend (`D143`):** Treat as **gradual fatigue decay**—schedule win-back campaigns, onboarding refreshes, or product-value audits before decline accelerates.

---

### Chart 2: 4-State Gaussian HMM Regimes & User-Level Early-Warning Churn Alerts

![HMM Regimes and Churn Alerts](outputs/hmm_regimes_and_churn_alerts.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Top-left panel:* **Horizontal axis** = Day (`1` to `180`). **Vertical axis** = Engagement Index (`0–100`).
  - *Bottom-left alignment bar:* **Horizontal axis** = Day (`1` to `180`). Two stacked strips comparing **True** lifecycle phase (top bar) vs. **HMM Viterbi** decoded phase (bottom bar).
  - *Right panel (Lead-Time Histogram):* **Horizontal axis** = Lead Time Before Churn in days (`0` to `~27` days). **Vertical axis** = Number of flagged churning users (`TP = 140`).
- **What to Look For:**
  - *Left panels:* Shaded phase colors (**green** `μ=77.9`, **blue** `μ=55.6`, **amber** `μ=35.2`, **red** `μ=19.1`) match the true timeline almost pixel-for-pixel (**`96.7%` accuracy**, `Macro F1 = 0.965`). The *only* minor difference sits at Days `136–141`, where the first 6 days of gradual Fatigue Decay still sit close enough to External Shock before flipping cleanly to red.
  - *Right panel green bars & scorecard:* All **140/140 real churners** are caught **strictly before they churn** (`Recall = 100.0%`, `FN = 0`), with only `14` retained users falsely flagged (`Precision = 90.9%`, `F1 = 0.952`). The **black dashed vertical line** marks the **`14.0-day` median lead time** (half of alerts arrive between **9 and 18 days early**).
- **Business Decision Rule:**
  - **Route flagged accounts (`alerted = 1` in `user_early_warning_alerts.csv`) into a 14-day save playbook immediately:** personal check-in, usage review, or targeted enablement offer while the customer is still active.
  - **Trust individual alerts even during macro dips:** Because alerts are cohort-detrended, a flag means *"this customer is dropping significantly faster than their peers"*—not merely *"Tuesday was a slow day for everybody."*

---

## 8. Benchmark Results & Concrete ROI Impact

All metrics below are verified directly against `outputs/summary_metrics.json` (`180` days, `N = 500` users, `140` churners, `360` retained).

### Cohort Detection & Regime Recovery

| Engine | Metric | Exact Verified Result | Notes |
| :--- | :--- | :---: | :--- |
| **BOCPD (`H = 1/45`)** | True vs. Detected Shifts | `D26, D96, D136` → **`D26, D96, D143`** | **0 false alarms** across 180 days |
| **BOCPD (`H = 1/45`)** | Mean / Max Detection Error | **`2.33 days`** MAE (`max = 7 d`) | `Δ = 0d` (D26), `0d` (D96), `+7d` (D143) |
| **4-State Gaussian HMM** | Phase Recovery Accuracy | **`96.67%`** (`174 / 180` days) | Macro F1 = **`0.9647`** (converged in `7` iters) |

### Learned HMM Lifecycle Phases (`outputs/summary_metrics.json`)

| State | Behavioral Regime | Learned Mean (`μ`) | Learned Std (`σ`) | Self-Transition `P(k→k)` |
| :---: | :--- | :---: | :---: | :---: |
| 0 | Honeymoon Spike | `77.90` | `2.31` | `0.960` |
| 1 | Habit Plateau | `55.57` | `1.12` | `0.986` |
| 2 | External Shock | `35.19` | `3.40` | `0.978` |
| 3 | Fatigue Decay | `19.11` | `5.03` | `1.000` |

### User-Level Early-Warning Churn Scorecard (`N = 500`)

| Metric | Value | Operational Meaning |
| :--- | :---: | :--- |
| **True Positives (`TP`) / False Negatives (`FN`)** | **`140` / `0`** | **100.0% recall** — zero silently lost churners |
| **False Positives (`FP`) / True Negatives (`TN`)** | **`14` / `346`** | Only **`3.9%`** false-alarm rate among healthy accounts |
| **Precision / F1 Score** | **`90.9%` / `0.952`** | More than **9 out of 10 alerts** are real impending churn |
| **Median Lead Time Before Churn** | **`14.0 days`** (IQR `9–18 d`) | Mean `13.61 d`; detected just **`5.0 days`** after drift begins |

### Concrete Business & ROI Impact
- **Saves Two Weeks of Reaction Time:** Instead of learning about cancellations in next month's churn report, Customer Success acts **2 full weeks earlier** (`14.0-day` median lead time) while accounts still open messages and log in.
- **Protects Customer Success Bandwidth:** Flagging only `154` accounts out of `500` (`140` real + `14` false alarms) means **90.9% of outreach effort hits genuinely at-risk customers**—eliminating the alert-fatigue panic that happens during macro dips like Day 96.
- **Illustrative Retention Economics:** In a 500-account B2B cohort worth `$1,000` ARR/account (`140` at-risk = `$140,000` ARR), saving even **20%** of those early-flagged accounts recovers **`$28,000` ARR** while keeping false-alarm touches down to just `14` accounts.

---

## 9. Data Provenance, Honest Limitations & 3-Command Quickstart

### Data Provenance
- All daily series and 90,000 user-day engagement records are **deterministic synthetic data** created by `data/generate_synthetic_data.py` using **`seed=42`**. Ground-truth shift days (`26, 96, 136`) and user drift/churn dates exist solely to measure accuracy honestly—the detection algorithms never peek at them. No real customer PII is included.

### Honest Statistical Assumptions & Limitations
1. **Bell-Curve & Independence Assumptions:** Both BOCPD (`Normal-Inverse-Gamma`) and the 4-state Gaussian HMM treat daily scores inside a regime as roughly bell-shaped and independent. Real-world telemetry with lots of zeros, sudden single-day viral spikes, or day-to-day autocorrelation should upgrade to Poisson-Gamma, Negative Binomial, or AR(1) models.
2. **Sensitivity to Hazard Rate (`H = 1/45`):** Setting `H = 1/45` expects a major shift roughly every 45 days. Raising `H` catches faint drifts slightly faster but risks extra false alarms on choppy charts; lowering `H` stays calmer but takes longer to notice slow declines.
3. **Speed vs. False-Alarm Trade-Off:** Requiring multi-day confirmation before raising a user alert intentionally trades ~5 days of lag (`median lag after drift start = 5.0 days`) to keep false alarms down to `3.9%` (`14 / 360`). Tune this cutoff to match the cost of your retention outreach.
4. **Seasonality Must Be Removed First in Production:** Real products dip predictably every weekend and holiday. Before deploying on live logs, subtract weekday/holiday seasonality (e.g., STL or day-of-week baseline) so every Saturday doesn't trigger a structural shift alert.

### 3-Command Quickstart

```powershell
# 1. Install CPU-only dependencies (pure NumPy/SciPy — zero hmmlearn needed)
pip install -r requirements.txt

# 2. Generate reproducible synthetic data (180 days × 500 users, seed=42)
python data/generate_synthetic_data.py

# 3. Run BOCPD, 4-state HMM, early-warning alerting & regenerate all visuals/reports
python src/pipeline.py
```

---

*Built by [TanveerD1](https://github.com/TanveerD1) · Quantitative Behavioral Scientist & Psychometric Data Engineer (SFU B.A. Psych · USIU-Africa B.Sc. Data Science)*
