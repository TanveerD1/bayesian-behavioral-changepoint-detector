# Bayesian Behavioral Changepoint Detector — Benchmark Report

## 1. Executive Summary

- **Dataset:** 180-day synthetic longitudinal engagement panel (`seed=42`, N = 500 users, 140 churning).
- **BOCPD Mean Absolute Detection Error:** **2.33 days** across the three true regime shifts (Days 26, 96, 136).
- **4-State Gaussian HMM Regime Accuracy:** **96.67%** (Macro F1 = 0.965).
- **User-Level Early-Warning Churn Alerting:** Precision **90.9%**, Recall **100.0%**, F1 **0.952**, Median Lead Time **14.0 days** prior to churn.

## 2. BOCPD Changepoint Recovery (Adams & MacKay 2007)

| True Shift Day | Detected Day | Signed Error (d) | Abs Error (d) | P(r_t = 1) | P(r_t <= 2) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 26 | 26 | +0 | 0 | 0.9756 | 0.9997 | Matched |
| 96 | 96 | +0 | 0 | 0.9606 | 0.9991 | Matched |
| 136 | 143 | +7 | 7 | 0.0090 | 0.1166 | Matched |

> **Note on constant-hazard BOCPD confirmation mass:** Under exact Adams & MacKay (2007)
> constant-hazard updates, $P(r_t = 0 \mid x_{1:t}) \equiv H$ (`1/45 = 0.0222`) identically.
> Abrupt regime shifts surface immediately in $P(r_t = 1 \mid x_{1:t})$ (Days 26 and 96),
> while gradual drift ramps (Day 136 *Fatigue Decay*) manifest as a steep collapse in
> expected run length $E[r_t \mid x_{1:t}]$ as cumulative predictive surprise overwhelms the
> prior regime hypothesis.

## 3. 4-State Gaussian HMM Emission Parameters

| State | Behavioral Regime | Learned Mean (μ) | Learned Std (σ) | Self-Transition P(k→k) |
| :---: | :--- | :---: | :---: | :---: |
| 0 | Honeymoon Spike | 77.90 | 2.31 | 0.960 |
| 1 | Habit Plateau | 55.57 | 1.12 | 0.986 |
| 2 | External Shock | 35.19 | 3.40 | 0.978 |
| 3 | Fatigue Decay | 19.11 | 5.03 | 1.000 |

## 4. User-Level Early-Warning Churn Confusion Matrix (N = 500)

| Metric | Value |
| :--- | :---: |
| True Positives (alerted strictly pre-churn) | 140 |
| False Positives (retained user flagged) | 14 |
| False Negatives (missed churner) | 0 |
| True Negatives (retained user unflagged) | 346 |
| Precision | 90.9% |
| Recall | 100.0% |
| F1 Score | 0.952 |
| Median Lead Time Before Churn | 14.0 days (IQR 9–18 d) |
| Median Detection Lag After Drift Start | 5.0 days |

## 5. Key Modeling Takeaway

All user-level alerts subtract the label-free daily population median across active users
before scoring personal NIG-BOCPD run-length resets. Without cohort detrending, macro
shocks (e.g., Day 26 and Day 96) trigger simultaneous false alarms across nearly every
retained user.
