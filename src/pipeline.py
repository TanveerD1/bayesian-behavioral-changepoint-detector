"""Bayesian Online Changepoint Detection, 4-State Gaussian HMM, and Churn Early-Warning Pipeline.

Implements from scratch using pure NumPy/SciPy (CPU-only, no hmmlearn or kaleido):
1. Adams & MacKay (2007) Bayesian Online Changepoint Detection (BOCPD) with
   Normal-Inverse-Gamma conjugate priors and Student-t predictive likelihoods.
2. 4-State Gaussian Hidden Markov Model (log-space Baum-Welch EM + Viterbi decoding)
   for behavioral regime-switching classification.
3. Label-free cohort-detrended user-level BOCPD early-warning churn alerting across
   all 500 longitudinal users.
4. Publication-grade dual exports: crisp 1200x700 px Matplotlib PNGs (Agg backend),
   interactive Plotly HTMLs, CSV/JSON/Markdown outputs, and a dark-slate GitHub Pages
   dashboard in `docs/index.html`.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from plotly.subplots import make_subplots
from scipy.special import logsumexp
from scipy.stats import t as student_t
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

# Paths anchored relative to this file
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"
DOCS_DIR = REPO_ROOT / "docs"

# Ground-truth regime palette & names (consistent across Matplotlib & Plotly)
REGIME_LABELS: dict[int, str] = {
    0: "Honeymoon Spike",
    1: "Habit Plateau",
    2: "External Shock",
    3: "Fatigue Decay",
}
REGIME_COLORS: dict[int, str] = {
    0: "#10b981",  # Emerald
    1: "#3b82f6",  # Blue
    2: "#f59e0b",  # Amber
    3: "#ef4444",  # Rose/Red
}
TRUE_CHANGEPOINTS = [26, 96, 136]


@dataclass
class BOCPDResult:
    """Container for BOCPD posterior outputs and detected changepoints."""

    run_length_posterior: np.ndarray  # shape (T, T)
    cp_prob: np.ndarray  # P(r_t = 0 | x_{1:t}) == H under constant hazard, shape (T,)
    reset_prob: np.ndarray  # P(r_t = 1 | x_{1:t}) confirmation mass, shape (T,)
    expected_run_length: np.ndarray  # E[r_t | x_{1:t}], shape (T,)
    short_run_mass: np.ndarray  # P(r_t <= 2 | x_{1:t}), shape (T,)
    map_run_length: np.ndarray  # argmax_r P(r_t = r | x_{1:t}), shape (T,)
    detected_days: list[int]  # 1-indexed detected changepoint days
    matched_eval: pd.DataFrame


@dataclass
class GaussianHMMResult:
    """Container for fitted 4-state Gaussian HMM parameters and decoded states."""

    pi: np.ndarray  # Initial probabilities (K,)
    transmat: np.ndarray  # Transition matrix (K, K)
    means: np.ndarray  # Emission means (K,), ordered descending
    stds: np.ndarray  # Emission stds (K,)
    log_likelihood: float
    viterbi_states: np.ndarray  # Decoded states (T,)
    posterior_probs: np.ndarray  # Gamma matrix P(z_t = k | x_{1:T}), shape (T, K)
    accuracy: float
    macro_f1: float
    n_iter: int


def run_bocpd(
    series: np.ndarray,
    hazard_rate: float = 1.0 / 45.0,
    mu0: float = 50.0,
    kappa0: float = 0.08,
    alpha0: float = 2.0,
    beta0: float = 16.0,
    cp_threshold: float = 0.35,
    min_separation: int = 15,
) -> BOCPDResult:
    """Execute exact log-space Adams & MacKay (2007) BOCPD with NIG conjugate prior.

    Parameters
    ----------
    series : np.ndarray
        1D daily observation sequence of length T.
    hazard_rate : float
        Constant changepoint hazard H = P(r_t = 0 | r_{t-1}).
    mu0, kappa0, alpha0, beta0 : float
        Normal-Inverse-Gamma prior hyperparameters.
    cp_threshold : float
        Minimum probability mass reset (short run mass or run-length drop trigger).
    min_separation : int
        Minimum gap (in days) between successive distinct changepoint detections.
    """
    x = np.asarray(series, dtype=float)
    n_obs = len(x)
    if n_obs == 0:
        raise ValueError("Input series must be non-empty.")

    log_h = math.log(hazard_rate)
    log_1mh = math.log(1.0 - hazard_rate)

    # Full TxT posterior run-length probability matrix P(r_t = r | x_{1:t})
    posterior = np.zeros((n_obs, n_obs), dtype=float)
    cp_prob = np.zeros(n_obs, dtype=float)
    reset_prob = np.zeros(n_obs, dtype=float)
    expected_rl = np.zeros(n_obs, dtype=float)
    short_mass = np.zeros(n_obs, dtype=float)
    map_rl = np.zeros(n_obs, dtype=int)

    # Log joint probability of current active run lengths (starts with r=0 -> log(1)=0)
    log_r_prev = np.array([0.0], dtype=float)

    # Sufficient statistics vectors for r = 0, 1, ..., t-1
    mu = np.array([mu0], dtype=float)
    kappa = np.array([kappa0], dtype=float)
    alpha = np.array([alpha0], dtype=float)
    beta = np.array([beta0], dtype=float)

    for idx in range(n_obs):
        obs = x[idx]

        # Student-t predictive log-likelihood for each active run length
        df = 2.0 * alpha
        scale = np.sqrt(beta * (kappa + 1.0) / (alpha * kappa))
        log_pred = student_t.logpdf(obs, df=df, loc=mu, scale=scale)

        # Evaluate joint probabilities: growth (r -> r+1) and changepoint (r -> 0)
        log_growth = log_r_prev + log_pred + log_1mh
        log_cp = float(logsumexp(log_r_prev + log_pred + log_h))

        log_joint = np.empty(idx + 2, dtype=float)
        log_joint[0] = log_cp
        log_joint[1:] = log_growth

        # Normalize to exact posterior P(r_t | x_{1:t})
        log_evidence = float(logsumexp(log_joint))
        log_post = log_joint - log_evidence
        post = np.exp(log_post)

        # Store in TxT matrix (truncate max display run-length index to n_obs - 1)
        keep_len = min(len(post), n_obs)
        posterior[idx, :keep_len] = post[:keep_len]

        r_vals = np.arange(len(post), dtype=float)
        cp_prob[idx] = float(post[0])
        reset_prob[idx] = float(post[1]) if len(post) > 1 else 0.0
        expected_rl[idx] = float(np.sum(post * r_vals))
        short_mass[idx] = float(np.sum(post[: min(3, len(post))]))
        map_rl[idx] = int(np.argmax(post))

        # Update NIG conjugate sufficient statistics and prepend fresh prior for next step
        kappa_new = kappa + 1.0
        mu_new = (kappa * mu + obs) / kappa_new
        alpha_new = alpha + 0.5
        beta_new = beta + (kappa * (obs - mu) ** 2) / (2.0 * kappa_new)

        mu = np.concatenate(([mu0], mu_new))
        kappa = np.concatenate(([kappa0], kappa_new))
        alpha = np.concatenate(([alpha0], alpha_new))
        beta = np.concatenate(([beta0], beta_new))
        log_r_prev = log_post

    # Detect structural changepoints from posterior reset & expected run-length collapse
    detected_days = extract_changepoints(
        reset_prob=reset_prob,
        short_mass=short_mass,
        expected_rl=expected_rl,
        threshold=cp_threshold,
        min_separation=min_separation,
    )

    # Align detected changepoints against true regime shift days (26, 96, 136)
    eval_rows: list[dict[str, Any]] = []
    unmatched_detected = set(detected_days)
    for true_day in TRUE_CHANGEPOINTS:
        if detected_days:
            nearest = min(detected_days, key=lambda d: abs(d - true_day))
            signed_err = nearest - true_day
            abs_err = abs(signed_err)
            if abs_err <= 14:
                unmatched_detected.discard(nearest)
            eval_rows.append(
                {
                    "true_changepoint_day": true_day,
                    "detected_changepoint_day": nearest,
                    "signed_error_days": signed_err,
                    "abs_error_days": abs_err,
                    "reset_prob_r1_at_detected": round(float(reset_prob[nearest - 1]), 4),
                    "short_run_mass_at_detected": round(float(short_mass[nearest - 1]), 4),
                    "expected_rl_before": round(float(expected_rl[max(0, nearest - 2)]), 2),
                    "expected_rl_at_detected": round(float(expected_rl[nearest - 1]), 2),
                    "status": "Matched" if abs_err <= 14 else "Delayed/Missed",
                }
            )
        else:
            eval_rows.append(
                {
                    "true_changepoint_day": true_day,
                    "detected_changepoint_day": np.nan,
                    "signed_error_days": np.nan,
                    "abs_error_days": np.nan,
                    "reset_prob_r1_at_detected": np.nan,
                    "short_run_mass_at_detected": np.nan,
                    "expected_rl_before": np.nan,
                    "expected_rl_at_detected": np.nan,
                    "status": "Missed",
                }
            )

    # Append any additional (false alarm / secondary trend) detections honestly
    for extra_day in sorted(unmatched_detected):
        eval_rows.append(
            {
                "true_changepoint_day": np.nan,
                "detected_changepoint_day": extra_day,
                "signed_error_days": np.nan,
                "abs_error_days": np.nan,
                "reset_prob_r1_at_detected": round(float(reset_prob[extra_day - 1]), 4),
                "short_run_mass_at_detected": round(float(short_mass[extra_day - 1]), 4),
                "expected_rl_before": round(float(expected_rl[max(0, extra_day - 2)]), 2),
                "expected_rl_at_detected": round(float(expected_rl[extra_day - 1]), 2),
                "status": "Secondary / False Alarm",
            }
        )

    matched_eval = pd.DataFrame(eval_rows)
    return BOCPDResult(
        run_length_posterior=posterior,
        cp_prob=cp_prob,
        reset_prob=reset_prob,
        expected_run_length=expected_rl,
        short_run_mass=short_mass,
        map_run_length=map_rl,
        detected_days=detected_days,
        matched_eval=matched_eval,
    )


def extract_changepoints(
    reset_prob: np.ndarray,
    short_mass: np.ndarray,
    expected_rl: np.ndarray,
    threshold: float = 0.35,
    min_separation: int = 15,
) -> list[int]:
    """Extract distinct 1-indexed changepoint days via posterior reset & run-length collapse.

    Under exact constant-hazard Adams & MacKay (2007) BOCPD, P(r_t = 0 | x_{1:t}) == H
    identically; informative online confirmation appears immediately in P(r_t = 1 | x_{1:t})
    for abrupt step shifts and in sharp expected run-length collapse E[r_{t-1}] - E[r_t]
    for gradual drift ramps.
    """
    n_obs = len(reset_prob)
    rl_drop = np.zeros(n_obs, dtype=float)
    rl_drop_frac = np.zeros(n_obs, dtype=float)
    for idx in range(1, n_obs):
        prev = max(expected_rl[idx - 1], 1e-6)
        rl_drop[idx] = expected_rl[idx - 1] - expected_rl[idx]
        rl_drop_frac[idx] = rl_drop[idx] / prev

    candidates: list[tuple[int, float]] = []
    # Skip warm-up first 10 days
    for idx in range(10, n_obs):
        is_abrupt_reset = (reset_prob[idx] >= threshold) or (
            short_mass[idx] >= 0.55 and rl_drop[idx] >= 6.0
        )
        is_gradual_collapse = (
            expected_rl[idx - 1] >= 12.0
            and rl_drop[idx] >= 8.0
            and rl_drop_frac[idx] >= 0.35
        )
        if is_abrupt_reset or is_gradual_collapse:
            # Combined strength score favors abrupt resets and steepest run-length collapse
            score = float(max(reset_prob[idx], 0.9 * short_mass[idx], rl_drop_frac[idx]))
            candidates.append((idx + 1, score))

    if not candidates:
        return []

    clusters: list[list[tuple[int, float]]] = [[candidates[0]]]
    for day, score in candidates[1:]:
        if day - clusters[-1][-1][0] <= min_separation:
            clusters[-1].append((day, score))
        else:
            clusters.append([(day, score)])

    selected: list[int] = []
    for cluster in clusters:
        # Pick strongest posterior reset / collapse day inside each cluster (earliest on tie)
        best_day = max(cluster, key=lambda item: (round(item[1], 3), -item[0]))[0]
        selected.append(best_day)
    return selected


def _gaussian_log_likelihood(x: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Compute emission log N(x_t | mu_k, sigma_k^2) of shape (T, K)."""
    diff = x[:, None] - means[None, :]
    var = stds[None, :] ** 2
    return -0.5 * (np.log(2.0 * np.pi * var) + (diff ** 2) / var)


def _forward_backward_log(
    log_emiss: np.ndarray,
    log_pi: np.ndarray,
    log_trans: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Numerically stable log-space forward-backward algorithm."""
    n_obs, n_states = log_emiss.shape
    log_alpha = np.empty((n_obs, n_states), dtype=float)
    log_beta = np.zeros((n_obs, n_states), dtype=float)

    # Forward pass
    log_alpha[0] = log_pi + log_emiss[0]
    for t in range(1, n_obs):
        # log_alpha[t-1, i] + log_trans[i, j] -> logsumexp over i
        log_alpha[t] = logsumexp(log_alpha[t - 1, :, None] + log_trans, axis=0) + log_emiss[t]

    log_lik = float(logsumexp(log_alpha[-1]))

    # Backward pass
    for t in range(n_obs - 2, -1, -1):
        terms = log_trans + (log_emiss[t + 1] + log_beta[t + 1])[None, :]
        log_beta[t] = logsumexp(terms, axis=1)

    log_gamma = log_alpha + log_beta - log_lik
    gamma = np.exp(log_gamma)
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-12)

    # Expected transition counts xi_{t, i, j} summed over t
    log_xi_sum = np.full((n_states, n_states), -np.inf, dtype=float)
    for t in range(n_obs - 1):
        log_xi_t = (
            log_alpha[t, :, None]
            + log_trans
            + log_emiss[t + 1, None, :]
            + log_beta[t + 1, None, :]
            - log_lik
        )
        log_xi_sum = np.logaddexp(log_xi_sum, log_xi_t)

    xi_sum = np.exp(log_xi_sum)
    return gamma, xi_sum, log_lik


def _viterbi_decode(
    log_emiss: np.ndarray,
    log_pi: np.ndarray,
    log_trans: np.ndarray,
) -> np.ndarray:
    """Log-space Viterbi dynamic programming decoder returning optimal state sequence."""
    n_obs, n_states = log_emiss.shape
    dp = np.empty((n_obs, n_states), dtype=float)
    backptr = np.zeros((n_obs, n_states), dtype=int)

    dp[0] = log_pi + log_emiss[0]
    for t in range(1, n_obs):
        scores = dp[t - 1, :, None] + log_trans
        backptr[t] = np.argmax(scores, axis=0)
        dp[t] = scores[backptr[t], np.arange(n_states)] + log_emiss[t]

    states = np.zeros(n_obs, dtype=int)
    states[-1] = int(np.argmax(dp[-1]))
    for t in range(n_obs - 2, -1, -1):
        states[t] = backptr[t + 1, states[t + 1]]
    return states


def fit_gaussian_hmm(
    series: np.ndarray,
    true_regimes: np.ndarray,
    n_states: int = 4,
    n_iter: int = 120,
    tol: float = 1e-6,
    n_restarts: int = 6,
    var_floor: float = 0.5,
    seed: int = 42,
) -> GaussianHMMResult:
    """Fit a 4-state Gaussian HMM via pure NumPy/SciPy Baum-Welch EM + Viterbi.

    Orders decoded states by descending emission mean (matching Honeymoon Spike,
    Stable Habit Plateau, External Shock Drop, and Gradual Fatigue Decay).
    """
    x = np.asarray(series, dtype=float)
    rng = np.random.default_rng(seed)

    best_model: dict[str, Any] | None = None
    best_ll = -np.inf

    # Deterministic quantile initialization + perturbed restarts
    quantiles = np.linspace(0.88, 0.12, n_states)
    base_means = np.quantile(x, quantiles)
    base_std = float(np.std(x)) / n_states

    for restart in range(n_restarts):
        if restart == 0:
            means = base_means.copy()
            stds = np.full(n_states, max(base_std, 2.5), dtype=float)
        else:
            means = base_means + rng.normal(0.0, 4.0, size=n_states)
            stds = np.clip(base_std + rng.uniform(-1.5, 2.5, size=n_states), 1.5, 8.0)

        pi = np.full(n_states, 1.0 / n_states, dtype=float)
        transmat = np.full((n_states, n_states), 0.08 / (n_states - 1), dtype=float)
        np.fill_diagonal(transmat, 0.92)

        prev_ll = -np.inf
        iters_done = 0

        for it in range(1, n_iter + 1):
            iters_done = it
            log_pi = np.log(np.clip(pi, 1e-12, 1.0))
            log_trans = np.log(np.clip(transmat, 1e-12, 1.0))
            log_emiss = _gaussian_log_likelihood(x, means, stds)

            gamma, xi_sum, ll = _forward_backward_log(log_emiss, log_pi, log_trans)

            # M-step with mild Dirichlet smoothing to avoid zero-transition collapse
            pi = np.clip(gamma[0] + 1e-3, 1e-12, None)
            pi /= pi.sum()

            trans_counts = xi_sum + 1e-3
            transmat = trans_counts / trans_counts.sum(axis=1, keepdims=True)

            denom = np.maximum(gamma.sum(axis=0), 1e-8)
            means = (gamma * x[:, None]).sum(axis=0) / denom
            variances = (gamma * (x[:, None] - means[None, :]) ** 2).sum(axis=0) / denom
            stds = np.sqrt(np.maximum(variances, var_floor))

            if abs(ll - prev_ll) < tol:
                prev_ll = ll
                break
            prev_ll = ll

        if prev_ll > best_ll:
            best_ll = prev_ll
            best_model = {
                "pi": pi,
                "transmat": transmat,
                "means": means,
                "stds": stds,
                "ll": prev_ll,
                "n_iter": iters_done,
            }

    assert best_model is not None
    # Sort states by descending emission mean -> matches regime chronology 0..3
    order = np.argsort(best_model["means"])[::-1]
    pi = best_model["pi"][order]
    transmat = best_model["transmat"][np.ix_(order, order)]
    means = best_model["means"][order]
    stds = best_model["stds"][order]

    log_emiss = _gaussian_log_likelihood(x, means, stds)
    log_pi = np.log(np.clip(pi, 1e-12, 1.0))
    log_trans = np.log(np.clip(transmat, 1e-12, 1.0))

    gamma, _, final_ll = _forward_backward_log(log_emiss, log_pi, log_trans)
    viterbi_states = _viterbi_decode(log_emiss, log_pi, log_trans)

    acc = float(accuracy_score(true_regimes, viterbi_states))
    macro_f1 = float(f1_score(true_regimes, viterbi_states, average="macro"))

    return GaussianHMMResult(
        pi=pi,
        transmat=transmat,
        means=means,
        stds=stds,
        log_likelihood=final_ll,
        viterbi_states=viterbi_states,
        posterior_probs=gamma,
        accuracy=acc,
        macro_f1=macro_f1,
        n_iter=int(best_model["n_iter"]),
    )


def _user_bocpd_drift_score(
    residuals: np.ndarray,
    active_mask: np.ndarray,
    hazard_rate: float = 1.0 / 50.0,
    mu0: float = 0.0,
    kappa0: float = 0.15,
    alpha0: float = 3.0,
    beta0: float = 18.0,
    warmup_days: int = 25,
) -> tuple[int | None, float, float]:
    """Run lightweight online NIG-BOCPD on one user's baseline-centered residual series.

    Note: strictly label-free! Removes each user's personal baseline estimated
    only from the warm-up stabilization window (Days 1-25) and runs cohort-median
    relative residuals to separate idiosyncratic churn drift from macro shocks.
    """
    # Estimate personal baseline intercept from warm-up days (label-free, causal)
    personal_offset = float(np.median(residuals[:warmup_days]))
    z = residuals - personal_offset

    # Pre-warm NIG on days 1..warmup_days, then monitor days warmup_days+1..T
    n_obs = len(z)
    log_h = math.log(hazard_rate)
    log_1mh = math.log(1.0 - hazard_rate)

    # Cap tracked run-length horizon at 60 for blazing-fast 500-user execution
    max_rl = 60
    log_r = np.array([0.0], dtype=float)
    mu = np.array([mu0], dtype=float)
    kappa = np.array([kappa0], dtype=float)
    alpha = np.array([alpha0], dtype=float)
    beta = np.array([beta0], dtype=float)

    # Robust personal residual scale estimated strictly from warm-up window (Days 1-25)
    mad = float(np.median(np.abs(z[:warmup_days] - np.median(z[:warmup_days]))))
    sigma_u = max(1.4826 * mad, 4.2)

    best_score = 0.0
    consecutive_down = 0

    for t in range(n_obs):
        obs = z[t]
        df = 2.0 * alpha
        scale = np.sqrt(beta * (kappa + 1.0) / (alpha * kappa))
        log_pred = student_t.logpdf(obs, df=df, loc=mu, scale=scale)

        log_growth = log_r + log_pred + log_1mh
        log_cp = float(logsumexp(log_r + log_pred + log_h))

        log_joint = np.empty(len(log_r) + 1, dtype=float)
        log_joint[0] = log_cp
        log_joint[1:] = log_growth

        log_ev = float(logsumexp(log_joint))
        log_post = log_joint - log_ev
        post = np.exp(log_post)

        # Update NIG sufficient statistics
        kappa_new = kappa + 1.0
        mu_new = (kappa * mu + obs) / kappa_new
        alpha_new = alpha + 0.5
        beta_new = beta + (kappa * (obs - mu) ** 2) / (2.0 * kappa_new)

        mu = np.concatenate(([mu0], mu_new))
        kappa = np.concatenate(([kappa0], kappa_new))
        alpha = np.concatenate(([alpha0], alpha_new))
        beta = np.concatenate(([beta0], beta_new))
        log_r = log_post

        # Truncate tail beyond max_rl to keep O(T * max_rl) runtime
        if len(log_r) > max_rl:
            mu = mu[:max_rl]
            kappa = kappa[:max_rl]
            alpha = alpha[:max_rl]
            beta = beta[:max_rl]
            log_r = log_r[:max_rl]
            log_r = log_r - float(logsumexp(log_r))
            post = np.exp(log_r)

        if t < warmup_days or active_mask[t] == 0:
            continue

        # Short-run downward evidence: Bayesian mass in recent run lengths (r <= 10)
        # coupled with sustained downward shift relative to the user's warm-up scale
        short_mass = float(np.sum(post[: min(11, len(post))]))
        rolling_4d = float(np.mean(z[max(0, t - 3) : t + 1]))
        rolling_6d = float(np.mean(z[max(0, t - 5) : t + 1]))
        down_z4 = -rolling_4d / sigma_u
        down_z6 = -rolling_6d / sigma_u

        if rolling_4d < -1.90 * sigma_u:
            consecutive_down += 1
        else:
            consecutive_down = max(0, consecutive_down - 1)

        drift_score = 0.50 * short_mass + 0.50 * min(down_z6 / 3.0, 1.5)
        if drift_score > best_score:
            best_score = drift_score

        # Trigger only on persistent, substantial downward shift backed by Bayesian reset mass
        # (filters out 1-2 day transient dips and mild post-shock sensitivity offsets)
        if (
            (consecutive_down >= 3 and down_z4 >= 2.25 and down_z6 >= 2.05)
            or (short_mass >= 0.45 and down_z4 >= 2.60 and down_z6 >= 2.20 and consecutive_down >= 2)
        ):
            return t + 1, round(float(drift_score), 4), round(float(down_z6), 3)

    return None, round(float(best_score), 4), 0.0


def run_user_early_warning(user_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run cohort-detrended early-warning churn alerting across all 500 users."""
    # Label-free population baseline: daily median across ALL active users on each day
    active_only = user_df[user_df["is_active"] == 1]
    daily_median = active_only.groupby("day")["engagement_score"].median()

    df = user_df.copy()
    df["cohort_median_day"] = df["day"].map(daily_median)
    df["residual"] = df["engagement_score"] - df["cohort_median_day"]

    alert_rows: list[dict[str, Any]] = []
    for uid, grp in df.groupby("user_id", sort=True):
        grp_s = grp.sort_values("day")
        residuals = grp_s["residual"].to_numpy(dtype=float)
        active_mask = grp_s["is_active"].to_numpy(dtype=int)
        will_churn = int(grp_s["will_churn"].iloc[0])
        drift_start_day = int(grp_s["drift_start_day"].iloc[0])
        churn_day = int(grp_s["churn_day"].iloc[0])

        alert_day, peak_score, z5_at_alert = _user_bocpd_drift_score(residuals, active_mask)

        alerted = alert_day is not None
        valid_early_warning = bool(will_churn == 1 and alerted and alert_day < churn_day)
        lead_time_days: int | float = np.nan
        detection_lag_days: int | float = np.nan
        if valid_early_warning and alert_day is not None:
            lead_time_days = int(churn_day - alert_day)
            detection_lag_days = int(alert_day - drift_start_day)

        if will_churn == 1 and valid_early_warning:
            outcome = "TP"
        elif will_churn == 1 and not valid_early_warning:
            outcome = "FN"
        elif will_churn == 0 and alerted:
            outcome = "FP"
        else:
            outcome = "TN"

        alert_rows.append(
            {
                "user_id": uid,
                "will_churn": will_churn,
                "drift_start_day": drift_start_day if will_churn == 1 else np.nan,
                "churn_day": churn_day if will_churn == 1 else np.nan,
                "alert_day": alert_day if alerted else np.nan,
                "alerted": int(alerted),
                "peak_drift_score": peak_score,
                "downward_z5_at_alert": z5_at_alert,
                "lead_time_days_before_churn": lead_time_days,
                "lag_after_drift_start_days": detection_lag_days,
                "outcome": outcome,
            }
        )

    alerts_df = pd.DataFrame(alert_rows)

    tp = int((alerts_df["outcome"] == "TP").sum())
    fp = int((alerts_df["outcome"] == "FP").sum())
    fn = int((alerts_df["outcome"] == "FN").sum())
    tn = int((alerts_df["outcome"] == "TN").sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

    valid_leads = alerts_df.loc[alerts_df["outcome"] == "TP", "lead_time_days_before_churn"].dropna()
    valid_lags = alerts_df.loc[alerts_df["outcome"] == "TP", "lag_after_drift_start_days"].dropna()

    metrics = {
        "n_users": int(len(alerts_df)),
        "n_churners": int((alerts_df["will_churn"] == 1).sum()),
        "n_retained": int((alerts_df["will_churn"] == 0).sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "median_lead_days": round(float(valid_leads.median()), 1) if len(valid_leads) else 0.0,
        "mean_lead_days": round(float(valid_leads.mean()), 2) if len(valid_leads) else 0.0,
        "iqr_lead_days": [
            round(float(valid_leads.quantile(0.25)), 1),
            round(float(valid_leads.quantile(0.75)), 1),
        ]
        if len(valid_leads)
        else [0.0, 0.0],
        "median_lag_after_drift_start_days": round(float(valid_lags.median()), 1) if len(valid_lags) else 0.0,
    }
    return alerts_df, metrics


def save_bocpd_png(
    cohort_df: pd.DataFrame,
    bocpd: BOCPDResult,
    out_path: Path,
) -> None:
    """Render exact 1200x700 px Matplotlib PNG of cohort series + BOCPD run-length heatmap."""
    days = cohort_df["day"].to_numpy()
    score = cohort_df["cohort_engagement_score"].to_numpy()

    fig = plt.figure(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    gs = GridSpec(
        2,
        2,
        width_ratios=[1.0, 0.022],
        height_ratios=[1.05, 1.0],
        hspace=0.30,
        wspace=0.025,
        left=0.072,
        right=0.925,
        top=0.865,
        bottom=0.095,
    )

    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    cax = fig.add_subplot(gs[1, 1])

    # Top panel: daily cohort engagement + true vs detected changepoints
    regime_bounds = [(1, 25, 0), (26, 95, 1), (96, 135, 2), (136, 180, 3)]
    for s_day, e_day, rid in regime_bounds:
        ax_top.axvspan(s_day, e_day + 0.5, color=REGIME_COLORS[rid], alpha=0.08, zorder=0)

    ax_top.plot(days, score, color="#0f172a", linewidth=2.0, label="Cohort Engagement Score", zorder=3)

    # Vertical dashed lines for true changepoints
    for i, t_day in enumerate(TRUE_CHANGEPOINTS):
        ax_top.axvline(
            t_day,
            color="#475569",
            linestyle="--",
            linewidth=1.5,
            label="True Regime Shift (Days 26, 96, 136)" if i == 0 else None,
            zorder=2,
        )

    # Vertical dotted lines + markers for BOCPD detected changepoints
    for i, d_day in enumerate(bocpd.detected_days):
        nearest_true = min(TRUE_CHANGEPOINTS, key=lambda td: abs(td - d_day))
        err = d_day - nearest_true
        is_primary = abs(err) <= 14
        col = "#059669" if is_primary else "#dc2626"
        lbl = None
        if i == 0:
            lbl = "BOCPD Detected Shift (Primary)"
        elif not is_primary and all(
            abs(prev - min(TRUE_CHANGEPOINTS, key=lambda td: abs(td - prev))) <= 14
            for prev in bocpd.detected_days[:i]
        ):
            lbl = "Secondary Trend Reset"
        ax_top.axvline(d_day, color=col, linestyle=":", linewidth=2.0, alpha=0.95, label=lbl, zorder=4)
        ax_top.scatter(
            [d_day],
            [score[d_day - 1]],
            color=col,
            s=52,
            edgecolor="#FFFFFF",
            linewidth=1.1,
            zorder=5,
        )
        tag = f"D{d_day} (Δ={err:+d}d)" if is_primary else f"D{d_day} (trend)"
        y_off = 12.0 if is_primary else 10.5
        ax_top.annotate(
            tag,
            xy=(d_day, score[d_day - 1]),
            xytext=(d_day + (6 if d_day == 26 else 0), min(91.0, score[d_day - 1] + y_off)),
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=col,
            zorder=7,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9, shrinkA=0, shrinkB=2),
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=col, lw=0.9, alpha=0.98),
        )

    # Regime strip labels tucked neatly at bottom of top panel
    for s_day, e_day, rid in regime_bounds:
        mid = 0.5 * (s_day + e_day)
        ax_top.text(
            mid,
            4.5,
            REGIME_LABELS[rid],
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=REGIME_COLORS[rid],
        )

    ax_top.set_ylabel("Engagement Index (0–100)", fontsize=10, fontweight="bold", color="#1e293b")
    ax_top.set_ylim(0, 99)
    ax_top.set_xlim(1, 180)
    ax_top.grid(True, linestyle="-", linewidth=0.5, color="#e2e8f0", alpha=0.9)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#cbd5e1")
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.set_title("Daily Cohort Engagement & Structural Regime Shifts", fontsize=11, fontweight="bold", color="#0f172a", pad=6)

    # Bottom panel: log-scaled BOCPD posterior run-length heatmap P(r_t | x_{1:t})
    max_display_rl = 95
    mat = bocpd.run_length_posterior[:, :max_display_rl].T  # shape (R, T)
    mat_clipped = np.clip(mat, 1e-4, 1.0)
    norm = mcolors.LogNorm(vmin=1e-3, vmax=1.0)

    im = ax_bot.imshow(
        mat_clipped,
        aspect="auto",
        origin="lower",
        extent=[1, 180, 0, max_display_rl - 1],
        cmap="magma_r",
        norm=norm,
        interpolation="nearest",
    )

    # Overlay expected run length E[r_t | x_{1:t}]
    ax_bot.plot(
        days,
        np.clip(bocpd.expected_run_length, 0, max_display_rl - 1),
        color="#0ea5e9",
        linewidth=1.8,
        label=r"Expected Run Length $E[r_t \mid x_{1:t}]$",
        zorder=4,
    )
    for t_day in TRUE_CHANGEPOINTS:
        ax_bot.axvline(t_day, color="#334155", linestyle="--", linewidth=1.1, alpha=0.65, zorder=3)

    ax_bot.set_xlabel("Observation Day", fontsize=10, fontweight="bold", color="#1e293b")
    ax_bot.set_ylabel(r"Run Length $r_t$ (days)", fontsize=10, fontweight="bold", color="#1e293b")
    ax_bot.set_xlim(1, 180)
    ax_bot.set_ylim(0, max_display_rl - 1)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#cbd5e1")
    ax_bot.set_title(
        r"Posterior Run-Length Probability Matrix $P(r_t \mid x_{1:t})$  [Log Scale]",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        pad=6,
    )

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Posterior Mass (log)", fontsize=8.8, color="#1e293b")
    cbar.ax.tick_params(labelsize=8.0)

    # Header suptitle
    primary_errs = bocpd.matched_eval.loc[bocpd.matched_eval["status"] == "Matched", "abs_error_days"]
    mae_txt = f"{primary_errs.mean():.2f} d" if len(primary_errs) else "N/A"
    fig.suptitle(
        "Bayesian Online Changepoint Detection (BOCPD) — 180-Day Cohort Engagement",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.955,
    )
    fig.text(
        0.5,
        0.910,
        f"Normal-Inverse-Gamma Conjugate Model (H = 1/45, Student-t predictive)  |  "
        f"True Shifts: D26, D96, D136  |  Mean Abs Detection Error: {mae_txt}",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )

    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def save_hmm_and_alerts_png(
    cohort_df: pd.DataFrame,
    hmm: GaussianHMMResult,
    alerts_df: pd.DataFrame,
    alert_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Render exact 1200x700 px Matplotlib PNG of HMM decoded regimes + early-warning alerts."""
    days = cohort_df["day"].to_numpy()
    score = cohort_df["cohort_engagement_score"].to_numpy()
    true_r = cohort_df["true_regime_id"].to_numpy()
    pred_r = hmm.viterbi_states

    fig = plt.figure(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    gs = GridSpec(
        2,
        2,
        width_ratios=[1.52, 1.0],
        height_ratios=[1.0, 0.22],
        hspace=0.34,
        wspace=0.22,
        left=0.068,
        right=0.968,
        top=0.815,
        bottom=0.100,
    )

    ax_hmm = fig.add_subplot(gs[0, 0])
    ax_strip = fig.add_subplot(gs[1, 0], sharex=ax_hmm)
    ax_hist = fig.add_subplot(gs[:, 1])

    # Shade contiguous Viterbi decoded segments
    start_idx = 0
    while start_idx < len(pred_r):
        state = int(pred_r[start_idx])
        end_idx = start_idx + 1
        while end_idx < len(pred_r) and int(pred_r[end_idx]) == state:
            end_idx += 1
        x0 = days[start_idx] - 0.5
        x1 = days[end_idx - 1] + 0.5
        ax_hmm.axvspan(x0, x1, color=REGIME_COLORS[state], alpha=0.19, zorder=0)
        ax_hmm.hlines(
            hmm.means[state],
            xmin=x0,
            xmax=x1,
            colors=REGIME_COLORS[state],
            linestyles="--",
            linewidth=1.5,
            zorder=2,
        )
        start_idx = end_idx

    ax_hmm.plot(days, score, color="#0f172a", linewidth=1.8, label="Cohort Engagement", zorder=3)

    # Legend patches showing learned emission mean ± SD
    patches = [
        Patch(
            facecolor=REGIME_COLORS[k],
            alpha=0.35,
            edgecolor=REGIME_COLORS[k],
            label=f"{REGIME_LABELS[k]}  (μ={hmm.means[k]:.1f}, σ={hmm.stds[k]:.1f})",
        )
        for k in range(4)
    ]
    ax_hmm.legend(
        handles=patches,
        loc="upper right",
        fontsize=8.0,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#cbd5e1",
    )

    ax_hmm.set_xlim(1, 180)
    ax_hmm.set_ylim(0, 96)
    ax_hmm.set_ylabel("Engagement Index (0–100)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_hmm.set_title(
        f"4-State Gaussian HMM (Viterbi Decoding)  —  Accuracy: {hmm.accuracy * 100:.1f}%",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        pad=7,
    )
    ax_hmm.grid(True, linewidth=0.5, color="#e2e8f0")
    ax_hmm.spines["top"].set_visible(False)
    ax_hmm.spines["right"].set_visible(False)
    ax_hmm.tick_params(axis="x", labelbottom=False)

    # Alignment comparison strip: True vs Decoded regimes
    cmap_reg = mcolors.ListedColormap([REGIME_COLORS[k] for k in range(4)])
    strip_mat = np.vstack([true_r, pred_r])
    ax_strip.imshow(
        strip_mat,
        aspect="auto",
        extent=[0.5, 180.5, -0.5, 1.5],
        cmap=cmap_reg,
        vmin=0,
        vmax=3,
        interpolation="nearest",
    )
    ax_strip.set_yticks([0, 1])
    ax_strip.set_yticklabels(["Viterbi", "True"], fontsize=8.8, fontweight="bold", color="#1e293b")
    ax_strip.set_xlabel("Observation Day", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_strip.set_title(
        "Regime Recovery Alignment (Top = Ground Truth, Bottom = HMM Decoded)",
        fontsize=9.1,
        color="#475569",
        pad=4,
    )
    for spine in ax_strip.spines.values():
        spine.set_edgecolor("#cbd5e1")

    # Right panel: Early-warning lead-time histogram + crisp KPI callout card
    valid_leads = alerts_df.loc[alerts_df["outcome"] == "TP", "lead_time_days_before_churn"].dropna().to_numpy()
    bins = np.arange(0, 30, 2)
    ax_hist.hist(
        valid_leads,
        bins=bins,
        color="#10b981",
        alpha=0.82,
        edgecolor="#065f46",
        linewidth=0.8,
        label=f"True Positive Alerts (n={len(valid_leads)})",
    )
    med_lead = alert_metrics["median_lead_days"]
    ax_hist.axvline(
        med_lead,
        color="#0f172a",
        linestyle="--",
        linewidth=2.0,
        label=f"Median Lead Time: {med_lead:.1f} d",
    )

    ax_hist.set_xlim(0, 29)
    y_max = max(float(np.histogram(valid_leads, bins=bins)[0].max()) * 1.56, 12.0)
    ax_hist.set_ylim(0, y_max)
    ax_hist.set_xlabel("Lead Time Before Churn (days)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_hist.set_ylabel("Flagged Churning Users", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_hist.set_title(
        "User-Level Early-Warning Churn Alerts\n(N = 500 Users, Cohort-Detrended BOCPD)",
        fontsize=10.8,
        fontweight="bold",
        color="#0f172a",
        pad=7,
    )
    ax_hist.grid(True, axis="y", linewidth=0.5, color="#e2e8f0")
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#cbd5e1")

    # Crisp metrics callout card tucked neatly in upper right of histogram
    card_text = (
        f"Early-Warning Scorecard\n"
        f"────────────────────\n"
        f"Precision :  {alert_metrics['precision'] * 100:5.1f}%\n"
        f"Recall    :  {alert_metrics['recall'] * 100:5.1f}%\n"
        f"F1 Score  :  {alert_metrics['f1']:6.3f}\n"
        f"Med. Lead :  {alert_metrics['median_lead_days']:4.1f} days\n"
        f"IQR Lead  :  {alert_metrics['iqr_lead_days'][0]:.0f}–{alert_metrics['iqr_lead_days'][1]:.0f} d\n"
        f"────────────────────\n"
        f"TP={alert_metrics['tp']}  FP={alert_metrics['fp']}\n"
        f"FN={alert_metrics['fn']}  TN={alert_metrics['tn']}"
    )
    ax_hist.text(
        0.97,
        0.96,
        card_text,
        transform=ax_hist.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        family="monospace",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#10b981", linewidth=1.3),
    )

    fig.suptitle(
        "4-State Gaussian HMM Regime Switching & Early-Warning Churn Detection",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.958,
    )
    fig.text(
        0.5,
        0.914,
        f"Pure NumPy/SciPy Baum-Welch EM ({hmm.n_iter} iters, logL={hmm.log_likelihood:.1f})  |  "
        f"Macro F1: {hmm.macro_f1:.3f}  |  Label-Free Cohort-Median Detrending",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )

    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def save_bocpd_html(
    cohort_df: pd.DataFrame,
    bocpd: BOCPDResult,
    out_path: Path,
) -> None:
    """Export interactive dark-slate Plotly HTML for BOCPD run-length heatmap."""
    days = cohort_df["day"].to_numpy()
    score = cohort_df["cohort_engagement_score"].to_numpy()
    max_display_rl = 95
    z_raw = bocpd.run_length_posterior[:, :max_display_rl].T
    z_log = np.log10(np.clip(z_raw, 1e-4, 1.0))

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.50, 0.50],
        subplot_titles=(
            "Daily Cohort Engagement Score — True vs. BOCPD Detected Shifts",
            "Posterior Run-Length Probability Matrix P(r_t | x_{1:t})  [log₁₀ scale]",
        ),
    )

    # Shaded true regime bands
    for s_day, e_day, rid in [(1, 25, 0), (26, 95, 1), (96, 135, 2), (136, 180, 3)]:
        fig.add_vrect(
            x0=s_day,
            x1=e_day + 0.5,
            fillcolor=REGIME_COLORS[rid],
            opacity=0.08,
            layer="below",
            line_width=0,
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=days,
            y=score,
            mode="lines",
            name="Cohort Engagement",
            line=dict(color="#e2e8f0", width=2.2),
            hovertemplate="Day %{x}<br>Engagement: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # True changepoints
    for idx, t_day in enumerate(TRUE_CHANGEPOINTS):
        fig.add_vline(
            x=t_day,
            line_width=1.6,
            line_dash="dash",
            line_color="#94a3b8",
            row="all",
            col=1,
        )
        if idx == 0:
            fig.add_trace(
                go.Scatter(
                    x=[t_day],
                    y=[92],
                    mode="markers",
                    name="True Shift (D26, D96, D136)",
                    marker=dict(symbol="line-ns-open", color="#94a3b8", size=11, line=dict(width=2)),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

    # Detected changepoints
    det_y = [float(score[d - 1]) for d in bocpd.detected_days]
    det_labels = []
    for d in bocpd.detected_days:
        nearest = min(TRUE_CHANGEPOINTS, key=lambda td: abs(td - d))
        err = d - nearest
        det_labels.append(f"D{d} (Δ={err:+d}d)" if abs(err) <= 14 else f"D{d} (trend)")

    fig.add_trace(
        go.Scatter(
            x=bocpd.detected_days,
            y=det_y,
            mode="markers+text",
            name="BOCPD Detected Shift",
            text=det_labels,
            textposition="top center",
            textfont=dict(size=11, color="#34d399"),
            marker=dict(color="#34d399", size=10, line=dict(color="#0b1120", width=1.5)),
            hovertemplate="Detected Day %{x}<br>Engagement: %{y:.2f}<br>%{text}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Heatmap
    fig.add_trace(
        go.Heatmap(
            x=days,
            y=np.arange(max_display_rl),
            z=z_log,
            customdata=z_raw,
            colorscale="Magma",
            zmin=-3.2,
            zmax=0.0,
            colorbar=dict(
                title="log₁₀ P(r_t)",
                len=0.44,
                y=0.21,
                tickvals=[-3, -2, -1, 0],
                ticktext=["0.001", "0.01", "0.1", "1.0"],
            ),
            hovertemplate="Day %{x}<br>Run Length %{y} d<br>Posterior P(r_t): %{customdata:.4f}<extra></extra>",
            name="Posterior Matrix",
        ),
        row=2,
        col=1,
    )

    # Expected run length curve
    fig.add_trace(
        go.Scatter(
            x=days,
            y=np.clip(bocpd.expected_run_length, 0, max_display_rl - 1),
            mode="lines",
            name="Expected Run Length E[r_t]",
            line=dict(color="#38bdf8", width=2.0),
            hovertemplate="Day %{x}<br>E[r_t]: %{y:.1f} days<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(family="Inter, system-ui, sans-serif", color="#e2e8f0"),
        height=640,
        margin=dict(l=64, r=40, t=60, b=52),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5, font=dict(size=11)),
        hovermode="closest",
    )
    fig.update_yaxes(title_text="Engagement Index", range=[0, 99], row=1, col=1, gridcolor="#1e293b")
    fig.update_yaxes(title_text="Run Length r_t (days)", range=[0, max_display_rl - 1], row=2, col=1, gridcolor="#1e293b")
    fig.update_xaxes(title_text="Observation Day", range=[1, 180], row=2, col=1, gridcolor="#1e293b")
    fig.write_html(out_path, include_plotlyjs="cdn", full_html=True)


def save_hmm_and_alerts_html(
    cohort_df: pd.DataFrame,
    hmm: GaussianHMMResult,
    alerts_df: pd.DataFrame,
    alert_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Export interactive dark-slate Plotly HTML for HMM regimes & churn alert lead times."""
    days = cohort_df["day"].to_numpy()
    score = cohort_df["cohort_engagement_score"].to_numpy()
    pred_r = hmm.viterbi_states

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.60, 0.40],
        horizontal_spacing=0.09,
        subplot_titles=(
            f"4-State Gaussian HMM Viterbi Regimes (Accuracy: {hmm.accuracy * 100:.1f}%)",
            f"Early-Warning Churn Lead Time (F1: {alert_metrics['f1']:.3f} | Med: {alert_metrics['median_lead_days']:.1f} d)",
        ),
    )

    # Shaded HMM segments
    start_idx = 0
    seen_states: set[int] = set()
    while start_idx < len(pred_r):
        state = int(pred_r[start_idx])
        end_idx = start_idx + 1
        while end_idx < len(pred_r) and int(pred_r[end_idx]) == state:
            end_idx += 1
        x0 = float(days[start_idx] - 0.5)
        x1 = float(days[end_idx - 1] + 0.5)
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=REGIME_COLORS[state],
            opacity=0.18,
            layer="below",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[hmm.means[state], hmm.means[state]],
                mode="lines",
                name=f"{REGIME_LABELS[state]} (μ={hmm.means[state]:.1f})",
                legendgroup=f"state_{state}",
                showlegend=(state not in seen_states),
                line=dict(color=REGIME_COLORS[state], width=2, dash="dash"),
                hovertemplate=f"{REGIME_LABELS[state]}<br>Mean: {hmm.means[state]:.2f} ± {hmm.stds[state]:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        seen_states.add(state)
        start_idx = end_idx

    fig.add_trace(
        go.Scatter(
            x=days,
            y=score,
            mode="lines",
            name="Cohort Score",
            line=dict(color="#f8fafc", width=2.0),
            hovertemplate="Day %{x}<br>Score: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Lead time histogram
    valid_leads = alerts_df.loc[alerts_df["outcome"] == "TP", "lead_time_days_before_churn"].dropna().to_numpy()
    fig.add_trace(
        go.Histogram(
            x=valid_leads,
            xbins=dict(start=0, end=30, size=2),
            marker=dict(color="#34d399", line=dict(color="#065f46", width=1)),
            opacity=0.85,
            name="TP Churn Alerts",
            hovertemplate="Lead Time: %{x} d<br>Users: %{y}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_vline(
        x=alert_metrics["median_lead_days"],
        line_width=2.2,
        line_dash="dash",
        line_color="#f8fafc",
        annotation_text=f"Median: {alert_metrics['median_lead_days']:.1f} d",
        annotation_position="top right",
        row=1,
        col=2,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(family="Inter, system-ui, sans-serif", color="#e2e8f0"),
        height=640,
        margin=dict(l=58, r=32, t=72, b=62),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5, font=dict(size=10.5)),
    )
    fig.update_xaxes(title_text="Observation Day", range=[1, 180], row=1, col=1, gridcolor="#1e293b")
    fig.update_yaxes(title_text="Engagement Index (0–100)", range=[0, 96], row=1, col=1, gridcolor="#1e293b")
    fig.update_xaxes(title_text="Lead Time Before Churn (days)", range=[0, 30], row=1, col=2, gridcolor="#1e293b")
    fig.update_yaxes(title_text="Flagged Churning Users", row=1, col=2, gridcolor="#1e293b")
    fig.write_html(out_path, include_plotlyjs="cdn", full_html=True)


def write_summary_report(
    metrics: dict[str, Any],
    cp_df: pd.DataFrame,
    hmm: GaussianHMMResult,
    out_path: Path,
) -> None:
    """Write executive Markdown benchmark report inside outputs/."""
    lines = [
        "# Bayesian Behavioral Changepoint Detector — Benchmark Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Dataset:** 180-day synthetic longitudinal engagement panel (`seed=42`, N = {metrics['early_warning']['n_users']} users, {metrics['early_warning']['n_churners']} churning).",
        f"- **BOCPD Mean Absolute Detection Error:** **{metrics['bocpd']['mean_abs_error_days']:.2f} days** across the three true regime shifts (Days 26, 96, 136).",
        f"- **4-State Gaussian HMM Regime Accuracy:** **{metrics['hmm']['accuracy'] * 100:.2f}%** (Macro F1 = {metrics['hmm']['macro_f1']:.3f}).",
        f"- **User-Level Early-Warning Churn Alerting:** Precision **{metrics['early_warning']['precision'] * 100:.1f}%**, Recall **{metrics['early_warning']['recall'] * 100:.1f}%**, F1 **{metrics['early_warning']['f1']:.3f}**, Median Lead Time **{metrics['early_warning']['median_lead_days']:.1f} days** prior to churn.",
        "",
        "## 2. BOCPD Changepoint Recovery (Adams & MacKay 2007)",
        "",
        "| True Shift Day | Detected Day | Signed Error (d) | Abs Error (d) | P(r_t = 1) | P(r_t <= 2) | Status |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, row in cp_df.iterrows():
        t_d = "—" if pd.isna(row["true_changepoint_day"]) else f"{int(row['true_changepoint_day'])}"
        d_d = "—" if pd.isna(row["detected_changepoint_day"]) else f"{int(row['detected_changepoint_day'])}"
        s_e = "—" if pd.isna(row["signed_error_days"]) else f"{int(row['signed_error_days']):+d}"
        a_e = "—" if pd.isna(row["abs_error_days"]) else f"{int(row['abs_error_days'])}"
        cp1 = "—" if pd.isna(row["reset_prob_r1_at_detected"]) else f"{row['reset_prob_r1_at_detected']:.4f}"
        sm2 = "—" if pd.isna(row["short_run_mass_at_detected"]) else f"{row['short_run_mass_at_detected']:.4f}"
        lines.append(f"| {t_d} | {d_d} | {s_e} | {a_e} | {cp1} | {sm2} | {row['status']} |")

    lines.extend(
        [
            "",
            "> **Note on constant-hazard BOCPD confirmation mass:** Under exact Adams & MacKay (2007)",
            "> constant-hazard updates, $P(r_t = 0 \\mid x_{1:t}) \\equiv H$ (`1/45 = 0.0222`) identically.",
            "> Abrupt regime shifts surface immediately in $P(r_t = 1 \\mid x_{1:t})$ (Days 26 and 96),",
            "> while gradual drift ramps (Day 136 *Fatigue Decay*) manifest as a steep collapse in",
            "> expected run length $E[r_t \\mid x_{1:t}]$ as cumulative predictive surprise overwhelms the",
            "> prior regime hypothesis.",
            "",
            "## 3. 4-State Gaussian HMM Emission Parameters",
            "",
            "| State | Behavioral Regime | Learned Mean (μ) | Learned Std (σ) | Self-Transition P(k→k) |",
            "| :---: | :--- | :---: | :---: | :---: |",
        ]
    )
    for k in range(4):
        lines.append(
            f"| {k} | {REGIME_LABELS[k]} | {hmm.means[k]:.2f} | {hmm.stds[k]:.2f} | {hmm.transmat[k, k]:.3f} |"
        )

    ew = metrics["early_warning"]
    lines.extend(
        [
            "",
            "## 4. User-Level Early-Warning Churn Confusion Matrix (N = 500)",
            "",
            "| Metric | Value |",
            "| :--- | :---: |",
            f"| True Positives (alerted strictly pre-churn) | {ew['tp']} |",
            f"| False Positives (retained user flagged) | {ew['fp']} |",
            f"| False Negatives (missed churner) | {ew['fn']} |",
            f"| True Negatives (retained user unflagged) | {ew['tn']} |",
            f"| Precision | {ew['precision'] * 100:.1f}% |",
            f"| Recall | {ew['recall'] * 100:.1f}% |",
            f"| F1 Score | {ew['f1']:.3f} |",
            f"| Median Lead Time Before Churn | {ew['median_lead_days']:.1f} days (IQR {ew['iqr_lead_days'][0]:.0f}–{ew['iqr_lead_days'][1]:.0f} d) |",
            f"| Median Detection Lag After Drift Start | {ew['median_lag_after_drift_start_days']:.1f} days |",
            "",
            "## 5. Key Modeling Takeaway",
            "",
            "All user-level alerts subtract the label-free daily population median across active users",
            "before scoring personal NIG-BOCPD run-length resets. Without cohort detrending, macro",
            "shocks (e.g., Day 26 and Day 96) trigger simultaneous false alarms across nearly every",
            "retained user.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_docs_dashboard(metrics: dict[str, Any], docs_dir: Path) -> None:
    """Build self-contained dark-slate GitHub Pages interactive dashboard in docs/index.html."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    metrics_json_str = json.dumps(metrics, indent=2)

    mae_str = f"{metrics['bocpd']['mean_abs_error_days']:.2f} d"
    hmm_acc_str = f"{metrics['hmm']['accuracy'] * 100:.1f}%"
    f1_str = f"{metrics['early_warning']['f1']:.3f}"
    lead_str = f"{metrics['early_warning']['median_lead_days']:.1f} d"
    prec_str = f"{metrics['early_warning']['precision'] * 100:.1f}%"
    rec_str = f"{metrics['early_warning']['recall'] * 100:.1f}%"
    det_days_str = ", ".join(f"D{d}" for d in metrics["bocpd"]["primary_detected_days"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Bayesian Behavioral Changepoint Detector — Interactive Dashboard</title>
  <style>
    :root {{
      --bg: #0b1120;
      --card: #111827;
      --card-border: #1e293b;
      --accent: #34d399;
      --accent-dim: rgba(52, 211, 153, 0.14);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --blue: #38bdf8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.55;
      min-height: 100vh;
    }}
    .container {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 28px 24px 40px;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      padding-bottom: 22px;
      border-bottom: 1px solid var(--card-border);
      margin-bottom: 24px;
    }}
    .eyebrow {{
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--accent);
      background: var(--accent-dim);
      border: 1px solid rgba(52, 211, 153, 0.3);
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }}
    h1 {{
      font-size: 28px;
      font-weight: 700;
      letter-spacing: -0.02em;
      margin-bottom: 6px;
    }}
    .subtitle {{
      color: var(--muted);
      font-size: 14.5px;
      max-width: 720px;
    }}
    .header-actions {{
      display: flex;
      gap: 10px;
      align-items: center;
      margin-top: 6px;
    }}
    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 9px 15px;
      border-radius: 8px;
      font-size: 13.5px;
      font-weight: 600;
      text-decoration: none;
      transition: all 0.15s ease;
    }}
    .btn-primary {{
      background: var(--accent);
      color: #052e1c;
    }}
    .btn-primary:hover {{ filter: brightness(1.08); }}
    .btn-ghost {{
      background: var(--card);
      color: var(--text);
      border: 1px solid var(--card-border);
    }}
    .btn-ghost:hover {{ border-color: var(--accent); color: var(--accent); }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    @media (max-width: 900px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 520px) {{
      .kpi-grid {{ grid-template-columns: 1fr; }}
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 18px 20px;
      position: relative;
      overflow: hidden;
    }}
    .kpi-card::before {{
      content: "";
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 3px;
      background: linear-gradient(90deg, var(--accent), var(--blue));
      opacity: 0.85;
    }}
    .kpi-label {{
      font-size: 12.5px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
      font-weight: 600;
      margin-bottom: 6px;
    }}
    .kpi-value {{
      font-size: 30px;
      font-weight: 700;
      color: var(--text);
      line-height: 1.15;
    }}
    .kpi-value .emerald {{ color: var(--accent); }}
    .kpi-foot {{
      margin-top: 6px;
      font-size: 12.5px;
      color: var(--muted);
    }}
    .tabs-bar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 14px;
    }}
    .tab-group {{
      display: flex;
      gap: 8px;
      background: var(--card);
      border: 1px solid var(--card-border);
      padding: 5px;
      border-radius: 10px;
    }}
    .tab-btn {{
      background: transparent;
      color: var(--muted);
      border: none;
      padding: 9px 16px;
      border-radius: 7px;
      font-size: 13.5px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .tab-btn:hover {{ color: var(--text); }}
    .tab-btn.active {{
      background: var(--accent-dim);
      color: var(--accent);
      border: 1px solid rgba(52, 211, 153, 0.35);
    }}
    .panel {{
      display: none;
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      overflow: hidden;
    }}
    .panel.active {{ display: block; }}
    .panel-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 12px 18px;
      border-bottom: 1px solid var(--card-border);
      font-size: 13.5px;
      color: var(--muted);
    }}
    .panel-header strong {{ color: var(--text); }}
    iframe {{
      width: 100%;
      height: 680px;
      border: none;
      display: block;
      background: var(--bg);
    }}
    .notes-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-top: 22px;
    }}
    @media (max-width: 780px) {{
      .notes-grid {{ grid-template-columns: 1fr; }}
    }}
    .note-card {{
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 16px 20px;
    }}
    .note-card h3 {{
      font-size: 14.5px;
      color: var(--accent);
      margin-bottom: 6px;
    }}
    .note-card p {{
      font-size: 13.3px;
      color: var(--muted);
    }}
    footer {{
      margin-top: 32px;
      padding-top: 18px;
      border-top: 1px solid var(--card-border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 10px;
      font-size: 13px;
      color: var(--muted);
    }}
    footer a {{ color: var(--accent); text-decoration: none; }}
    footer a:hover {{ text-decoration: underline; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <span class="eyebrow">Bayesian Time-Series &amp; Retention Analytics</span>
        <h1>Bayesian Behavioral Changepoint Detector</h1>
        <p class="subtitle">
          Online Adams &amp; MacKay (2007) Normal-Inverse-Gamma changepoint detection, 4-state Gaussian
          HMM regime decoding (pure NumPy/SciPy Baum-Welch + Viterbi), and cohort-detrended early-warning
          churn alerting across a 180-day, 500-user longitudinal engagement panel.
        </p>
      </div>
      <div class="header-actions">
        <a class="btn btn-ghost" href="https://github.com/TanveerD1/bayesian-behavioral-changepoint-detector" target="_blank" rel="noopener">
          View on GitHub ↗
        </a>
      </div>
    </header>

    <section class="kpi-grid" aria-label="Model benchmark KPIs">
      <div class="kpi-card">
        <div class="kpi-label">BOCPD Mean Detection Error</div>
        <div class="kpi-value" id="kpi-mae"><span class="emerald">{mae_str}</span></div>
        <div class="kpi-foot" id="kpi-mae-foot">Detected shifts: {det_days_str} vs. true D26, D96, D136</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">4-State HMM Accuracy</div>
        <div class="kpi-value" id="kpi-hmm"><span class="emerald">{hmm_acc_str}</span></div>
        <div class="kpi-foot" id="kpi-hmm-foot">Macro F1: {metrics['hmm']['macro_f1']:.3f} · 180-day Viterbi sequence</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Early-Warning Churn F1</div>
        <div class="kpi-value" id="kpi-f1"><span class="emerald">{f1_str}</span></div>
        <div class="kpi-foot" id="kpi-f1-foot">Precision {prec_str} · Recall {rec_str} (N = 500)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Median Churn Lead Time</div>
        <div class="kpi-value" id="kpi-lead"><span class="emerald">{lead_str}</span></div>
        <div class="kpi-foot" id="kpi-lead-foot">Prior to churn · IQR {metrics['early_warning']['iqr_lead_days'][0]:.0f}–{metrics['early_warning']['iqr_lead_days'][1]:.0f} days</div>
      </div>
    </section>

    <div class="tabs-bar">
      <div class="tab-group" role="tablist">
        <button class="tab-btn active" role="tab" aria-selected="true" onclick="switchTab('bocpd', this)">
          BOCPD Run-Length Heatmap
        </button>
        <button class="tab-btn" role="tab" aria-selected="false" onclick="switchTab('hmm', this)">
          HMM Regimes &amp; Churn Alerts
        </button>
      </div>
      <a class="btn btn-primary" id="fullscreen-link" href="bocpd_run_length_heatmap.html" target="_blank" rel="noopener">
        Open Fullscreen Chart ↗
      </a>
    </div>

    <div class="panel active" id="panel-bocpd">
      <div class="panel-header">
        <span><strong>Bayesian Online Changepoint Detection</strong> — Posterior P(r_t | x_{{1:t}}) with NIG conjugate updates (H = 1/45)</span>
        <a href="bocpd_run_length_heatmap.html" target="_blank" rel="noopener" style="color: var(--accent); text-decoration: none;">Fullscreen ↗</a>
      </div>
      <iframe src="bocpd_run_length_heatmap.html" title="BOCPD Run-Length Heatmap"></iframe>
    </div>

    <div class="panel" id="panel-hmm">
      <div class="panel-header">
        <span><strong>4-State Gaussian HMM &amp; User Early-Warning Alerts</strong> — Pure NumPy/SciPy Baum-Welch EM + Viterbi &amp; lead-time distribution</span>
        <a href="hmm_regimes_and_churn_alerts.html" target="_blank" rel="noopener" style="color: var(--accent); text-decoration: none;">Fullscreen ↗</a>
      </div>
      <iframe src="hmm_regimes_and_churn_alerts.html" title="HMM Regimes and Churn Alerts"></iframe>
    </div>

    <section class="notes-grid">
      <div class="note-card">
        <h3>Why Cohort-Detrended User Alerts Matter</h3>
        <p>
          Global product or external shocks simultaneously depress engagement across healthy users.
          Subtracting the label-free daily population median before evaluating per-user NIG-BOCPD
          resets separates individual pre-churn decay from macro regime transitions.
        </p>
      </div>
      <div class="note-card">
        <h3>Synthetic Benchmark &amp; Production Caveats</h3>
        <p>
          Generated with <code>seed=42</code> for exact reproducibility. Production deployments require
          weekday/holiday seasonality detrending, sensitivity tuning of hazard rate H for the
          false-alarm vs. delay trade-off, and non-Gaussian / zero-inflated likelihoods for sparse apps.
        </p>
      </div>
    </section>

    <footer>
      <span>Built by <a href="https://github.com/TanveerD1" target="_blank" rel="noopener">TanveerD1</a> · SFU B.A. Psych · USIU-Africa B.Sc. Data Science</span>
      <span><a href="https://github.com/TanveerD1/bayesian-behavioral-changepoint-detector" target="_blank" rel="noopener">Source Repository</a> · CPU-Only Pure NumPy/SciPy</span>
    </footer>
  </div>

  <script>
    const EMBEDDED_METRICS = {metrics_json_str};

    function applyMetrics(m) {{
      const mae = m.bocpd.mean_abs_error_days.toFixed(2) + " d";
      const det = m.bocpd.primary_detected_days.map(d => "D" + d).join(", ");
      const hmm = (m.hmm.accuracy * 100).toFixed(1) + "%";
      const f1 = m.early_warning.f1.toFixed(3);
      const prec = (m.early_warning.precision * 100).toFixed(1) + "%";
      const rec = (m.early_warning.recall * 100).toFixed(1) + "%";
      const lead = m.early_warning.median_lead_days.toFixed(1) + " d";
      const iqr = m.early_warning.iqr_lead_days;

      document.getElementById("kpi-mae").innerHTML = `<span class="emerald">${{mae}}</span>`;
      document.getElementById("kpi-mae-foot").textContent = `Detected shifts: ${{det}} vs. true D26, D96, D136`;
      document.getElementById("kpi-hmm").innerHTML = `<span class="emerald">${{hmm}}</span>`;
      document.getElementById("kpi-hmm-foot").textContent = `Macro F1: ${{m.hmm.macro_f1.toFixed(3)}} · 180-day Viterbi sequence`;
      document.getElementById("kpi-f1").innerHTML = `<span class="emerald">${{f1}}</span>`;
      document.getElementById("kpi-f1-foot").textContent = `Precision ${{prec}} · Recall ${{rec}} (N = ${{m.early_warning.n_users}})`;
      document.getElementById("kpi-lead").innerHTML = `<span class="emerald">${{lead}}</span>`;
      document.getElementById("kpi-lead-foot").textContent = `Prior to churn · IQR ${{iqr[0].toFixed(0)}}–${{iqr[1].toFixed(0)}} days`;
    }}

    function switchTab(tab, btn) {{
      document.querySelectorAll(".tab-btn").forEach(b => {{
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      }});
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");

      document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
      document.getElementById("panel-" + tab).classList.add("active");

      const fullLink = document.getElementById("fullscreen-link");
      fullLink.href = tab === "bocpd"
        ? "bocpd_run_length_heatmap.html"
        : "hmm_regimes_and_churn_alerts.html";
    }}

    // Load live summary_metrics.json when served over HTTP; fall back seamlessly offline
    applyMetrics(EMBEDDED_METRICS);
    fetch("summary_metrics.json")
      .then(r => r.ok ? r.json() : null)
      .then(data => {{ if (data) applyMetrics(data); }})
      .catch(() => {{ /* offline file:// fallback already active */ }});
  </script>
</body>
</html>
"""
    (docs_dir / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    """Run full changepoint, HMM, and early-warning pipeline and write all outputs."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    cohort_path = DATA_DIR / "cohort_daily_series.csv"
    user_path = DATA_DIR / "longitudinal_user_engagement.csv"
    if not cohort_path.exists() or not user_path.exists():
        raise FileNotFoundError(
            "Missing synthetic CSV datasets. Run `data/generate_synthetic_data.py` first."
        )

    cohort_df = pd.read_csv(cohort_path)
    user_df = pd.read_csv(user_path)

    cohort_series = cohort_df["cohort_engagement_score"].to_numpy(dtype=float)
    true_regimes = cohort_df["true_regime_id"].to_numpy(dtype=int)

    # 1. Exact Bayesian Online Changepoint Detection (Adams & MacKay 2007)
    bocpd = run_bocpd(
        series=cohort_series,
        hazard_rate=1.0 / 45.0,
        mu0=50.0,
        kappa0=0.08,
        alpha0=2.0,
        beta0=16.0,
        cp_threshold=0.35,
        min_separation=15,
    )
    bocpd.matched_eval.to_csv(OUTPUTS_DIR / "detected_changepoints.csv", index=False)

    # 2. Pure NumPy/SciPy 4-State Gaussian HMM (Baum-Welch EM + Viterbi)
    hmm = fit_gaussian_hmm(
        series=cohort_series,
        true_regimes=true_regimes,
        n_states=4,
        n_iter=120,
        tol=1e-6,
        n_restarts=6,
        var_floor=0.5,
        seed=42,
    )

    # 3. Label-Free Cohort-Detrended User-Level Early-Warning Churn Alerting
    alerts_df, alert_metrics = run_user_early_warning(user_df)
    alerts_df.to_csv(OUTPUTS_DIR / "user_early_warning_alerts.csv", index=False)

    # Aggregate benchmark summary metrics
    matched_only = bocpd.matched_eval[bocpd.matched_eval["status"] == "Matched"]
    primary_detected = [int(d) for d in matched_only["detected_changepoint_day"].tolist()]
    mae_days = float(matched_only["abs_error_days"].mean()) if len(matched_only) else float("nan")
    max_err_days = int(matched_only["abs_error_days"].max()) if len(matched_only) else -1

    cm = confusion_matrix(true_regimes, hmm.viterbi_states, labels=[0, 1, 2, 3]).tolist()
    summary_metrics: dict[str, Any] = {
        "bocpd": {
            "hazard_rate": round(1.0 / 45.0, 5),
            "true_changepoints": TRUE_CHANGEPOINTS,
            "all_detected_days": bocpd.detected_days,
            "primary_detected_days": primary_detected,
            "mean_abs_error_days": round(mae_days, 3),
            "max_abs_error_days": max_err_days,
            "n_secondary_trend_resets": int((bocpd.matched_eval["status"] == "Secondary / False Alarm").sum()),
        },
        "hmm": {
            "n_states": 4,
            "accuracy": round(hmm.accuracy, 4),
            "macro_f1": round(hmm.macro_f1, 4),
            "log_likelihood": round(hmm.log_likelihood, 2),
            "n_iter": hmm.n_iter,
            "means": [round(float(m), 3) for m in hmm.means],
            "stds": [round(float(s), 3) for s in hmm.stds],
            "self_transitions": [round(float(hmm.transmat[k, k]), 4) for k in range(4)],
            "confusion_matrix": cm,
        },
        "early_warning": alert_metrics,
    }

    with open(OUTPUTS_DIR / "summary_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary_metrics, fh, indent=2)

    # 4. Generate exact 1200x700 px PNGs and interactive Plotly HTMLs
    save_bocpd_png(cohort_df, bocpd, OUTPUTS_DIR / "bocpd_run_length_heatmap.png")
    save_hmm_and_alerts_png(cohort_df, hmm, alerts_df, alert_metrics, OUTPUTS_DIR / "hmm_regimes_and_churn_alerts.png")
    save_bocpd_html(cohort_df, bocpd, OUTPUTS_DIR / "bocpd_run_length_heatmap.html")
    save_hmm_and_alerts_html(cohort_df, hmm, alerts_df, alert_metrics, OUTPUTS_DIR / "hmm_regimes_and_churn_alerts.html")

    # 5. Summary Markdown report
    write_summary_report(summary_metrics, bocpd.matched_eval, hmm, OUTPUTS_DIR / "summary_report.md")

    # 6. Copy HTMLs + summary_metrics.json into docs/ and build GitHub Pages dashboard
    for html_name in ("bocpd_run_length_heatmap.html", "hmm_regimes_and_churn_alerts.html"):
        shutil.copy2(OUTPUTS_DIR / html_name, DOCS_DIR / html_name)
    shutil.copy2(OUTPUTS_DIR / "summary_metrics.json", DOCS_DIR / "summary_metrics.json")
    write_docs_dashboard(summary_metrics, DOCS_DIR)

    print("=== Pipeline Complete ===")
    print(f"BOCPD True Shifts      : {TRUE_CHANGEPOINTS}")
    print(f"BOCPD Detected (all)   : {bocpd.detected_days}")
    print(f"BOCPD Detected (match) : {primary_detected} (MAE = {mae_days:.2f} d, Max Err = {max_err_days} d)")
    print(f"4-State HMM Accuracy   : {hmm.accuracy * 100:.2f}% (Macro F1 = {hmm.macro_f1:.3f}, iters={hmm.n_iter})")
    print(
        f"Early-Warning Alerts   : P={alert_metrics['precision'] * 100:.1f}%, "
        f"R={alert_metrics['recall'] * 100:.1f}%, F1={alert_metrics['f1']:.3f}, "
        f"Median Lead={alert_metrics['median_lead_days']:.1f} d "
        f"(TP={alert_metrics['tp']}, FP={alert_metrics['fp']}, FN={alert_metrics['fn']}, TN={alert_metrics['tn']})"
    )


if __name__ == "__main__":
    main()
