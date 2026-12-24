"""Generate synthetic 180-day longitudinal behavioral engagement data.

Produces three CSV datasets inside `data/`:
1. `cohort_daily_series.csv`: 180-day aggregate engagement time series exhibiting
   four injected behavioral regimes (Honeymoon Spike, Stable Habit Plateau,
   Sudden External Shock Drop, Gradual Fatigue Decay).
2. `longitudinal_user_engagement.csv`: 500-user x 180-day panel (90,000 rows)
   with individual random intercepts, transient dips, and staggered downward
   drift onset preceding churn on a 140-user subset.
3. `ground_truth_regimes.csv`: Ground-truth regime definitions, transition days,
   and parameter metadata.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_DAYS = 180
N_USERS = 500
N_CHURNERS = 140

REGIME_SPECS: list[dict[str, object]] = [
    {
        "regime_id": 0,
        "regime_name": "Onboarding Honeymoon Spike",
        "short_name": "Honeymoon Spike",
        "start_day": 1,
        "end_day": 25,
        "target_mean": 78.0,
        "target_std": 3.0,
        "slope_per_day": -0.06,
        "notes": "Elevated initial novelty engagement with moderate day-to-day variance.",
    },
    {
        "regime_id": 1,
        "regime_name": "Stable Habit Plateau",
        "short_name": "Habit Plateau",
        "start_day": 26,
        "end_day": 95,
        "target_mean": 56.0,
        "target_std": 1.6,
        "slope_per_day": 0.0,
        "notes": "Sustained core habit baseline with tight operational variance.",
    },
    {
        "regime_id": 2,
        "regime_name": "Sudden External Shock Drop",
        "short_name": "External Shock",
        "start_day": 96,
        "end_day": 135,
        "target_mean": 37.0,
        "target_std": 3.6,
        "slope_per_day": 0.0,
        "notes": "Abrupt step-down shock at Day 96 accompanied by heightened volatility.",
    },
    {
        "regime_id": 3,
        "regime_name": "Gradual Fatigue Decay",
        "short_name": "Fatigue Decay",
        "start_day": 136,
        "end_day": 180,
        "target_mean": 21.0,
        "target_std": 2.4,
        "slope_per_day": -0.45,
        "notes": "Progressive disengagement ramp starting at Day 136 toward churn floor.",
    },
]


def build_base_cohort_trajectory(rng: np.random.Generator) -> np.ndarray:
    """Construct the clean 180-day underlying regime trajectory."""
    days = np.arange(1, N_DAYS + 1, dtype=float)
    mu = np.zeros(N_DAYS, dtype=float)

    for idx, day in enumerate(days):
        if day <= 25:
            # Days 1-25: Honeymoon Spike around 78 with slight settling
            mu[idx] = 79.0 - 0.06 * (day - 1)
        elif day <= 95:
            # Days 26-95: Stable Habit Plateau around 56
            mu[idx] = 56.0
        elif day <= 135:
            # Days 96-135: Sudden External Shock Drop around 37
            mu[idx] = 37.0
        else:
            # Days 136-180: Gradual Fatigue Decay from 31.0 down to ~11.2
            mu[idx] = 31.0 - 0.45 * (day - 136)

    return mu


def build_cohort_noise(rng: np.random.Generator) -> np.ndarray:
    """Construct regime-heteroscedastic daily macro shocks."""
    noise = np.zeros(N_DAYS, dtype=float)
    for idx in range(N_DAYS):
        day = idx + 1
        if day <= 25:
            noise[idx] = rng.normal(0.0, 2.8)
        elif day <= 95:
            noise[idx] = rng.normal(0.0, 1.5)
        elif day <= 135:
            noise[idx] = rng.normal(0.0, 3.6)
        else:
            noise[idx] = rng.normal(0.0, 2.2)
    return noise


def generate_datasets(output_dir: Path) -> None:
    """Generate and persist cohort, longitudinal user, and ground-truth CSVs."""
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    days = np.arange(1, N_DAYS + 1, dtype=int)
    base_mu = build_base_cohort_trajectory(rng)
    macro_noise = build_cohort_noise(rng)
    cohort_target = np.clip(base_mu + macro_noise, 0.0, 100.0)

    # Regime ID lookup per day
    regime_ids = np.zeros(N_DAYS, dtype=int)
    regime_names: list[str] = []
    for i, day in enumerate(days):
        if day <= 25:
            rid, rname = 0, "Onboarding Honeymoon Spike"
        elif day <= 95:
            rid, rname = 1, "Stable Habit Plateau"
        elif day <= 135:
            rid, rname = 2, "Sudden External Shock Drop"
        else:
            rid, rname = 3, "Gradual Fatigue Decay"
        regime_ids[i] = rid
        regime_names.append(rname)

    # Ground-truth regimes table
    gt_df = pd.DataFrame(REGIME_SPECS)
    gt_df["is_changepoint_start"] = gt_df["start_day"] > 1
    gt_df.to_csv(output_dir / "ground_truth_regimes.csv", index=False)

    # Assign user-level churn status (shuffle so user IDs aren't sorted by label)
    churn_flags = np.zeros(N_USERS, dtype=int)
    churn_indices = rng.choice(N_USERS, size=N_CHURNERS, replace=False)
    churn_flags[churn_indices] = 1

    # Individual user parameters
    user_intercepts = rng.normal(0.0, 5.5, size=N_USERS)
    user_noise_scales = rng.uniform(2.6, 4.8, size=N_USERS)
    user_shock_sensitivity = rng.uniform(0.85, 1.15, size=N_USERS)

    # Pre-allocate longitudinal matrix (500 x 180)
    engagement_mat = np.zeros((N_USERS, N_DAYS), dtype=float)
    active_mat = np.ones((N_USERS, N_DAYS), dtype=int)
    drift_start_arr = np.full(N_USERS, -1, dtype=int)
    churn_day_arr = np.full(N_USERS, -1, dtype=int)

    for u in range(N_USERS):
        # Individualized baseline trajectory following global regime shifts
        u_base = cohort_target.copy()
        # Scale external shock drop magnitude mildly per user
        shock_mask = days >= 96
        u_base[shock_mask] = cohort_target[shock_mask] - (user_shock_sensitivity[u] - 1.0) * 14.0
        u_base = u_base + user_intercepts[u]

        # Personal daily stochastic fluctuation
        u_noise = rng.normal(0.0, user_noise_scales[u], size=N_DAYS)
        u_series = u_base + u_noise

        # Inject 1-2 realistic transient dips on retained users (false-alarm realism)
        if churn_flags[u] == 0:
            n_dips = int(rng.choice([0, 1, 2], p=[0.62, 0.28, 0.10]))
            for _ in range(n_dips):
                dip_day = int(rng.integers(32, 130))
                dip_len = int(rng.integers(1, 3))
                dip_mag = float(rng.uniform(7.0, 13.5))
                end_d = min(N_DAYS, dip_day + dip_len)
                u_series[dip_day:end_d] -= dip_mag
            # Mild random single-point outlier on ~12% of retained users (severe false alarm pressure)
            if rng.random() < 0.12:
                out_day = int(rng.integers(35, 130))
                u_series[out_day : min(N_DAYS, out_day + 4)] -= float(rng.uniform(9.0, 15.0))
        else:
            # Staggered downward drift onset preceding churn
            # Sample onset across Plateau & Early Shock so lead times are crisp
            drift_start = int(rng.integers(42, 148))
            lead_window = int(rng.integers(11, 27))
            churn_day = min(N_DAYS - 1, drift_start + lead_window)
            # Ensure at least 10 days of observable pre-churn drift
            if churn_day - drift_start < 10:
                drift_start = max(35, churn_day - 12)

            drift_start_arr[u] = drift_start
            churn_day_arr[u] = churn_day

            step_drop = float(rng.uniform(5.5, 10.5))
            slope_drop = float(rng.uniform(1.3, 2.3))

            for d_idx in range(drift_start - 1, N_DAYS):
                day_num = d_idx + 1
                if day_num < churn_day:
                    elapsed = day_num - drift_start
                    # Smooth-to-accelerating behavioral drift away from user habit baseline
                    drift_delta = step_drop + slope_drop * elapsed
                    u_series[d_idx] -= drift_delta
                else:
                    # Churned: inactive floor with near-zero occasional pings
                    u_series[d_idx] = abs(rng.normal(1.2, 1.4))
                    active_mat[u, d_idx] = 0

        engagement_mat[u] = np.clip(u_series, 0.0, 100.0)

    # Save longitudinal user panel CSV (90,000 rows)
    user_ids = np.repeat([f"U{i + 1:04d}" for i in range(N_USERS)], N_DAYS)
    day_col = np.tile(days, N_USERS)
    regime_col = np.tile(regime_ids, N_USERS)
    churn_col = np.repeat(churn_flags, N_DAYS)
    drift_col = np.repeat(drift_start_arr, N_DAYS)
    churn_day_col = np.repeat(churn_day_arr, N_DAYS)

    user_df = pd.DataFrame(
        {
            "user_id": user_ids,
            "day": day_col,
            "engagement_score": np.round(engagement_mat.ravel(), 3),
            "is_active": active_mat.ravel(),
            "global_regime_id": regime_col,
            "will_churn": churn_col,
            "drift_start_day": drift_col,
            "churn_day": churn_day_col,
        }
    )
    user_df.to_csv(output_dir / "longitudinal_user_engagement.csv", index=False)

    # Aggregate cohort daily series
    retained_mask = churn_flags == 0
    retained_mean = engagement_mat[retained_mask].mean(axis=0)
    all_mean = engagement_mat.mean(axis=0)
    all_std = engagement_mat.std(axis=0)
    retained_std = engagement_mat[retained_mask].std(axis=0)
    retained_median = np.median(engagement_mat[retained_mask], axis=0)
    active_count = active_mat.sum(axis=0)
    daily_sessions_est = np.round(retained_mean * 12.5).astype(int)

    cohort_df = pd.DataFrame(
        {
            "day": days,
            "cohort_engagement_score": np.round(retained_mean, 4),
            "all_users_mean_engagement": np.round(all_mean, 4),
            "cohort_std": np.round(retained_std, 4),
            "all_users_std": np.round(all_std, 4),
            "cohort_median": np.round(retained_median, 4),
            "active_users": active_count,
            "est_daily_sessions_per_100": daily_sessions_est,
            "true_regime_id": regime_ids,
            "true_regime_name": regime_names,
            "is_true_changepoint": np.isin(days, [26, 96, 136]).astype(int),
        }
    )
    cohort_df.to_csv(output_dir / "cohort_daily_series.csv", index=False)

    print(
        f"Generated datasets in {output_dir}:\n"
        f"  - cohort_daily_series.csv: {len(cohort_df)} rows\n"
        f"  - longitudinal_user_engagement.csv: {len(user_df)} rows "
        f"({N_USERS} users, {N_CHURNERS} churning)\n"
        f"  - ground_truth_regimes.csv: {len(gt_df)} regimes"
    )


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent
    generate_datasets(data_dir)
