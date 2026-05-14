"""
Generates per-day adaptive execution windows for the test period (2023–2024)
from survival model predictions, then runs the main execution comparison.

For each bearish day, looks up the covariates at regime start, calls
predict_remaining_duration, and clips the result to [W_MIN, W_MAX]. Non-bearish
days receive W=1 (TWAP benchmark, no patient-execution edge). The execution
simulation is identical to Paper II Section 3.6: crash and bullish days use the
open price; bearish and transitional days use the midpoint of open and prior
close as a patient limit order approximation.

For each asset and each window in FIXED_WINDOWS plus adaptive, computes the
rolling mean cost difference and its Spearman correlation with entropy. The
primary comparison is adaptive vs W=10 (the Paper II empirical threshold).

Output: data/execution_results.pkl
        results/window_comparison.csv
"""

import warnings
warnings.filterwarnings("ignore")

import pickle
import math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import (
    FIXED_WINDOWS,
    ADAPTIVE_WINDOW_MIN as W_MIN,
    ADAPTIVE_WINDOW_MAX as W_MAX,
    BEARISH_STATES,
    TEST_START, TRAIN_END,
    DATA_DIR, RESULTS_DIR,
)
from survival_utils import predict_remaining_duration


def _simulate_execution(df, states_4):
    d = df.copy()
    d["regime_signal"] = pd.Series(states_4, index=df.index).shift(1)
    d["prior_close"]   = d["Close"].shift(1)
    d["twap_cost"]     = d["Open"]
    d["regime_cost"]   = d["Open"]

    patient_mask = d["regime_signal"].isin([1, 2])
    d.loc[patient_mask, "regime_cost"] = (
        d.loc[patient_mask, "Open"] + d.loc[patient_mask, "prior_close"]
    ) / 2

    d.dropna(subset=["regime_signal", "prior_close"], inplace=True)
    d["cost_diff"] = d["regime_cost"] - d["twap_cost"]
    return d


def generate_adaptive_windows(ticker, res, models, instances_all_df):
    signals   = res["signals"]
    test_mask = res["test_mask"]

    test_signals = signals[test_mask].copy()
    dates        = test_signals.index
    collapsed    = test_signals["collapsed"].values
    entropy      = test_signals["entropy"].values
    stay_prob    = test_signals["stay_prob"].values
    vol          = test_signals["volatility"].values

    test_instances = instances_all_df[
        (instances_all_df["ticker"] == ticker) &
        (instances_all_df["regime_type"] == "bearish") &
        (instances_all_df["in_test"])
    ]
    cov_map = {}
    for _, row in test_instances.iterrows():
        cov_map[row["start_date"]] = {
            "entropy_at_start":      row["entropy_at_start"],
            "stay_prob_at_start":    row["stay_prob_at_start"],
            "volatility_at_start":   row["volatility_at_start"],
            "prior_regime_duration": row["prior_regime_duration"],
        }

    model_entry = models.get(ticker)

    adaptive_windows  = np.ones(len(dates), dtype=float)
    regime_start_idx  = None
    current_regime    = None
    current_start_str = None

    for i in range(len(dates)):
        regime = collapsed[i]
        date_s = str(dates[i].date())

        if regime != current_regime:
            current_regime    = regime
            regime_start_idx  = i
            current_start_str = date_s

        if regime == "non_bearish":
            adaptive_windows[i] = 1
            continue

        days_elapsed = i - regime_start_idx

        covs = cov_map.get(current_start_str, {
            "entropy_at_start":      float(entropy[regime_start_idx])
                                     if not np.isnan(entropy[regime_start_idx]) else np.nan,
            "stay_prob_at_start":    float(stay_prob[regime_start_idx])
                                     if not np.isnan(stay_prob[regime_start_idx]) else np.nan,
            "volatility_at_start":   float(vol[regime_start_idx])
                                     if not np.isnan(vol[regime_start_idx]) else np.nan,
            "prior_regime_duration": 0.0,
        })
        covs["days_elapsed_in_regime"] = days_elapsed

        if model_entry is not None:
            remaining = predict_remaining_duration(model_entry, covs)
        else:
            remaining = 10.0

        w = int(math.ceil(remaining))
        adaptive_windows[i] = float(np.clip(w, W_MIN, W_MAX))

    return pd.Series(adaptive_windows, index=dates, name="adaptive_window")


def _rolling_spearman(signal_series, cost_diff_series, window):
    rolling = cost_diff_series.rolling(int(window), min_periods=int(window)).mean()
    merged  = pd.concat([signal_series, rolling], axis=1).dropna()
    merged.columns = ["signal", "cost_diff_roll"]
    if len(merged) < 10:
        return np.nan, np.nan, len(merged)
    rho, p = spearmanr(merged["signal"].values, merged["cost_diff_roll"].values)
    return float(rho), float(p), len(merged)


def compute_window_comparison(ticker, exec_df, adaptive_windows, signals):
    rows      = []
    entropy_s = signals["entropy"].reindex(exec_df.index)
    cost_diff_s = exec_df["cost_diff"]

    for w in FIXED_WINDOWS:
        rho, p, n = _rolling_spearman(entropy_s, cost_diff_s, w)
        rows.append({
            "ticker":       ticker,
            "window_type":  "fixed",
            "window":       w,
            "rho":          round(rho, 4) if not np.isnan(rho) else None,
            "p_value":      round(p,   4) if not np.isnan(p)   else None,
            "n_obs":        n,
            "significant":  bool(p < 0.05) if not np.isnan(p)   else False,
            "correct_sign": bool(rho < 0)  if not np.isnan(rho) else False,
        })

    try:
        inst_path  = DATA_DIR + "regime_instances_train.csv"
        inst_train = pd.read_csv(inst_path)
        inst_sub   = inst_train[inst_train["regime_type"] == "bearish"]
        ticker_row = inst_sub[inst_sub["ticker"] == ticker]
        if not ticker_row.empty:
            aclass = ticker_row["asset_class"].iloc[0]
            w_mean = float(
                inst_sub[inst_sub["asset_class"] == aclass]["duration"].mean()
            )
            w_mean = float(np.clip(round(w_mean), W_MIN, W_MAX))
        else:
            w_mean = 10.0
    except Exception:
        w_mean = 10.0

    rho_m, p_m, n_m = _rolling_spearman(entropy_s, cost_diff_s, w_mean)
    rows.append({
        "ticker":       ticker,
        "window_type":  "mean_duration",
        "window":       w_mean,
        "rho":          round(rho_m, 4) if not np.isnan(rho_m) else None,
        "p_value":      round(p_m,   4) if not np.isnan(p_m)   else None,
        "n_obs":        n_m,
        "significant":  bool(p_m < 0.05) if not np.isnan(p_m)   else False,
        "correct_sign": bool(rho_m < 0)  if not np.isnan(rho_m) else False,
    })

    adaptive_aligned = adaptive_windows.reindex(exec_df.index)
    adaptive_roll    = pd.Series(index=exec_df.index, dtype=float)
    for i, (date, _) in enumerate(exec_df.iterrows()):
        w_i     = int(adaptive_aligned.get(date, 10))
        start_i = max(0, i - w_i + 1)
        adaptive_roll.iloc[i] = exec_df["cost_diff"].iloc[start_i: i + 1].mean()

    rho_a, p_a, n_a = _rolling_spearman(entropy_s, adaptive_roll, 1)
    rows.append({
        "ticker":       ticker,
        "window_type":  "adaptive",
        "window":       None,
        "rho":          round(rho_a, 4) if not np.isnan(rho_a) else None,
        "p_value":      round(p_a,   4) if not np.isnan(p_a)   else None,
        "n_obs":        n_a,
        "significant":  bool(p_a < 0.05) if not np.isnan(p_a)   else False,
        "correct_sign": bool(rho_a < 0)  if not np.isnan(rho_a) else False,
    })

    return rows


def main():
    print("=" * 65)
    print("  Step 4: Adaptive execution and window comparison")
    print("=" * 65)

    with open(DATA_DIR + "hmm_results.pkl",     "rb") as f:
        hmm_results = pickle.load(f)
    with open(DATA_DIR + "survival_models.pkl", "rb") as f:
        models = pickle.load(f)

    instances_all = pd.read_csv(DATA_DIR + "regime_instances.csv")

    execution_results = {}
    all_comparison    = []

    for ticker, res in hmm_results.items():
        print(f"\n  {ticker}...", end=" ", flush=True)

        df      = res["df"]
        signals = res["signals"]

        if res["n_test"] < 30:
            print("SKIP (too few test days)")
            continue

        states_4  = signals["state_4"].values
        exec_full = _simulate_execution(df, states_4)
        test_mask = exec_full.index >= pd.Timestamp(TEST_START)

        exec_test    = exec_full[test_mask].copy()
        signals_test = signals.reindex(exec_test.index)

        if len(exec_test) < 30:
            print("SKIP (too few test days after execution sim)")
            continue

        adaptive_w = generate_adaptive_windows(ticker, res, models, instances_all)

        execution_results[ticker] = {
            "exec_df":          exec_test,
            "signals":          signals_test,
            "adaptive_windows": adaptive_w,
        }

        comparison = compute_window_comparison(ticker, exec_test, adaptive_w, signals_test)
        all_comparison.extend(comparison)

        n_bearish_test = (signals_test["collapsed"] == "bearish").sum()
        med_adapt      = adaptive_w[signals_test["collapsed"] == "bearish"].median()
        print(f"OK  test_days={len(exec_test)}  "
              f"bearish_days={n_bearish_test}  "
              f"median_adaptive_W={med_adapt:.1f}")

    with open(DATA_DIR + "execution_results.pkl", "wb") as f:
        pickle.dump(execution_results, f)

    comp_df = pd.DataFrame(all_comparison)
    comp_df.to_csv(RESULTS_DIR + "window_comparison.csv", index=False)

    print("\n" + "=" * 65)
    print("  WINDOW COMPARISON: Spearman rho (entropy vs rolling cost_diff)")
    print("  Correctly-signed (rho < 0) means entropy predicts execution edge")
    print("=" * 65)

    pivot = comp_df.copy()
    pivot["w_label"] = pivot.apply(
        lambda r: "adaptive" if r["window_type"] == "adaptive"
                  else f"W={int(r['window'])}",
        axis=1
    )
    pivot = pivot.pivot_table(
        index="ticker", columns="w_label", values="rho", aggfunc="first"
    )
    ordered_cols = [f"W={w}" for w in FIXED_WINDOWS] + ["mean_duration", "adaptive"]
    pivot = pivot[[c for c in ordered_cols if c in pivot.columns]]
    print(pivot.to_string())

    print("\n  Adaptive vs W=10 fixed (Paper II empirical threshold):")
    for ticker in comp_df["ticker"].unique():
        sub   = comp_df[comp_df["ticker"] == ticker]
        w10   = sub[(sub["window_type"] == "fixed") & (sub["window"] == 10)]
        adapt = sub[sub["window_type"] == "adaptive"]
        if w10.empty or adapt.empty:
            continue
        w10_rho   = float(w10["rho"].values[0])
        adapt_rho = float(adapt["rho"].values[0])
        improvement = adapt_rho - w10_rho
        flag = ("✓ ADAPTIVE WINS" if (adapt_rho < 0 and improvement < -0.01) else
                "~ TIE"           if abs(improvement) <= 0.01 else
                "✗ W=10 better")
        print(f"  {ticker:10s}  W=10={w10_rho:+.3f}"
              f"  adaptive={adapt_rho:+.3f}  delta={improvement:+.3f}  {flag}")

    print(f"\n  Saved → {DATA_DIR}execution_results.pkl")
    print(f"  Saved → {RESULTS_DIR}window_comparison.csv")


if __name__ == "__main__":
    main()