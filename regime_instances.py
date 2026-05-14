"""
Extracts one row per contiguous bearish or non-bearish regime run from the
fitted HMM sequence. Each bearish instance records its start and end date,
observed duration (capped at the censoring threshold), event indicator,
primary HMM covariates at onset (entropy, stay probability, volatility),
and optionally OOS covariates from the walk-forward HMM and extended OHLCV
covariates (price shock, volume shock, pre-momentum, intraday range, open gap).
Applies two censoring rules: instances still active at the last sample day are
right-censored, and instances exceeding CENSORING_THRESHOLD_DAYS are censored
at that cap. Splits output into train (start <= TRAIN_END) and test
(start >= TEST_START) sets.

Input:  data/hmm_results.pkl
Output: data/regime_instances.csv
        data/regime_instances_train.csv
        data/regime_instances_test.csv
"""

import warnings
warnings.filterwarnings("ignore")

import pickle
import numpy as np
import pandas as pd

from config import (
    CENSORING_THRESHOLD_DAYS,
    MIN_INSTANCES_PER_ASSET,
    TRAIN_END, TEST_START,
    USE_EXTENDED_COVARIATES,
    USE_WALKFORWARD_HMM,
    DATA_DIR,
)

_LOOKBACK_VOL = 20
_LOOKBACK_MOM = 6
_MIN_IDX_VOL  = 21
_MIN_IDX_MOM  = 6


def _safe_div(num, den, default=np.nan):
    if den is None or (isinstance(den, float) and np.isnan(den)) or den == 0:
        return default
    return num / den


def _compute_extended_covariates(df, i):
    out = {}

    if i >= 1:
        close_t   = float(df["Close"].iloc[i])
        close_tm1 = float(df["Close"].iloc[i - 1])
        out["price_shock_at_start"] = abs(_safe_div(close_t - close_tm1, close_tm1))
    else:
        out["price_shock_at_start"] = np.nan

    if i >= _MIN_IDX_VOL and "Volume" in df.columns:
        vol_today = float(df["Volume"].iloc[i])
        vol_mean  = float(df["Volume"].iloc[i - _LOOKBACK_VOL: i].mean())
        out["volume_shock_at_start"] = _safe_div(vol_today, vol_mean)
    else:
        out["volume_shock_at_start"] = np.nan

    if i >= _MIN_IDX_MOM:
        close_t1 = float(df["Close"].iloc[i - 1])
        close_t6 = float(df["Close"].iloc[i - _LOOKBACK_MOM])
        out["pre_momentum_5d_at_start"] = _safe_div(close_t1 - close_t6, close_t6)
    else:
        out["pre_momentum_5d_at_start"] = np.nan

    if "High" in df.columns and "Low" in df.columns:
        hi = float(df["High"].iloc[i])
        lo = float(df["Low"].iloc[i])
        cl = float(df["Close"].iloc[i])
        out["intraday_range_at_start"] = _safe_div(hi - lo, cl)
    else:
        out["intraday_range_at_start"] = np.nan

    if "Open" in df.columns and i >= 1:
        open_t    = float(df["Open"].iloc[i])
        close_tm1 = float(df["Close"].iloc[i - 1])
        out["open_gap_at_start"] = _safe_div(open_t - close_tm1, close_tm1)
    else:
        out["open_gap_at_start"] = np.nan

    return out


def extract_instances(ticker, res):
    df         = res["df"]
    signals_is = res["signals_insample"]
    signals_wf = res.get("signals_walkforward")

    dates     = df.index
    collapsed = signals_is["collapsed"].values
    state_4   = signals_is["state_4"].values

    entropy_is = signals_is["entropy"].values
    stay_is    = signals_is["stay_prob"].values
    vol_is     = signals_is["volatility"].values

    if signals_wf is not None and USE_WALKFORWARD_HMM:
        entropy_wf = signals_wf["entropy_oos"].reindex(dates).values
        stay_wf    = signals_wf["stay_prob_oos"].reindex(dates).values
    else:
        entropy_wf = np.full(len(dates), np.nan)
        stay_wf    = np.full(len(dates), np.nan)

    instances      = []
    prior_duration = 0

    i = 0
    while i < len(collapsed):
        j = i + 1
        while j < len(collapsed) and collapsed[j] == collapsed[i]:
            j += 1

        duration    = j - i
        regime_type = collapsed[i]
        start_date  = dates[i]
        end_date    = dates[j - 1]

        still_active = (j == len(collapsed))
        exceeds_cap  = duration > CENSORING_THRESHOLD_DAYS
        if still_active or exceeds_cap:
            observed_duration = min(duration, CENSORING_THRESHOLD_DAYS)
            event = 0
        else:
            observed_duration = duration
            event = 1

        raw_state_at_start = int(state_4[i]) if i < len(state_4) else -1
        sub_type           = "crash" if raw_state_at_start == 0 else "bearish"

        ent_is  = float(entropy_is[i]) if not np.isnan(entropy_is[i]) else np.nan
        stay_v  = float(stay_is[i])    if not np.isnan(stay_is[i])    else np.nan
        vol_v   = float(vol_is[i])     if not np.isnan(vol_is[i])     else np.nan

        ent_oos  = float(entropy_wf[i]) if not np.isnan(entropy_wf[i]) else np.nan
        stay_oos = float(stay_wf[i])    if not np.isnan(stay_wf[i])    else np.nan

        ext = {}
        if USE_EXTENDED_COVARIATES:
            ext = _compute_extended_covariates(df, i)

        in_train = start_date <= pd.Timestamp(TRAIN_END)
        in_test  = start_date >= pd.Timestamp(TEST_START)

        row = {
            "ticker":                  ticker,
            "asset_class":             res["asset_class"],
            "regime_type":             regime_type,
            "sub_type":                sub_type,
            "original_state_at_start": raw_state_at_start,
            "start_date":              str(start_date.date()),
            "end_date":                str(end_date.date()),
            "duration":                observed_duration,
            "actual_duration":         duration,
            "event":                   event,
            "entropy_at_start":        round(ent_is,  5) if not np.isnan(ent_is)  else None,
            "stay_prob_at_start":      round(stay_v,  5) if not np.isnan(stay_v)  else None,
            "volatility_at_start":     round(vol_v,   6) if not np.isnan(vol_v)   else None,
            "prior_regime_duration":   prior_duration,
            "entropy_at_start_oos":    round(ent_oos,  5) if not np.isnan(ent_oos)  else None,
            "stay_prob_at_start_oos":  round(stay_oos, 5) if not np.isnan(stay_oos) else None,
            "in_train":                in_train,
            "in_test":                 in_test,
        }

        for k, v in ext.items():
            row[k] = round(float(v), 6) if (v is not None and not np.isnan(v)) else None

        instances.append(row)
        prior_duration = duration
        i = j

    return instances


def _print_summary(df):
    print(f"\n  {'Ticker':10s} {'Class':15s} {'n_bear':>7s} "
          f"{'n_nonbear':>9s} {'med_dur':>8s} {'censored%':>10s} "
          f"{'crash%':>8s} {'oos_ent%':>9s}")
    print("  " + "-" * 82)

    for ticker in df["ticker"].unique():
        sub    = df[df["ticker"] == ticker]
        bear   = sub[sub["regime_type"] == "bearish"]
        nonb   = sub[sub["regime_type"] == "non_bearish"]
        aclass = sub["asset_class"].iloc[0]

        med_d   = bear["duration"].median() if len(bear) > 0 else 0
        cens    = (1 - bear["event"].mean()) * 100 if len(bear) > 0 else 0
        crash_p = (bear["sub_type"] == "crash").mean() * 100 if len(bear) > 0 else 0

        if "entropy_at_start_oos" in bear.columns:
            oos_p = bear["entropy_at_start_oos"].notna().mean() * 100
        else:
            oos_p = 0.0

        print(f"  {ticker:10s} {aclass:15s} {len(bear):>7d} "
              f"{len(nonb):>9d} {med_d:>8.1f} {cens:>9.1f}% "
              f"{crash_p:>7.0f}% {oos_p:>8.0f}%")

    print(f"\n  MIN_INSTANCES_PER_ASSET = {MIN_INSTANCES_PER_ASSET}")
    for ticker in df["ticker"].unique():
        sub  = df[(df["ticker"] == ticker) &
                  (df["regime_type"] == "bearish") &
                  (df["in_train"])]
        flag = "✓ per-asset model" if len(sub) >= MIN_INSTANCES_PER_ASSET \
               else "→ pool within class"
        print(f"  {ticker:10s}  train bearish={len(sub):3d}  {flag}")

    ext_cols = [
        "price_shock_at_start", "volume_shock_at_start",
        "pre_momentum_5d_at_start", "intraday_range_at_start",
        "open_gap_at_start"
    ]
    present = [c for c in ext_cols if c in df.columns]
    if present:
        print(f"\n  Extended covariate missing rates (bearish instances):")
        bear_all = df[df["regime_type"] == "bearish"]
        for c in present:
            miss = bear_all[c].isna().mean() * 100
            print(f"    {c:35s}: {miss:5.1f}% missing")


def main():
    print("=" * 65)
    print("  Step 2: Regime instance extraction")
    print(f"  Extended covariates: {'ON' if USE_EXTENDED_COVARIATES else 'OFF'}")
    print(f"  OOS covariates (walk-forward): {'ON' if USE_WALKFORWARD_HMM else 'OFF'}")
    print("=" * 65)

    with open(DATA_DIR + "hmm_results.pkl", "rb") as f:
        hmm_results = pickle.load(f)

    all_instances = []
    for ticker, res in hmm_results.items():
        instances = extract_instances(ticker, res)
        all_instances.extend(instances)
        n_bear       = sum(1 for inst in instances if inst["regime_type"] == "bearish")
        n_crash_orig = sum(
            1 for inst in instances
            if inst["regime_type"] == "bearish" and inst["sub_type"] == "crash"
        )
        print(f"  {ticker:10s}  {len(instances):3d} total  "
              f"{n_bear:2d} bearish  ({n_crash_orig} crash-origin)")

    df = pd.DataFrame(all_instances)

    assert (df["duration"] > 0).all(), "Zero-duration instances found"
    assert df["event"].isin([0, 1]).all(), "Invalid event values"

    n_bearish    = (df["regime_type"] == "bearish").sum()
    n_nonbearish = (df["regime_type"] == "non_bearish").sum()
    n_censored   = (df["event"] == 0).sum()
    print(f"\n  Total instances:  {len(df)}")
    print(f"  Bearish:          {n_bearish}  |  Non-bearish: {n_nonbearish}")
    print(f"  Censored:         {n_censored} ({n_censored/len(df)*100:.1f}%)")

    _print_summary(df)

    df.to_csv(DATA_DIR + "regime_instances.csv", index=False)

    bear_train = df[(df["regime_type"] == "bearish") & (df["in_train"])].copy()
    bear_test  = df[(df["regime_type"] == "bearish") & (df["in_test"])].copy()

    bear_train.to_csv(DATA_DIR + "regime_instances_train.csv", index=False)
    bear_test.to_csv(DATA_DIR + "regime_instances_test.csv",   index=False)

    print(f"\n  Saved:")
    print(f"    {DATA_DIR}regime_instances.csv         ({len(df)} rows)")
    print(f"    {DATA_DIR}regime_instances_train.csv   ({len(bear_train)} bearish, train)")
    print(f"    {DATA_DIR}regime_instances_test.csv    ({len(bear_test)} bearish, test)")


if __name__ == "__main__":
    main()