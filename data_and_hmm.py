"""
Downloads daily OHLCV data via yfinance and fits a 4-state Gaussian HMM for
each asset over the full study window (2020–2024). When USE_WALKFORWARD_HMM
is True, also runs a rolling walk-forward fit (252-day train, 21-day step)
to produce prospective OOS entropy and stay_prob signals; these are stored
separately as signals_walkforward and used by regime_instances.py as
covariates for the survival model. The in-sample HMM is always fitted and
used for regime boundary detection and the execution cost analysis, consistent
with the Paper II approach that treats in-sample signals as informative at the
population level even though they cannot predict individual regime duration.

Output: data/hmm_results.pkl
"""

import warnings
warnings.filterwarnings("ignore")

import pickle
import numpy as np
import pandas as pd
import yfinance as yf

from regime import fit_hmm_4state, smooth_regimes, walk_forward_regimes
from config import (
    ASSETS, END_DATE, TRAIN_END, TEST_START,
    N_STATES, MIN_REGIME_DAYS,
    BEARISH_STATES, DATA_DIR,
    USE_WALKFORWARD_HMM, WF_TRAIN_WINDOW, WF_STEP,
    USE_EXTENDED_DATE_RANGE, START_DATE, START_DATE_EXTENDED,
)

_START = START_DATE_EXTENDED if USE_EXTENDED_DATE_RANGE else START_DATE


def _fetch(ticker):
    df = yf.download(ticker, start=_START, end=END_DATE,
                     progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if "volume" not in df.columns and "Volume" in df.columns:
        df["volume"] = df["Volume"]
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def _collapse(labeled_states):
    return np.where(
        np.isin(labeled_states, BEARISH_STATES),
        "bearish", "non_bearish"
    )


def _compute_entropy_stay_insample(states, model, scaler, df):
    feat_cols   = ["returns", "volatility", "momentum",
                   "trend", "drawdown", "volume_lead"]
    feat_matrix = df[feat_cols].dropna()
    scaled      = scaler.transform(feat_matrix.values)

    ordered_cols = [model._state_map[r] for r in range(model.n_components)]
    probs        = model.predict_proba(scaled)
    probs        = probs[:, np.argsort(ordered_cols)]

    entropy   = -np.sum(probs * np.log(probs + 1e-8), axis=1)
    entropy_s = pd.Series(entropy, index=feat_matrix.index)

    stay_probs_raw = np.array([
        float(model.transmat_[
            {v: k for k, v in model._state_map.items()}[int(s)],
            {v: k for k, v in model._state_map.items()}[int(s)]
        ])
        for s in states
    ])
    stay_s = pd.Series(stay_probs_raw, index=df.index[:len(states)])

    return entropy_s, stay_s


def _build_signals_df(states, entropy_s, stay_s, df):
    collapsed  = _collapse(states)
    stability  = np.zeros(len(states))
    stability[1:] = (states[1:] == states[:-1]).astype(float)

    return pd.DataFrame({
        "state_4":   states,
        "collapsed": collapsed,
        "entropy":   entropy_s.reindex(df.index).values,
        "stay_prob": stay_s.reindex(df.index).values,
        "stability": stability,
        "confidence": (
            0.7 * (1.0 - entropy_s.reindex(df.index).values / np.log(N_STATES))
            + 0.3 * stability
        ),
        "volatility": df["Close"].pct_change().rolling(10).std().values,
    }, index=df.index)


def _run_walkforward(df):
    all_states, all_conf, all_entropy, all_stay = walk_forward_regimes(
        df,
        n_states     = N_STATES,
        train_window = WF_TRAIN_WINDOW,
        step         = WF_STEP,
    )

    valid       = all_states != -1
    entropy_arr = np.where(valid, all_entropy, np.nan)
    stay_arr    = np.where(valid, all_stay,    np.nan)

    n     = len(df)
    wf_df = pd.DataFrame({
        "entropy_oos":   entropy_arr[:n],
        "stay_prob_oos": stay_arr[:n],
    }, index=df.index[:n])

    oos_frac = valid[:n].mean() * 100
    return wf_df, oos_frac


def process_asset(ticker):
    print(f"  {ticker}...", end=" ", flush=True)

    raw = _fetch(ticker)
    if raw.empty or len(raw) < 120:
        print("SKIP (insufficient data)")
        return None

    states, conf, model, scaler, df = fit_hmm_4state(raw)
    if states is None:
        print("FAILED (HMM fit)")
        return None

    states = smooth_regimes(states, min_duration=MIN_REGIME_DAYS)

    entropy_is, stay_is  = _compute_entropy_stay_insample(states, model, scaler, df)
    signals_insample     = _build_signals_df(states, entropy_is, stay_is, df)

    signals_walkforward = None
    oos_frac            = 0.0
    if USE_WALKFORWARD_HMM and len(df) > WF_TRAIN_WINDOW + WF_STEP:
        try:
            wf_df, oos_frac     = _run_walkforward(df)
            signals_walkforward = wf_df
        except Exception as e:
            print(f"[WF WARN {ticker}] {e} — falling back to in-sample", end=" ")

    signals = signals_insample.copy()
    if signals_walkforward is not None:
        oos_mask = signals_walkforward["entropy_oos"].notna()
        signals.loc[oos_mask, "entropy"]   = signals_walkforward.loc[oos_mask, "entropy_oos"].values
        signals.loc[oos_mask, "stay_prob"] = signals_walkforward.loc[oos_mask, "stay_prob_oos"].values

    train_mask   = df.index <= pd.Timestamp(TRAIN_END)
    test_mask    = df.index >= pd.Timestamp(TEST_START)
    bearish_pct  = (signals_insample["collapsed"] == "bearish").mean() * 100
    wf_str       = f"  wf_oos={oos_frac:.0f}%" if USE_WALKFORWARD_HMM else ""
    print(f"OK  n={len(df)}  bearish={bearish_pct:.0f}%{wf_str}")

    return {
        "ticker":              ticker,
        "asset_class":         ASSETS[ticker]["class"],
        "df":                  df,
        "signals":             signals,
        "signals_insample":    signals_insample,
        "signals_walkforward": signals_walkforward,
        "train_mask":          train_mask,
        "test_mask":           test_mask,
        "method":              "walkforward+insample" if USE_WALKFORWARD_HMM else "in-sample",
        "n_total":             len(df),
        "n_train":             int(train_mask.sum()),
        "n_test":              int(test_mask.sum()),
    }


def main():
    print("=" * 65)
    print("  Step 1: Data download and HMM fitting")
    print(f"  Period: {_START} → {END_DATE}")
    print(f"  Walk-forward HMM: {'ON' if USE_WALKFORWARD_HMM else 'OFF'}")
    print(f"  Extended date range: {'ON (2015-)' if USE_EXTENDED_DATE_RANGE else 'OFF (2020-)'}")
    print("=" * 65)

    results = {}
    failed  = []

    for ticker in ASSETS:
        res = process_asset(ticker)
        if res is not None:
            results[ticker] = res
        else:
            failed.append(ticker)

    print(f"\n  Fitted: {len(results)}/{len(ASSETS)} assets")
    if failed:
        print(f"  Failed: {failed}")

    print("\n  Asset summary:")
    print(f"  {'Ticker':10s} {'n_total':>8s} {'n_train':>8s} {'n_test':>7s} "
          f"{'bearish%':>9s} {'method':>22s}")
    print("  " + "-" * 68)
    for ticker, res in results.items():
        signals  = res["signals_insample"]
        bear_pct = (signals["collapsed"] == "bearish").mean() * 100
        print(f"  {ticker:10s} {res['n_total']:>8d} {res['n_train']:>8d} "
              f"{res['n_test']:>7d} {bear_pct:>8.1f}% {res['method']:>22s}")

    if USE_WALKFORWARD_HMM:
        print("\n  Walk-forward OOS coverage (fraction of days with OOS signals):")
        for ticker, res in results.items():
            wf = res.get("signals_walkforward")
            if wf is not None:
                cov      = wf["entropy_oos"].notna().mean() * 100
                test_cov = wf.loc[res["test_mask"], "entropy_oos"].notna().mean() * 100
                print(f"  {ticker:10s}  overall={cov:.0f}%  test_period={test_cov:.0f}%")

    save_path = DATA_DIR + "hmm_results.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(results, f)
    print(f"\n  Saved → {save_path}")


if __name__ == "__main__":
    main()