"""
Fits Weibull AFT survival models to predict bearish regime duration. Uses a
model hierarchy: per-asset when n >= MIN_INSTANCES_PER_ASSET, pooled within
asset class when the pool has >= 8 instances, and median-fallback otherwise.
Covariates are StandardScaled before fitting; the scaler and training-set
covariate medians are stored on each model entry for use at prediction time.

Also fits alternative model families (log-normal, log-logistic, Cox PH),
univariate strawman models for each covariate individually, separate models
for crash-origin vs bearish-origin instances, extended OHLCV covariate models,
and OOS covariate models using walk-forward HMM signals. These robustness
checks establish that the near-chance C-index is not Weibull-specific, not
explained by a single covariate, and not resolved by separating sub-types.

Output: data/survival_models.pkl
        results/survival_params.csv
        results/alternative_distributions.csv
        results/univariate_models.csv
        results/subtype_models.csv
        results/extended_covariate_models.csv
        results/oos_covariate_models.csv
"""

import warnings
warnings.filterwarnings("ignore")

import pickle
import numpy as np
import pandas as pd
from lifelines import (
    WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter, CoxPHFitter
)
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler

from config import (
    MIN_INSTANCES_PER_ASSET,
    SURVIVAL_COVARIATES,
    EXTENDED_SURVIVAL_COVARIATES,
    OOS_SURVIVAL_COVARIATES,
    CENSORING_THRESHOLD_DAYS,
    ASSETS, DATA_DIR, RESULTS_DIR,
    USE_EXTENDED_COVARIATES, USE_WALKFORWARD_HMM, USE_SEPARATE_SUBTYPE_MODELS,
)

COVARIATE_COLS = SURVIVAL_COVARIATES


def _fit_weibull(df_fit, cov_cols=None, label="", penalizer=0.1):
    if cov_cols is None:
        cov_cols = COVARIATE_COLS

    df_clean = df_fit[cov_cols + ["duration", "event"]].dropna()
    n_before, n_after = len(df_fit), len(df_clean)
    if n_after < n_before:
        print(f"    [{label}] dropped {n_before - n_after} NaN rows ({n_after} remain)")

    if n_after < max(8, len(cov_cols) * 4):
        print(f"    [{label}] SKIP — too few clean rows ({n_after})")
        return None, None, None, None

    covariate_medians = df_clean[cov_cols].median().to_dict()
    scaler            = StandardScaler()
    df_scaled         = df_clean.copy()
    df_scaled[cov_cols] = scaler.fit_transform(df_clean[cov_cols].values)

    try:
        aft = WeibullAFTFitter(penalizer=penalizer)
        aft.fit(df_scaled, duration_col="duration", event_col="event")
        c_idx = concordance_index(
            df_scaled["duration"], -aft.predict_median(df_scaled), df_scaled["event"]
        )
        return aft, scaler, covariate_medians, float(c_idx)
    except Exception as e:
        print(f"    [{label}] FAILED: {e}")
        return None, None, None, None


def _params_row(ticker, model_type, aft, n, c_idx, cov_cols=None):
    if cov_cols is None:
        cov_cols = COVARIATE_COLS
    rows = []
    try:
        shape = float(aft.params_["rho_"])
    except (KeyError, TypeError):
        shape = np.nan
    for cov in cov_cols:
        try:
            coef = float(aft.params_["lambda_"][cov])
        except (KeyError, TypeError):
            coef = np.nan
        rows.append({
            "ticker": ticker, "model_type": model_type, "covariate": cov,
            "coef": round(coef, 5) if not np.isnan(coef) else np.nan,
            "n": n, "c_index": round(c_idx, 4) if not np.isnan(c_idx) else np.nan,
            "weibull_shape": round(shape, 4) if not np.isnan(shape) else np.nan,
        })
    return rows


def _make_model_entry(aft, scaler, covariate_medians, model_type, pool_n, c_idx):
    return {
        "model": aft, "scaler": scaler, "covariate_medians": covariate_medians,
        "type": model_type, "n": pool_n, "c_index": c_idx,
    }


def fit_all_models(train_df):
    models = {}
    params = []
    asset_classes = train_df["asset_class"].unique()

    for aclass in asset_classes:
        class_df = train_df[train_df["asset_class"] == aclass]
        tickers  = class_df["ticker"].unique()
        print(f"\n  Asset class: {aclass}")

        for ticker in tickers:
            asset_df = class_df[class_df["ticker"] == ticker]
            n        = len(asset_df)
            print(f"    {ticker}: {n} train instances", end="  ")

            if n >= MIN_INSTANCES_PER_ASSET:
                aft, scaler, cov_meds, c_idx = _fit_weibull(asset_df, label=ticker)
                if aft is not None:
                    models[ticker] = _make_model_entry(
                        aft, scaler, cov_meds, "per_asset", n, c_idx
                    )
                    shape = float(aft.params_["rho_"])
                    print(f"→ per-asset  C={c_idx:.3f}  shape={shape:.3f}")
                    params.extend(_params_row(ticker, "per_asset", aft, n, c_idx))
                else:
                    print("→ FAILED, will use class fallback")
            else:
                print(f"→ too few, will use pooled ({aclass})")

        pool_n = len(class_df)
        print(f"    [pool:{aclass}] {pool_n} instances total", end="  ")
        if pool_n >= 8:
            aft_pool, scaler_pool, cov_meds_pool, c_pool = _fit_weibull(
                class_df, label=f"pool:{aclass}"
            )
            if aft_pool is not None:
                pool_key = f"pool_{aclass}"
                models[pool_key] = _make_model_entry(
                    aft_pool, scaler_pool, cov_meds_pool, "pooled", pool_n, c_pool
                )
                print(f"→ pooled  C={c_pool:.3f}")
                for ticker in tickers:
                    if ticker not in models:
                        models[ticker] = models[pool_key]
                        print(f"      {ticker} ← pool_{aclass}")
                        params.extend(
                            _params_row(ticker, f"pooled_{aclass}", aft_pool, pool_n, c_pool)
                        )
            else:
                print("→ pooled FAILED")
        else:
            print("→ too few for pooled")

    for ticker in train_df["ticker"].unique():
        if ticker not in models:
            aclass   = ASSETS[ticker]["class"]
            class_df = train_df[train_df["asset_class"] == aclass]
            median_d = float(class_df["duration"].median())
            models[ticker] = {
                "model": None, "scaler": None,
                "covariate_medians": class_df[COVARIATE_COLS].median().to_dict(),
                "type": "median_fallback", "median_dur": median_d,
                "n": 0, "c_index": np.nan,
            }
            print(f"    {ticker} ← median fallback ({median_d:.1f} days)")
            for cov in COVARIATE_COLS:
                params.append({
                    "ticker": ticker, "model_type": "median_fallback", "covariate": cov,
                    "coef": np.nan, "n": 0, "c_index": np.nan, "weibull_shape": np.nan,
                })

    return models, params


def fit_alternative_distributions(train_df, results_dir, cov_cols=None):
    if cov_cols is None:
        cov_cols = COVARIATE_COLS

    rows     = []
    dist_map = {
        "weibull":     WeibullAFTFitter,
        "lognormal":   LogNormalAFTFitter,
        "loglogistic": LogLogisticAFTFitter,
    }

    groups = [("all_pooled", train_df)]
    for aclass in train_df["asset_class"].unique():
        groups.append((f"pool_{aclass}", train_df[train_df["asset_class"] == aclass]))

    for label, df_grp in groups:
        df_clean = df_grp[cov_cols + ["duration", "event"]].dropna()
        if len(df_clean) < 8:
            continue

        scaler    = StandardScaler()
        df_scaled = df_clean.copy()
        df_scaled[cov_cols] = scaler.fit_transform(df_clean[cov_cols].values)

        for dist_name, FitterClass in dist_map.items():
            try:
                fitter = FitterClass(penalizer=0.1)
                fitter.fit(df_scaled, duration_col="duration", event_col="event")
                preds = fitter.predict_median(df_scaled)
                c_idx = concordance_index(df_scaled["duration"], -preds, df_scaled["event"])
                rows.append({
                    "group": label, "distribution": dist_name,
                    "n": len(df_clean), "c_index": round(float(c_idx), 4),
                })
            except Exception as e:
                rows.append({
                    "group": label, "distribution": dist_name,
                    "n": len(df_clean), "c_index": np.nan, "error": str(e),
                })

        try:
            cph = CoxPHFitter(penalizer=0.1)
            cph.fit(df_scaled[cov_cols + ["duration", "event"]],
                    duration_col="duration", event_col="event")
            c_cox = float(cph.concordance_index_)
            rows.append({
                "group": label, "distribution": "cox_ph",
                "n": len(df_clean), "c_index": round(c_cox, 4),
                "note": "semi-parametric; no shape assumption",
            })
        except Exception as e:
            rows.append({
                "group": label, "distribution": "cox_ph",
                "n": len(df_clean), "c_index": np.nan, "error": str(e),
            })

    alt_df = pd.DataFrame(rows)
    alt_df.to_csv(results_dir + "alternative_distributions.csv", index=False)
    print("\n  Alternative distribution C-index comparison (incl. Cox PH):")
    print(alt_df.to_string(index=False))
    return alt_df


def fit_univariate_models(train_df, results_dir):
    test_covariates = list(COVARIATE_COLS) + ["prior_regime_duration"]
    if USE_EXTENDED_COVARIATES:
        ext_only = [c for c in EXTENDED_SURVIVAL_COVARIATES if c not in COVARIATE_COLS]
        test_covariates = list(COVARIATE_COLS) + ext_only + ["prior_regime_duration"]

    rows   = []
    df_all = train_df.copy()

    print("\n  Univariate models (one covariate at a time):")
    for cov in test_covariates:
        if cov not in df_all.columns:
            continue
        df_cov = df_all[[cov, "duration", "event"]].dropna()
        if len(df_cov) < 8:
            print(f"    {cov:35s}: SKIP (n={len(df_cov)})")
            continue

        scaler    = StandardScaler()
        df_scaled = df_cov.copy()
        df_scaled[[cov]] = scaler.fit_transform(df_cov[[cov]].values)

        try:
            aft = WeibullAFTFitter(penalizer=0.1)
            aft.fit(df_scaled, duration_col="duration", event_col="event")
            c_idx = concordance_index(
                df_scaled["duration"], -aft.predict_median(df_scaled), df_scaled["event"]
            )
            coef  = float(aft.params_["lambda_"][cov])
            shape = float(aft.params_["rho_"])
            print(f"    {cov:35s}: C={float(c_idx):.3f}  coef={coef:+.3f}  shape={shape:.3f}")
            rows.append({
                "covariate": cov, "n": len(df_cov),
                "c_index": round(float(c_idx), 4),
                "coef": round(coef, 4),
                "weibull_shape": round(shape, 4),
            })
        except Exception as e:
            print(f"    {cov:35s}: FAILED ({e})")
            rows.append({
                "covariate": cov, "n": len(df_cov),
                "c_index": np.nan, "coef": np.nan, "weibull_shape": np.nan,
            })

    uni_df = pd.DataFrame(rows)
    uni_df.to_csv(results_dir + "univariate_models.csv", index=False)
    return uni_df


def fit_separate_subtype_models(train_df, results_dir):
    if "sub_type" not in train_df.columns:
        print("  [subtype models] sub_type column not found — run regime_instances.py first")
        return pd.DataFrame()

    rows = []
    print("\n  Separate crash vs bearish subtype models:")

    for sub in ["crash", "bearish"]:
        df_sub = train_df[train_df["sub_type"] == sub]
        n      = len(df_sub)
        label  = f"subtype={sub}"
        print(f"    {label} (n={n})", end="  ")

        if n < 8:
            print("SKIP (too few instances)")
            rows.append({
                "sub_type": sub, "n": n,
                "c_index": np.nan, "weibull_shape": np.nan, "note": "too few",
            })
            continue

        aft, scaler, _, c_idx = _fit_weibull(df_sub, label=label)
        if aft is not None:
            shape = float(aft.params_["rho_"])
            print(f"C={c_idx:.3f}  shape={shape:.3f}")
            rows.append({
                "sub_type": sub, "n": n,
                "c_index": round(c_idx, 4), "weibull_shape": round(shape, 4),
                "note": "",
            })
        else:
            print("FAILED")
            rows.append({
                "sub_type": sub, "n": n,
                "c_index": np.nan, "weibull_shape": np.nan, "note": "fit failed",
            })

    print(f"    pooled_both (n={len(train_df)})", end="  ")
    aft_pool, _, _, c_pool = _fit_weibull(train_df, label="pooled_both")
    if aft_pool is not None:
        shape_p = float(aft_pool.params_["rho_"])
        print(f"C={c_pool:.3f}  shape={shape_p:.3f}")
        rows.append({
            "sub_type": "pooled_both", "n": len(train_df),
            "c_index": round(c_pool, 4), "weibull_shape": round(shape_p, 4),
            "note": "baseline for comparison",
        })

    sub_df = pd.DataFrame(rows)
    sub_df.to_csv(results_dir + "subtype_models.csv", index=False)
    print(sub_df.to_string(index=False))
    return sub_df


def fit_extended_covariate_models(train_df, results_dir):
    ext_cols = [c for c in EXTENDED_SURVIVAL_COVARIATES if c in train_df.columns]
    if not ext_cols:
        print("  [extended covariates] no extended covariate columns found in train_df")
        return pd.DataFrame()

    print("\n  Extended covariate models:")
    rows = []

    groups = [
        ("all_pooled", train_df),
        *[
            (f"pool_{ac}", train_df[train_df["asset_class"] == ac])
            for ac in train_df["asset_class"].unique()
        ],
    ]

    for label, df_grp in groups:
        n = len(df_grp[ext_cols + ["duration", "event"]].dropna())
        print(f"    {label} (n={n})", end="  ")

        _, _, _, c_base = _fit_weibull(df_grp, cov_cols=COVARIATE_COLS,
                                       label=f"{label}_baseline")
        aft_ext, _, _, c_ext = _fit_weibull(df_grp, cov_cols=ext_cols,
                                             label=f"{label}_extended")
        shape_ext = float(aft_ext.params_["rho_"]) if aft_ext is not None else np.nan

        cb_s  = f"{c_base:.3f}" if c_base is not None else "n/a"
        cx_s  = f"{c_ext:.3f}"  if c_ext  is not None else "n/a"
        delta = (c_ext - c_base) if (c_base is not None and c_ext is not None) else np.nan
        dl_s  = f"{delta:+.3f}" if not np.isnan(delta) else "n/a"
        sh_s  = f"{shape_ext:.3f}" if not np.isnan(shape_ext) else "n/a"
        print(f"C_baseline={cb_s}  C_extended={cx_s}  delta={dl_s}  shape={sh_s}")
        rows.append({
            "group": label, "n": n,
            "c_baseline": round(c_base, 4) if c_base is not None else np.nan,
            "c_extended": round(c_ext,  4) if c_ext  is not None else np.nan,
            "delta_c": round(delta, 4) if not np.isnan(delta) else np.nan,
            "weibull_shape_extended": round(shape_ext, 4) if not np.isnan(shape_ext) else np.nan,
            "n_ext_covariates": len(ext_cols),
        })

    ext_df = pd.DataFrame(rows)
    ext_df.to_csv(results_dir + "extended_covariate_models.csv", index=False)
    return ext_df


def fit_oos_covariate_models(train_df, results_dir):
    oos_cols = [c for c in OOS_SURVIVAL_COVARIATES if c in train_df.columns]
    if not oos_cols:
        print("  [OOS models] OOS covariate columns not found — run with USE_WALKFORWARD_HMM=True")
        return pd.DataFrame()

    available = train_df[oos_cols + ["duration", "event"]].dropna()
    n_oos     = len(available)
    print(f"\n  OOS covariate models (walk-forward, n={n_oos} with OOS signals):")

    if n_oos < 8:
        print("  Too few OOS instances — skipping")
        return pd.DataFrame()

    aft, _, _, c_oos        = _fit_weibull(train_df, cov_cols=oos_cols,       label="oos_pooled")
    _, _, _, c_insample     = _fit_weibull(train_df, cov_cols=COVARIATE_COLS, label="insample_pooled")

    shape = float(aft.params_["rho_"]) if aft is not None else np.nan
    print(f"  C_insample={c_insample:.3f}  C_oos={c_oos:.3f}  "
          f"delta={((c_oos or 0) - (c_insample or 0)):+.3f}  shape={shape:.3f}")

    rows = [
        {"covariate_set": "insample_hmm",
         "n": len(train_df[COVARIATE_COLS + ["duration", "event"]].dropna()),
         "c_index": round(c_insample, 4) if c_insample else np.nan},
        {"covariate_set": "walkforward_hmm_oos", "n": n_oos,
         "c_index": round(c_oos, 4) if c_oos else np.nan,
         "weibull_shape": round(shape, 4) if not np.isnan(shape) else np.nan},
    ]
    oos_df = pd.DataFrame(rows)
    oos_df.to_csv(results_dir + "oos_covariate_models.csv", index=False)
    return oos_df


def main():
    print("=" * 65)
    print("  Step 3: Survival model fitting")
    print(f"  Extended covariates: {'ON' if USE_EXTENDED_COVARIATES else 'OFF'}")
    print(f"  OOS covariates:      {'ON' if USE_WALKFORWARD_HMM else 'OFF'}")
    print(f"  Subtype models:      {'ON' if USE_SEPARATE_SUBTYPE_MODELS else 'OFF'}")
    print("=" * 65)

    train_df = pd.read_csv(DATA_DIR + "regime_instances_train.csv")
    print(f"  Loaded {len(train_df)} bearish train instances")

    print(f"\n  Covariate missing rates:")
    all_cov_cols = (EXTENDED_SURVIVAL_COVARIATES if USE_EXTENDED_COVARIATES
                    else COVARIATE_COLS) + ["prior_regime_duration"]
    for col in all_cov_cols:
        if col in train_df.columns:
            miss = train_df[col].isna().mean() * 100
            print(f"    {col:35s}: {miss:.1f}% missing")

    models, params = fit_all_models(train_df)

    fit_alternative_distributions(train_df, RESULTS_DIR)
    fit_univariate_models(train_df, RESULTS_DIR)

    if USE_SEPARATE_SUBTYPE_MODELS:
        fit_separate_subtype_models(train_df, RESULTS_DIR)
    if USE_EXTENDED_COVARIATES:
        fit_extended_covariate_models(train_df, RESULTS_DIR)
    if USE_WALKFORWARD_HMM:
        fit_oos_covariate_models(train_df, RESULTS_DIR)

    with open(DATA_DIR + "survival_models.pkl", "wb") as f:
        pickle.dump(models, f)

    params_df = pd.DataFrame(params)
    params_df.to_csv(RESULTS_DIR + "survival_params.csv", index=False)

    print("\n  Model summary:")
    print(f"  {'Ticker':10s} {'Type':20s} {'n':>5s} {'C-index':>8s}")
    print("  " + "-" * 50)
    seen = set()
    for ticker, entry in models.items():
        if ticker.startswith("pool_"):
            continue
        key = (ticker, entry["type"])
        if key in seen:
            continue
        seen.add(key)
        c     = entry["c_index"]
        c_str = f"{c:.4f}" if (c is not None and not np.isnan(c)) else "  n/a"
        print(f"  {ticker:10s} {entry['type']:20s} {entry['n']:>5d} {c_str:>8s}")

    print(f"\n  Saved → {DATA_DIR}survival_models.pkl")
    print(f"  Saved → {RESULTS_DIR}survival_params.csv")


if __name__ == "__main__":
    main()