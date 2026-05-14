"""
Shared prediction utility used by survival_model.py and adaptive_execution.py.

predict_remaining_duration takes a fitted model entry and covariates measured
at regime start and returns the predicted remaining duration in days at day t,
computed as max(1, median_T - days_elapsed). NaN covariates are imputed with
training-set medians stored on the model entry, and the same StandardScaler
used during fitting is applied before calling predict_median.
"""

import numpy as np
import pandas as pd

from config import SURVIVAL_COVARIATES, CENSORING_THRESHOLD_DAYS

COVARIATE_COLS = SURVIVAL_COVARIATES


def predict_remaining_duration(model_entry, covariate_row):
    days_elapsed = float(covariate_row.get("days_elapsed_in_regime", 0))

    if model_entry["type"] == "median_fallback":
        total = float(model_entry.get("median_dur", 10.0))

    else:
        aft         = model_entry["model"]
        scaler      = model_entry.get("scaler")
        cov_medians = model_entry.get("covariate_medians", {})

        row_df = pd.DataFrame([
            {c: covariate_row.get(c, np.nan) for c in COVARIATE_COLS}
        ])

        for col in COVARIATE_COLS:
            if row_df[col].isna().any():
                row_df[col] = row_df[col].fillna(cov_medians.get(col, 0.0))

        if scaler is not None:
            row_df[COVARIATE_COLS] = scaler.transform(row_df[COVARIATE_COLS].values)

        try:
            total = float(aft.predict_median(row_df).iloc[0])
        except Exception:
            total = float(model_entry.get("median_dur", 10.0))

    remaining = float(np.clip(max(1.0, total - days_elapsed),
                               1, CENSORING_THRESHOLD_DAYS))
    return remaining