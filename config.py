"""
Central configuration for the pipeline. All parameters — assets, date ranges,
model thresholds, file paths, and feature flags — are defined here so that
a single change propagates automatically across every script.

Feature flags:
  USE_WALKFORWARD_HMM         run walk-forward HMM alongside in-sample fit;
                              stores prospective OOS entropy/stay_prob as
                              survival model covariates
  USE_EXTENDED_COVARIATES     compute additional OHLCV covariates at regime
                              onset (price shock, volume shock, pre-momentum,
                              intraday range, open gap)
  USE_EXTENDED_DATE_RANGE     use 2015 start instead of 2020, roughly doubling
                              the number of regime instances
  USE_SEPARATE_SUBTYPE_MODELS fit separate Weibull models for crash-origin vs
                              bearish-origin instances
  USE_OHLC_FILL_MODEL         add optimistic fill series using daily Low
  USE_BLOCK_BOOTSTRAP         serial-correlation-aware block bootstrap for CIs
"""

ASSETS = {
    "SPY":     {"class": "equity_index", "calendar": "trading"},
    "QQQ":     {"class": "equity_index", "calendar": "trading"},
    "IWM":     {"class": "equity_index", "calendar": "trading"},
    "BTC-USD": {"class": "crypto",       "calendar": "continuous"},
    "ETH-USD": {"class": "crypto",       "calendar": "continuous"},
    "GLD":     {"class": "commodity",    "calendar": "trading"},
    "TLT":     {"class": "bond",         "calendar": "trading"},
    "AAPL":    {"class": "equity",       "calendar": "trading"},
}

START_DATE          = "2020-01-01"
START_DATE_EXTENDED = "2015-01-01"
END_DATE            = "2024-12-31"

TRAIN_END  = "2022-12-31"
TEST_START = "2023-01-01"

USE_WALKFORWARD_HMM         = True
USE_EXTENDED_COVARIATES     = True
USE_EXTENDED_DATE_RANGE     = False
USE_SEPARATE_SUBTYPE_MODELS = True
USE_OHLC_FILL_MODEL         = True
USE_BLOCK_BOOTSTRAP         = True

WF_TRAIN_WINDOW      = 252
WF_STEP              = 21
N_PROSPECTIVE_SEEDS  = 10

N_STATES        = 4
N_INIT_SEEDS    = 40
MIN_OCCUPANCY   = 0.03
MIN_REGIME_DAYS = 3

BEARISH_STATES     = [0, 1]
NON_BEARISH_STATES = [2, 3]

MIN_INSTANCES_PER_ASSET            = 8
CENSORING_THRESHOLD_DAYS           = 120
CENSORING_THRESHOLDS_SENSITIVITY   = [90, 120, 150]

SURVIVAL_COVARIATES = [
    "entropy_at_start",
    "stay_prob_at_start",
]

EXTENDED_SURVIVAL_COVARIATES = [
    "entropy_at_start",
    "stay_prob_at_start",
    "price_shock_at_start",
    "volume_shock_at_start",
    "pre_momentum_5d_at_start",
    "intraday_range_at_start",
    "open_gap_at_start",
]

OOS_SURVIVAL_COVARIATES = [
    "entropy_at_start_oos",
    "stay_prob_at_start_oos",
]

ADAPTIVE_WINDOW_MIN = 3
ADAPTIVE_WINDOW_MAX = 21
FIXED_WINDOWS       = [1, 3, 5, 10, 21]

BLOCK_BOOTSTRAP_BLOCK_SIZE = None
BLOCK_BOOTSTRAP_N_REPS     = 1000

DATA_DIR    = "data/"
RESULTS_DIR = "results/"
FIGURES_DIR = "figures/"


def get_start_date():
    return START_DATE_EXTENDED if USE_EXTENDED_DATE_RANGE else START_DATE