"""
run_paper3.py
=============
Entry point. Run this file to reproduce all results from:

  "Regime Survival Forecasting for Adaptive Execution:
   Beyond Fixed Aggregation Windows"

Usage:
    python run_paper3.py
    python run_paper3.py --steps 1 2 3    # run only specific steps
    python run_paper3.py --skip-plots     # skip figure generation

Pipeline:
    Step 1: Download 5 years of data, fit 4-state HMM per asset
    Step 2: Extract bearish regime instances for survival analysis
    Step 3: Fit Weibull AFT survival models (per-asset or pooled)
    Step 4: Generate adaptive windows, run execution comparison
    Step 5: Statistical analysis, robustness checks, result tables
    Step 6: Generate all figures

Outputs:
    data/hmm_results.pkl
    data/regime_instances.csv
    data/regime_instances_train.csv
    data/regime_instances_test.csv
    data/survival_models.pkl
    data/execution_results.pkl
    results/survival_params.csv
    results/window_comparison.csv
    results/table1_survival_fit.csv
    results/table2_covariate_coefs.csv
    results/table3_window_comparison.csv
    results/table4_subgroup.csv
    results/robustness_bootstrap.csv
    figures/fig1_duration_distributions.png
    figures/fig2_survival_curves.png
    figures/fig3_adaptive_window_dist.png
    figures/fig4_window_comparison.png
    figures/fig5_subgroup_analysis.png
    figures/fig6_covariate_heatmap.png
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import pickle
import time
from pathlib import Path

import pandas as pd

from config import DATA_DIR, RESULTS_DIR, FIGURES_DIR

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run Paper 3 survival execution pipeline"
    )
    parser.add_argument(
        "--steps", nargs="+", type=int, default=list(range(1, 7)),
        metavar="N",
        help="Which steps to run (1-6). Default: all."
    )
    parser.add_argument(
        "--skip-plots", action="store_true",
        help="Skip figure generation (Step 6)."
    )
    return parser.parse_args()

def step1_data_and_hmm():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "data_and_hmm", "data_and_hmm.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def step2_regime_instances():
    import importlib, sys
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "regime_instances", "regime_instances.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def step3_survival_model():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "survival_model", "survival_model.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def step4_adaptive_execution():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "adaptive_execution", "adaptive_execution.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def step5_analysis():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "analysis", "analysis.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def step6_plots():
    from plotting import plot_all

    with open(DATA_DIR + "execution_results.pkl", "rb") as f:
        exec_results = pickle.load(f)
    with open(DATA_DIR + "survival_models.pkl", "rb") as f:
        models = pickle.load(f)

    instances_df = pd.read_csv(DATA_DIR + "regime_instances.csv")
    comp_df      = pd.read_csv(RESULTS_DIR + "window_comparison.csv")

    try:
        subgroup_df = pd.read_csv(RESULTS_DIR + "table4_subgroup.csv")
    except FileNotFoundError:
        subgroup_df = None

    try:
        params_df = pd.read_csv(RESULTS_DIR + "survival_params.csv")
    except FileNotFoundError:
        params_df = None

    plot_all(exec_results, models, instances_df, comp_df,
             subgroup_df=subgroup_df, params_df=params_df)


STEP_NAMES = {
    1: "Data download and HMM fitting",
    2: "Regime instance extraction",
    3: "Weibull AFT survival model fitting",
    4: "Adaptive execution and window comparison",
    5: "Statistical analysis and result tables",
    6: "Figure generation",
}

STEP_FNS = {
    1: step1_data_and_hmm,
    2: step2_regime_instances,
    3: step3_survival_model,
    4: step4_adaptive_execution,
    5: step5_analysis,
    6: step6_plots,
}


def main():
    args  = _parse_args()
    steps = args.steps
    if args.skip_plots and 6 in steps:
        steps = [s for s in steps if s != 6]

    for d in [DATA_DIR, RESULTS_DIR, FIGURES_DIR]:
        Path(d).mkdir(exist_ok=True)

    print("=" * 65)
    print("  Regime Survival Forecasting for Adaptive Execution")
    print("=" * 65)
    print(f"  Running steps: {steps}")
    print()

    total_start = time.time()

    for step in steps:
        if step not in STEP_FNS:
            print(f"  [WARN] Step {step} does not exist, skipping")
            continue

        print(f"\n[{step}/{max(steps)}] {STEP_NAMES[step]}")
        print("-" * 65)
        t0 = time.time()
        try:
            STEP_FNS[step]()
            elapsed = time.time() - t0
            print(f"\n  ✓ Step {step} completed in {elapsed:.1f}s")
        except Exception as e:
            import traceback
            print(f"\n  ✗ Step {step} FAILED: {e}")
            traceback.print_exc()
            print("  Halting pipeline.")
            break

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 65)
    print(f"  Pipeline finished in {total_elapsed:.1f}s")
    print("=" * 65)

    print("\n  Output files:")
    for d, label in [(DATA_DIR, "data/"), (RESULTS_DIR, "results/"),
                     (FIGURES_DIR, "figures/")]:
        files = sorted(Path(d).glob("*"))
        if files:
            print(f"\n  {label}")
            for f in files:
                size_kb = f.stat().st_size / 1024
                print(f"    {f.name:<45s} {size_kb:>7.1f} KB")


if __name__ == "__main__":
    main()