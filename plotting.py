"""
plotting_p3.py
==============
All figures for Paper 3:
  "Regime Survival Forecasting for Adaptive Execution: Beyond Fixed Aggregation Windows"

Figure 1: Regime instance duration distributions per asset (violin + rug)
Figure 2: Weibull survival curves per asset (fitted on train, evaluated OOS)
Figure 3: Adaptive window distribution on bearish days (per asset, box plots)
Figure 4: Main result: adaptive vs fixed-window Spearman rho (bar chart)
Figure 5: Subgroup analysis: adaptive advantage by duration deviation
Figure 6: Covariate coefficient heatmap from Weibull AFT
Figure 7: Sample size simulation: number of bearish regime instances

Style mirrors Paper 2 plotting.py: Agg backend, 150 dpi, tight_layout.
"""

import warnings
warnings.filterwarnings("ignore")

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm

from config import FIXED_WINDOWS, ADAPTIVE_WINDOW_MIN, ADAPTIVE_WINDOW_MAX, DATA_DIR, RESULTS_DIR, FIGURES_DIR

COLOURS = {
    "adaptive":    "#e74c3c", 
    "fixed_best":  "#2ecc71", 
    "fixed_other": "#95a5a6",   
    "bearish":     "#e74c3c",
    "non_bearish": "#2ecc71",
    "neutral":     "#3498db",
}
ASSET_COLOURS = {
    "SPY":     "#2ecc71", "QQQ": "#00d4ff", "IWM": "#f39c12",
    "BTC-USD": "#e74c3c", "ETH-USD": "#c0392b",
    "GLD":     "#f1c40f", "TLT": "#9b59b6", "AAPL": "#1abc9c",
}

def plot_duration_distributions(instances_df, save_path):
    from config import CENSORING_THRESHOLD_DAYS

    bear = instances_df[instances_df["regime_type"] == "bearish"].copy()
    tickers = bear["ticker"].unique()
    n = len(tickers)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharey=False)
    axes = axes.flatten()

    for i, ticker in enumerate(sorted(tickers)):
        ax  = axes[i]
        sub = bear[bear["ticker"] == ticker]["actual_duration"].values

        if len(sub) >= 4:
            parts = ax.violinplot(sub, positions=[0], showmedians=True,
                                  showextrema=True)
            for pc in parts["bodies"]:
                pc.set_facecolor(ASSET_COLOURS.get(ticker, "#3498db"))
                pc.set_alpha(0.6)
            parts["cmedians"].set_color("white")
            parts["cmedians"].set_linewidth(2)

        ax.axhline(CENSORING_THRESHOLD_DAYS, color="#e74c3c",
                   linestyle="--", linewidth=1, alpha=0.7,
                   label=f"censor cap ({CENSORING_THRESHOLD_DAYS}d)")

        jitter = np.random.default_rng(0).uniform(-0.05, 0.05, size=len(sub))
        ax.scatter(jitter, sub, alpha=0.4, s=12,
                   color=ASSET_COLOURS.get(ticker, "#3498db"), zorder=3)

        ax.set_title(ticker, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_ylabel("Duration (days)", fontsize=8)
        n_inst  = len(sub)
        med_dur = np.median(sub) if len(sub) > 0 else 0
        ax.set_xlabel(f"n={n_inst}  med={med_dur:.0f}d", fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        "Bearish Regime Duration Distributions per Asset\n"
        "Red dashed line = right-censoring threshold",
        fontsize=11, y=1.01
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")

def plot_survival_curves(models, instances_df, save_path):
    try:
        from lifelines import KaplanMeierFitter
    except ImportError:
        print("  [Fig 2] lifelines not installed, skipping survival curves")
        return

    tickers = [k for k in models if not k.startswith("pool_")]
    n_plot  = len(tickers)
    ncols   = 4
    nrows   = (n_plot + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows))
    axes = np.array(axes).flatten()

    for i, ticker in enumerate(sorted(tickers)):
        ax    = axes[i]
        entry = models[ticker]

        test_inst = instances_df[
            (instances_df["ticker"] == ticker) &
            (instances_df["regime_type"] == "bearish") &
            (instances_df["in_test"])
        ]
        if len(test_inst) >= 3:
            kmf = KaplanMeierFitter()
            kmf.fit(test_inst["duration"], event_observed=test_inst["event"],
                    label="KM (test)")
            kmf.plot_survival_function(ax=ax, ci_show=True,
                                        color="#3498db", linewidth=1.5)
        if entry["type"] != "median_fallback" and entry["model"] is not None:
            aft = entry["model"]
            try:
                from config import SURVIVAL_COVARIATES
                train_inst = instances_df[
                    (instances_df["ticker"] == ticker) &
                    (instances_df["regime_type"] == "bearish") &
                    (instances_df["in_train"])
                ]
                mean_row = pd.DataFrame([{
                    c: train_inst[c].mean() for c in SURVIVAL_COVARIATES
                    if c in train_inst.columns
                }])
                t_grid = np.linspace(1, 120, 200)
                sf     = aft.predict_survival_function(mean_row, times=t_grid)
                ax.plot(t_grid, sf.values.flatten(),
                        color=ASSET_COLOURS.get(ticker, "#e74c3c"),
                        linewidth=2, linestyle="--", label="Weibull AFT (train mean cov.)")
            except Exception:
                pass

        ax.set_title(ticker, fontsize=9, fontweight="bold")
        ax.set_xlabel("Days", fontsize=8)
        ax.set_ylabel("S(t)", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(linestyle="--", alpha=0.4, linewidth=0.5)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        "Weibull AFT Survival Curves vs Kaplan-Meier (test set)\n"
        "Bearish regime duration, fitted on train, validated on test",
        fontsize=11, y=1.01
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")

def plot_adaptive_window_dist(exec_results, save_path):
    data    = {}
    for ticker, er in exec_results.items():
        sigs = er["signals"]
        aw   = er["adaptive_windows"]
        bear_mask = (sigs["collapsed"] == "bearish").reindex(aw.index).fillna(False)
        bear_w    = aw[bear_mask].dropna()
        if len(bear_w) > 0:
            data[ticker] = bear_w.values

    if not data:
        print("  [Fig 3] No adaptive window data, skipping")
        return

    tickers = sorted(data.keys())
    vals    = [data[t] for t in tickers]
    colours = [ASSET_COLOURS.get(t, "#95a5a6") for t in tickers]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bp = ax.boxplot(vals, patch_artist=True, notch=False,
                    medianprops=dict(color="white", linewidth=2))
    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.75)

    ax.axhline(ADAPTIVE_WINDOW_MIN, color="#e74c3c", linestyle="--",
               linewidth=1.2, label=f"W_min = {ADAPTIVE_WINDOW_MIN}")
    ax.axhline(ADAPTIVE_WINDOW_MAX, color="#e67e22", linestyle="--",
               linewidth=1.2, label=f"W_max = {ADAPTIVE_WINDOW_MAX}")

    ax.set_xticks(range(1, len(tickers) + 1))
    ax.set_xticklabels(tickers, fontsize=9)
    ax.set_ylabel("Adaptive window W (days)", fontsize=10)
    ax.set_title(
        "Adaptive Execution Window Distribution, Bearish Days (Test Period)\n"
        "Survival model predictions clipped to [W_min, W_max]",
        fontsize=10
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")

def plot_window_comparison(comp_df, save_path):
    tickers  = comp_df["ticker"].unique()
    n_tickers = len(tickers)
    windows_fixed = FIXED_WINDOWS
    n_bars    = len(windows_fixed) + 1  
    width     = 0.12
    x         = np.arange(n_tickers)

    fig, ax = plt.subplots(figsize=(13, 5))

    for bi, w in enumerate(windows_fixed):
        sub    = comp_df[(comp_df["window_type"] == "fixed") & (comp_df["window"] == w)]
        rhos   = [sub[sub["ticker"] == t]["rho"].values[0]
                  if len(sub[sub["ticker"] == t]) > 0 else np.nan
                  for t in tickers]
        colour = COLOURS["fixed_other"]
        ax.bar(x + bi * width, rhos, width=width * 0.9,
               color=colour, alpha=0.65, label=f"W={w}")
    sub_adap = comp_df[comp_df["window_type"] == "adaptive"]
    rhos_a   = [sub_adap[sub_adap["ticker"] == t]["rho"].values[0]
                if len(sub_adap[sub_adap["ticker"] == t]) > 0 else np.nan
                for t in tickers]
    ax.bar(x + len(windows_fixed) * width, rhos_a, width=width * 0.9,
           color=COLOURS["adaptive"], alpha=0.9, label="Adaptive", zorder=3)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x + (n_bars - 1) * width / 2)
    ax.set_xticklabels(tickers, fontsize=9)
    ax.set_ylabel(r"Spearman $\rho$ (entropy vs rolling cost_diff)", fontsize=10)
    ax.set_title(
        "Adaptive vs Fixed Aggregation Windows, Spearman $\\rho$ per Asset (Test Period)\n"
        "Negative $\\rho$ = entropy predicts execution edge  |  Red bars = adaptive",
        fontsize=10
    )
    ax.legend(fontsize=8, ncol=n_bars, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")

def plot_subgroup(subgroup_df, save_path):
    if subgroup_df is None or subgroup_df.empty:
        print("  [Fig 5] No subgroup data, skipping")
        return

    labels = subgroup_df["subgroup"].values
    x      = np.arange(len(labels))
    width  = 0.3

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width / 2, subgroup_df["rho_W10_fixed"].values,
           width=width, color=COLOURS["fixed_other"], alpha=0.8, label="W=10 fixed")
    ax.bar(x + width / 2, subgroup_df["rho_adaptive"].values,
           width=width, color=COLOURS["adaptive"],    alpha=0.9, label="Adaptive")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(r"Spearman $\rho$", fontsize=10)
    ax.set_title(
        "Adaptive Advantage by Regime Duration Deviation\n"
        "Mechanistic claim: adaptive wins most for SHORT and LONG instances",
        fontsize=10
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")

def plot_covariate_heatmap(params_df, save_path):
    if params_df is None or params_df.empty:
        print("  [Fig 6] No params data, skipping")
        return

    pivot = params_df.pivot_table(
        index="covariate", columns="ticker", values="coef", aggfunc="first"
    )
    if pivot.empty:
        return

    vmax = pivot.abs().max().max()
    fig, ax = plt.subplots(figsize=(max(7, len(pivot.columns) * 1.2), 4))
    cmap = cm.RdYlGn
    norm = Normalize(vmin=-vmax, vmax=vmax)
    im   = ax.imshow(pivot.values.astype(float), cmap=cmap, norm=norm,
                     aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_yticks(range(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, fontsize=9)
    ax.set_yticklabels(pivot.index,   fontsize=9)
    ax.set_title(
        "Weibull AFT Covariate Coefficients\n"
        "Positive (green) = covariate associated with longer bearish regime",
        fontsize=10
    )
    plt.colorbar(im, ax=ax, label="Coefficient (log-time scale)")

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=7.5,
                        color="black" if abs(val) < 0.5 * vmax else "white")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_all(exec_results, models, instances_df, comp_df,
             subgroup_df=None, params_df=None):
    print("\n  Generating figures...")

    plot_duration_distributions(
        instances_df, FIGURES_DIR + "fig1_duration_distributions.png"
    )
    plot_survival_curves(
        models, instances_df, FIGURES_DIR + "fig2_survival_curves.png"
    )
    plot_adaptive_window_dist(
        exec_results, FIGURES_DIR + "fig3_adaptive_window_dist.png"
    )
    plot_window_comparison(
        comp_df, FIGURES_DIR + "fig4_window_comparison.png"
    )
    if subgroup_df is not None and not subgroup_df.empty:
        plot_subgroup(
            subgroup_df, FIGURES_DIR + "fig5_subgroup_analysis.png"
        )
    if params_df is not None and not params_df.empty:
        plot_covariate_heatmap(
            params_df, FIGURES_DIR + "fig6_covariate_heatmap.png"
        )