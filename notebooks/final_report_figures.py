"""Figures for the final report, from report/tables and the backtest.

Run from the repo root after the other notebooks:  python -m notebooks.final_report_figures

Writes to report/final/:
- fig_stability.pdf: (a) monthly turnover of Markowitz on raw elastic-net forecasts (S5) and of
  Black–Litterman on the same forecasts (S6), γ = 5; (b) share of the portfolio that changes when
  every forecast is shifted by N(0, 0.25%²) noise, Markowitz vs Black–Litterman (pres_sensitivity).
- fig_risk.pdf: (a) mean squared error of next-month log volatility, trailing 63-day, HAR and the
  ML model, by sub-period; (b) average overstatement of next-month portfolio volatility for the
  final design, sample Σ vs ML Σ.
- fig_growth.pdf: $10,000 from 31 Dec 2015, the tool at three risk levels (whole shares),
  Markowitz (γ = 5), 1/N and SPY.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import black_litterman_strategy, forecast_strategy, rebalance_dates, run_backtest
from src.data import load_config, load_processed

T, OUT = Path("report/tables"), Path("report/final")
INK, MUTED = "#1a1a1a", "#8a8a85"
RED, BLUE, GREEN, GOLD, GREY, PURPLE = "#c4452c", "#2a5fa8", "#2e7d5b", "#b8862b", "#6b6b6b", "#7b4f9d"


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=7.5)


def main() -> None:
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    data = load_processed(cfg)
    stocks = list(cfg["universe"])
    dates = rebalance_dates(data["returns_monthly"].index, cfg["backtest"]["oos_start"])
    fc = pd.read_parquet(Path(cfg["phase3"]["forecast_dir"]) / "forecasts_elastic_net.parquet")
    g, tau, wt = cfg["risk_tolerance"]["medium"], cfg["black_litterman"]["tau"], cfg["optimization"]["weight_tol"]

    # ---------------------------------------------------------------- figure 1: stability
    s5 = run_backtest("S5", forecast_strategy(fc, stocks, cfg, g), data, dates, wt).turnover.iloc[1:]
    s6 = run_backtest("S6", black_litterman_strategy(fc, None, stocks, cfg, g, "A", tau), data, dates, wt).turnover.iloc[1:]
    sens = pd.read_csv(T / "pres_sensitivity.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 1.38), gridspec_kw={"width_ratios": [2.2, 1]})
    for s, c, lab in ((s5, RED, "S5: Markowitz, raw ML forecasts"), (s6, BLUE, "S6: Black–Litterman, same forecasts")):
        a.plot(s.index, 100 * s.values, color=c, lw=0.9, label=lab)
        a.hlines(100 * s.mean(), s.index[0], s.index[-1], color=c, lw=0.8, ls="--")
        a.text(s.index[-1] + pd.Timedelta(days=45), 100 * s.mean(), f"{100 * s.mean():.0f}%", color=c, va="center", fontsize=7.5)
    a.set_ylabel("Monthly turnover (%)")
    a.set_xlim(s5.index[0], s5.index[-1] + pd.Timedelta(days=420))
    a.set_ylim(0, None)
    a.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=7, loc="upper left", ncol=1)
    a.set_title("(a) Turnover, elastic-net views, $\\gamma=5$", fontsize=8, loc="left")
    style(a)
    bp = b.boxplot([100 * sens.markowitz, 100 * sens.black_litterman], widths=0.55, patch_artist=True,
                   medianprops={"color": INK, "lw": 1.0}, flierprops={"markersize": 2, "markeredgecolor": MUTED})
    for patch, c in zip(bp["boxes"], (RED, BLUE)):
        patch.set(facecolor=c, alpha=0.35, edgecolor=c)
    b.set_xticks([1, 2], ["Markowitz", "Black–\nLitterman"])
    b.set_ylabel("Portfolio changed (%)")
    b.set_title("(b) Forecasts shifted by 0.25%", fontsize=8, loc="left")
    style(b)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(OUT / "fig_stability.pdf")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 2: risk model
    acc = pd.read_csv(T / "final_risk_accuracy.csv")
    lvl = pd.read_csv(T / "final_risk_level.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 1.32), gridspec_kw={"width_ratios": [1.6, 1]})
    models = [("Trailing 63-day volatility", "Trailing 63-day", GREY), ("HAR", "HAR", GOLD), ("Elastic net (ML)", "ML model", GREEN)]
    periods = ["2016–2021", "2022–2026"]
    x = np.arange(len(periods))
    for k, (mdl, lab, c) in enumerate(models):
        v = [acc[(acc.model == mdl) & (acc.period == p)].mse_log_vol.iloc[0] for p in periods]
        bars = a.bar(x + (k - 1) * 0.26, v, 0.24, color=c, label=lab)
        for rect, val in zip(bars, v):
            a.text(rect.get_x() + rect.get_width() / 2, val + 0.003, f"{val:.3f}", ha="center", fontsize=6.5)
    a.set_xticks(x, periods)
    a.set_ylabel("MSE of log volatility")
    a.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    a.set_ylim(0, 0.29)
    a.set_title("(a) Next-month volatility forecasts (51 stocks)", fontsize=8, loc="left")
    style(a)
    f = lvl[lvl.portfolio.str.startswith("Final")]
    over = [100 * (np.exp(f[f.risk_matrix == k].bias.iloc[0]) - 1) for k in ("sample Σ", "ML Σ = D·R·D")]
    bars = b.bar([0, 1], over, 0.55, color=[GREY, GREEN])
    for rect, val in zip(bars, over):
        b.text(rect.get_x() + rect.get_width() / 2, val + 0.6, f"{val:.0f}%", ha="center", fontsize=7.5)
    b.set_xticks([0, 1], ["Sample $\\Sigma$", "ML $\\Sigma=DRD$"])
    b.set_ylabel("Avg. overstatement (%)")
    b.set_ylim(0, 32)
    b.set_title("(b) Portfolio risk, final design", fontsize=8, loc="left")
    style(b)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(OUT / "fig_risk.pdf")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 3: growth of $10,000
    sim = pd.read_csv(T / "phase5_simulation.csv", index_col=0, parse_dates=True)
    ref = pd.read_csv(T / "pres_reference_series.csv", index_col=0, parse_dates=True)
    assert list(sim.index) == list(ref.index)
    lines = [(sim["Bot, low risk"], "Tool, low risk", "#7fb2d9", "-"), (sim["Bot, medium risk"], "Tool, medium risk", BLUE, "-"),
             (sim["Bot, high risk"], "Tool, high risk", "#0d2f5e", "-"), (ref["Markowitz, medium risk"], "Markowitz (γ = 5)", PURPLE, "--"),
             (ref["Equal weight (1/N)"], "Equal weight", GOLD, "--"), (sim["Market (SPY, buy once)"], "SPY", RED, "-.")]
    fig, ax = plt.subplots(figsize=(6.3, 1.32))
    for s, lab, c, ls in lines:
        ax.plot(s.index, s.values / 1000, color=c, lw=1.0, ls=ls, label=f"{lab}: \\${s.iloc[-1] / 1000:.1f}k")
    ax.set_ylabel("Value (\\$ thousand)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_growth.pdf")
    plt.close(fig)
    print("figures written to", OUT, "| mean turnover S5 %.3f S6 %.3f" % (s5.mean(), s6.mean()))


if __name__ == "__main__":
    main()
