"""Figure for the mid-term report: monthly turnover of S5 (raw elastic-net forecasts) and
S6 (Black–Litterman with elastic-net views, Ω-A), γ = 5, Jan 2016 – Aug 2026.

Run from the repo root after Phase 3:  python -m notebooks.midterm_figure

Writes report/midterm/fig_turnover.pdf. The first month (bought from cash, turnover
100%) is left out, as in the turnover averages of Table 1.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.backtest import (black_litterman_strategy, forecast_strategy, rebalance_dates,
                          run_backtest)
from src.data import load_config, load_processed

OUT = Path("report/midterm/fig_turnover.pdf")
S5_COLOR, S6_COLOR, INK, MUTED = "#c4452c", "#2a5fa8", "#1a1a1a", "#8a8a85"


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    stocks = list(cfg["universe"])
    dates = rebalance_dates(data["returns_monthly"].index, cfg["backtest"]["oos_start"])
    fc = pd.read_parquet(Path(cfg["phase3"]["forecast_dir"]) / "forecasts_elastic_net.parquet")
    g, tau, wt = cfg["risk_tolerance"]["medium"], cfg["black_litterman"]["tau"], \
        cfg["optimization"]["weight_tol"]
    s5 = run_backtest("S5", forecast_strategy(fc, stocks, cfg, g), data, dates, wt).turnover.iloc[1:]
    s6 = run_backtest("S6", black_litterman_strategy(fc, None, stocks, cfg, g, "A", tau), data,
                      dates, wt).turnover.iloc[1:]
    print(f"mean turnover S5 {s5.mean():.3f}, S6 {s6.mean():.3f}")

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5})
    fig, ax = plt.subplots(figsize=(6.3, 1.45))
    for s, color, name in ((s5, S5_COLOR, "S5: Markowitz with raw ML forecasts"),
                           (s6, S6_COLOR, "S6: Black–Litterman with the same forecasts")):
        ax.plot(s.index, 100 * s.values, color=color, lw=1.0, label=name)
        ax.hlines(100 * s.mean(), s.index[0], s.index[-1], color=color, lw=0.9, ls="--")
        ax.text(s.index[-1] + pd.Timedelta(days=40), 100 * s.mean(), f"mean {100 * s.mean():.0f}%",
                color=color, va="center", fontsize=8)
    ax.set_ylabel("Monthly turnover (%)", color=INK)
    ax.set_xlim(s5.index[0], s5.index[-1] + pd.Timedelta(days=400))
    ax.set_ylim(0, None)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 0.98), ncol=2,
              borderaxespad=0, handlelength=1.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
