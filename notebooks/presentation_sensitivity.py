"""Why Black–Litterman steadies the portfolio: the same small nudge to the forecasts,
fed to Markowitz directly (S5) and through Black–Litterman (S6). Used in the final
presentation; illustrates T5 (weights move with μ) and T6 (μ_BL moves only part way).

Run from the repo root after Phase 3:  python -m notebooks.presentation_sensitivity

At every 6th rebalance date (22 dates), the Phase 4 headline inputs (elastic-net views Q,
sample Σ, Ω-A, τ = 0.05, γ = 5, 10% stock cap, 25% sector rule) are solved once as given
and N_DRAWS times with Q + ε, ε ~ N(0, s² I), s = NUDGE a month. The change in weights is
measured as one-way turnover ½‖Δw‖₁ (the share of the portfolio that would be traded).
Writes ``report/tables/pres_sensitivity.csv`` (one row per date and draw).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import history_at, rebalance_dates, strategy_constraints
from src.black_litterman import bl_inputs, posterior_mean
from src.data import load_config, load_processed
from src.optimization import mean_variance

NUDGE = 0.0025          # 0.25% a month, about a quarter of the typical forecast error
N_DRAWS = 20
EVERY = 6


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    stocks = list(cfg["universe"])
    tau, gamma = cfg["black_litterman"]["tau"], cfg["risk_tolerance"]["medium"]
    solver = cfg["optimization"]["solver"]
    fc = pd.read_parquet(Path(cfg["phase3"]["forecast_dir"]) / "forecasts_elastic_net.parquet")
    dates = rebalance_dates(data["returns_monthly"].index, cfg["backtest"]["oos_start"])[::EVERY]
    rng = np.random.default_rng(cfg["seed"])

    rows = []
    for t in dates:
        hist = history_at(data, t)
        inp = bl_inputs(hist, fc, None, stocks, cfg, "A", tau)
        S, Pi, Q, Om = inp["Sigma"], inp["Pi"], inp["Q"], inp["Omega"]
        cons = strategy_constraints(hist, cfg)

        def solve_markowitz(q):
            return mean_variance(q, S, gamma, cons, solver).weights

        def solve_bl(q):
            mu = pd.Series(posterior_mean(Pi, S, tau, q, np.diag(Om.values)), index=stocks)
            return mean_variance(mu, S, gamma, cons, solver).weights

        base_m, base_b = solve_markowitz(Q), solve_bl(Q)
        for k in range(N_DRAWS):
            q = Q + rng.normal(0.0, NUDGE, len(Q))
            rows.append({"date": t, "draw": k,
                         "markowitz": 0.5 * float((solve_markowitz(q) - base_m).abs().sum()),
                         "black_litterman": 0.5 * float((solve_bl(q) - base_b).abs().sum()),
                         "forecast_error_sd": float(np.sqrt(Om.median()))})
    out = pd.DataFrame(rows)
    out.to_csv(Path(cfg["final_design"]["table_dir"]) / "pres_sensitivity.csv", index=False)
    print(f"Nudge {NUDGE:.2%} a month, {len(dates)} dates x {N_DRAWS} draws; share of the "
          "portfolio that changes (median, mean):")
    print(out[["markowitz", "black_litterman"]].agg(["median", "mean"]).round(3).to_string())
    print(f"typical forecast error (median √Ω): {out['forecast_error_sd'].median():.2%} a month")


if __name__ == "__main__":
    main()
