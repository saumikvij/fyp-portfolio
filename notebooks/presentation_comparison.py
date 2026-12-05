"""Tool vs reference portfolios at each risk level, for the final presentation.

Run from the repo root after notebooks.phase5_simulation:
    python -m notebooks.presentation_comparison

For low / medium / high risk (γ = 10 / 5 / 2), compares $10,000 invested on the first decision
date (31 Dec 2015) and held to the last month-end (31 Aug 2026):
- the tool, followed every month with whole shares (``report/tables/phase5_simulation.csv``);
- Markowitz with historical-mean returns at the same γ, with the same 10% stock and 25% sector caps;
- equal weight (1/N), rebalanced monthly;
- SPY, bought once.
Markowitz and 1/N are backtested with fractional weights; every strategy pays 0.10% on trades
(SPY trades once). All rows use the same formulas on month-end account values: CAGR over the
calendar time between the first and last date, volatility = s.d. of monthly returns × √12, and
max drawdown = largest fall from a previous month-end peak.

Also records the tool's recommendation for $10,000 at each risk level as of the last month-end
(target size, whole-share holdings, cash, expected volatility, largest weight gap).

Writes ``report/tables/pres_comparison.csv``, ``pres_reference_series.csv`` (month-end values of
1/N and Markowitz) and ``pres_tool_examples.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import equal_weight, markowitz_strategy, rebalance_dates, run_backtest
from src.data import load_config, load_processed
from src.recommend import UserRequest, forecasts_up_to, recommend, resolve_as_of

AMOUNT = 10_000.0


def stats(values: pd.Series) -> dict:
    """CAGR, annualized volatility and max drawdown of month-end account values."""
    years = (values.index[-1] - values.index[0]).days / 365.25
    monthly = values.pct_change().dropna()
    return {"start": float(values.iloc[0]), "end": float(values.iloc[-1]),
            "cagr": float((values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1),
            "vol": float(monthly.std() * np.sqrt(12)),
            "max_drawdown": float((values / values.cummax() - 1).min())}


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    stocks = list(cfg["universe"])
    tab = Path(cfg["phase5"]["table_dir"])
    cost, tol = cfg["backtest"]["cost_bps"], cfg["optimization"]["weight_tol"]
    dates = rebalance_dates(data["returns_monthly"].index, cfg["backtest"]["oos_start"])
    sim = pd.read_csv(tab / "phase5_simulation.csv", index_col=0, parse_dates=True)

    def account(net: pd.Series) -> pd.Series:
        values = AMOUNT * (1 + net).cumprod()
        return pd.concat([pd.Series({dates[0]: AMOUNT}), values])

    ew = account(run_backtest("1/N", equal_weight(stocks), data, dates, tol).net(cost))
    rows, series = [], {"Equal weight (1/N)": ew}
    for risk, gamma in cfg["risk_tolerance"].items():
        mk = account(run_backtest("Markowitz", markowitz_strategy(stocks, cfg, gamma), data, dates, tol).net(cost))
        series[f"Markowitz, {risk} risk"] = mk
        for name, values in ((f"Tool, {risk} risk", sim[f"Bot, {risk} risk"]),
                             (f"Markowitz, γ = {gamma}", mk),
                             ("Equal weight (1/N)", ew),
                             ("SPY index fund", sim["Market (SPY, buy once)"])):
            rows.append({"risk": risk, "gamma": gamma, "portfolio": name, **stats(values),
                         "first": str(values.index[0].date()), "last": str(values.index[-1].date())})
    comp = pd.DataFrame(rows)
    comp.to_csv(tab / "pres_comparison.csv", index=False)
    pd.DataFrame(series).to_csv(tab / "pres_reference_series.csv")

    t = resolve_as_of(data, None)
    fc = forecasts_up_to(data, cfg, t)
    ex = []
    for risk, gamma in cfg["risk_tolerance"].items():
        rec = recommend(UserRequest(AMOUNT, risk), cfg, data, as_of=t, forecasts=fc)
        s = rec.summary
        ex.append({"risk": risk, "gamma": gamma, "as_of": s["as_of"],
                   "n_target": int((rec.target > 0).sum()), "n_holdings": s["n_holdings"],
                   "cash": s["cash"], "held_vol": s["held_vol_pa"], "target_vol": s["target_vol_pa"],
                   "max_gap": s["max_abs_weight_gap"],
                   "all_checks": bool(all(rec.checks_target.values()) and all(rec.checks_holdings.values()))})
    ex = pd.DataFrame(ex)
    ex.to_csv(tab / "pres_tool_examples.csv", index=False)

    pd.set_option("display.width", 200)
    show = comp.assign(cagr=comp.cagr * 100, vol=comp.vol * 100, max_drawdown=comp.max_drawdown * 100)
    print(show[["risk", "portfolio", "end", "cagr", "vol", "max_drawdown", "first", "last"]].round(2).to_string(index=False))
    print(ex.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
