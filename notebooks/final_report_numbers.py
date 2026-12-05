"""Every number quoted in the final report, as LaTeX macros (no number is typed by hand).

Run from the repo root after the other notebooks:  python -m notebooks.final_report_numbers

Reads ``report/tables`` (and ``report/presentation/deck_data.json`` for the Apple example) and
writes ``report/final/numbers.tex``: one ``\\newcommand`` per number, plus the rows of the
report's two tables (``\\RowXxx``). The report ``\\input``s this file.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import (black_litterman_strategy, history_at, rebalance_dates, run_backtest,
                          strategy_constraints)
from src.black_litterman import bl_inputs
from src.optimization import mean_variance
from src.data import load_config, load_processed

T = Path("report/tables")
OUT = Path("report/final/numbers.tex")


def pc(x: float, d: int = 1) -> str:
    """Percentage with d decimals, LaTeX-safe, true minus sign."""
    s = f"{100 * x:.{d}f}"
    return (s.replace("-", "$-$") if s.startswith("-") else s) + r"\%"


def num(x: float, d: int = 2) -> str:
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def usd(x: float) -> str:
    return r"\$" + f"{x:,.0f}".replace(",", "{,}")


def main() -> None:
    m = {}
    p4 = pd.read_csv(T / "phase4_metrics.csv", index_col=0)
    p2 = pd.read_csv(T / "phase2_metrics.csv", index_col=0)
    p2 = p2.iloc[len(p2) // 3: 2 * len(p2) // 3]                    # the 10 bps block
    fd = pd.read_csv(T / "final_design_metrics.csv", index_col=0)
    head, final, prior = "S6 Elastic net Ω-A γ=5 τ=0.05", "Final: EN + LightGBM averaged, ML Σ", "BL prior only γ=5"

    # ---------------------------------------------------------------- Table 1 rows
    rows = [("RowEW", "S1 Equal weight (1/N)", p4.loc["S1 Equal weight"]),
            ("RowSPY", "S2 SPY, buy and hold", p4.loc["S2 SPY buy-and-hold"]),
            ("RowMinVar", "S3 Minimum variance", p2.loc["S3 Minimum variance"]),
            ("RowMarkHist", r"S4 Markowitz, historical $\mu$", p4.loc["S4 Markowitz γ=5"]),
            ("RowMarkML", r"S5 Markowitz, ML $\mu$", p4.loc["S5 Elastic net γ=5"]),
            ("RowHead", "S6 BL, elastic net (pre-registered)", p4.loc[head]),
            ("RowPrior", "BL prior only (no views)", p4.loc[prior]),
            ("RowFinal", r"Final design: EN+LightGBM, ML $\Sigma$", fd.loc[final])]
    for key, label, r in rows:
        m[key] = (f"{label} & {pc(r.ann_return)} & {pc(r.ann_vol)} & {num(r.sharpe)} "
                  f"[{num(r.sharpe_lo)}, {num(r.sharpe_hi)}] & {pc(r.max_drawdown_d)} & "
                  f"{pc(r.cvar_m)} & {pc(r.avg_turnover, 0)} \\\\")
    m["FinalRet"], m["FinalSharpe"] = pc(fd.loc[final, "ann_return"]), num(fd.loc[final, "sharpe"])
    m["FinalTurn"] = pc(fd.loc[final, "avg_turnover"], 0)
    m["PriorSharpe"], m["HeadSharpe"] = num(p4.loc[prior, "sharpe"]), num(p4.loc[head, "sharpe"])
    m["EWSharpe"], m["SPYSharpe"] = num(p4.loc["S1 Equal weight", "sharpe"]), num(p4.loc["S2 SPY buy-and-hold", "sharpe"])
    m["PriorMLSharpe"] = num(fd.loc["BL prior only, ML Σ", "sharpe"])
    m["MarkMLSharpe"], m["MarkHistSharpe"] = num(p4.loc["S5 Elastic net γ=5", "sharpe"]), num(p4.loc["S4 Markowitz γ=5", "sharpe"])
    m["FinalVol"], m["SPYVol"] = pc(fd.loc[final, "ann_vol"]), pc(p4.loc["S2 SPY buy-and-hold", "ann_vol"])
    m["PriorMLTurn"] = pc(fd.loc["BL prior only, ML Σ", "avg_turnover"], 0)
    m["PriorTurn"] = pc(p4.loc[prior, "avg_turnover"], 0)
    # Ω and τ ablations
    for key, row in (("OmB", "S6 Elastic net Ω-B γ=5 τ=0.05"), ("OmBcal", "S6 Elastic net Ω-B-cal γ=5 τ=0.05"),
                     ("TauLo", "S6 Elastic net Ω-A γ=5 τ=0.01"), ("TauHi", "S6 Elastic net Ω-A γ=5 τ=0.25")):
        m[key + "Turn"], m[key + "Sharpe"] = pc(p4.loc[row, "avg_turnover"], 0), num(p4.loc[row, "sharpe"])

    # ---------------------------------------------------------------- tests
    t4 = pd.read_csv(T / "phase4_sharpe_tests.csv")
    m["NTests"], m["MinHolm"] = str(len(t4)), num(t4.boot_p_holm.min())
    m["HeadVsPrior"], m["HeadVsPriorP"] = num(t4.iloc[-1].sharpe_diff), num(t4.iloc[-1].boot_p)
    ft = pd.read_csv(T / "final_design_tests.csv").set_index(["a", "b"])
    r = ft.loc[(final, "BL prior only, sample Σ")]
    m["FinalVsPrior"], m["FinalVsPriorP"] = num(r.sharpe_diff), num(r.boot_p_holm)
    r = ft.loc[("BL prior only, ML Σ", "BL prior only, sample Σ")]
    m["MLSigVsPrior"], m["MLSigVsPriorP"] = num(r.sharpe_diff), num(r.boot_p)
    tu = pd.read_csv(T / "phase4_turnover_tests.csv")
    for key, mdl in (("EN", "Elastic net"), ("LG", "LightGBM"), ("MLP", "MLP")):
        r = tu[tu.a == f"S6 {mdl} Ω-A γ=5 τ=0.05"].iloc[0]
        m[f"Turn{key}Raw"], m[f"Turn{key}BL"], m[f"Turn{key}T"] = pc(r.turnover_b, 0), pc(r.turnover_a, 0), num(r.t_nw, 1)
    r = tu[tu.a == head].iloc[0]
    m["TurnCut"] = pc(1 - r.turnover_a / r.turnover_b, 0)

    # ---------------------------------------------------------------- forecasts
    ev = pd.read_csv(T / "phase3_forecast_eval.csv", index_col="model")
    for key, mdl in (("EN", "Elastic net"), ("LG", "LightGBM"), ("MLP", "MLP")):
        m[f"IC{key}"], m[f"IC{key}T"] = num(ev.loc[mdl, "ic_mean"], 3), num(ev.loc[mdl, "ic_t_nw"], 2)
    m["HitEN"], m["BaseUp"] = pc(ev.loc["Elastic net", "hit_rate"]), pc(ev.loc["Elastic net", "base_rate_up"])

    # ---------------------------------------------------------------- risk model
    acc = pd.read_csv(T / "final_risk_accuracy.csv").set_index(["model", "period"]).mse_log_vol
    for key, mdl in (("Trail", "Trailing 63-day volatility"), ("HAR", "HAR"), ("ML", "Elastic net (ML)")):
        for pk, per in (("All", "2016–2026"), ("A", "2016–2021"), ("B", "2022–2026")):
            m[f"MSE{key}{pk}"] = num(acc[(mdl, per)], 3)
    m["VolCutTrail"] = pc(1 - acc[("Elastic net (ML)", "2016–2026")] / acc[("Trailing 63-day volatility", "2016–2026")], 0)
    m["VolCutHAR"] = pc(1 - acc[("Elastic net (ML)", "2016–2026")] / acc[("HAR", "2016–2026")], 0)
    dm = pd.read_csv(T / "final_risk_dm.csv").set_index(["vs", "period"])
    for key, base in (("Trail", "Trailing 63-day volatility"), ("HAR", "HAR")):
        m[f"DM{key}A"], m[f"DM{key}B"] = num(dm.loc[(base, "2016–2021"), "dm"]), num(dm.loc[(base, "2022–2026"), "dm"])
    m["DMpMax"] = num(dm.p_value.max(), 2)
    lvl = pd.read_csv(T / "final_risk_level.csv")
    fsel = lvl.portfolio.str.startswith("Final")
    m["OverSample"] = pc(np.exp(lvl[fsel & (lvl.risk_matrix == "sample Σ")].bias.iloc[0]) - 1, 0)
    m["OverML"] = pc(np.exp(lvl[fsel & (lvl.risk_matrix != "sample Σ")].bias.iloc[0]) - 1, 0)
    m["RMSESample"] = num(lvl[fsel & (lvl.risk_matrix == "sample Σ")].rmse.iloc[0])
    m["RMSEML"] = num(lvl[fsel & (lvl.risk_matrix != "sample Σ")].rmse.iloc[0])

    # ---------------------------------------------------------------- pull decomposition
    pull = pd.read_csv(T / "bl_pull.csv", index_col="design")
    for key, d in (("H", "Headline S6 (elastic net, sample Σ)"), ("F", "Final design (EN + LightGBM, ML Σ)")):
        q = pull.loc[d]
        m[f"Pull{key}"], m[f"Ratio{key}"], m[f"Diag{key}"] = pc(q.pull, 0), num(q.ratio, 0), pc(q.diagonal_pull, 0)
        m[f"Top{key}"], m[f"Share{key}"] = num(q.top_over_avg, 0), pc(q.share_top, 0)
        m[f"MoveTop{key}"], m[f"MoveRest{key}"] = pc(q.move_top, 0), pc(q.move_rest, 0)

    # ---------------------------------------------------------------- sensitivity, conditioning
    sens = pd.read_csv(T / "pres_sensitivity.csv")
    m["NudgeMk"], m["NudgeBL"] = pc(sens.markowitz.median(), 0), pc(sens.black_litterman.median(), 0)
    m["NudgeErr"] = pc(sens.forecast_error_sd.median())
    m["NudgeRatio"] = f"{sens.forecast_error_sd.median() / 0.0025:.0f}"
    m["NudgeDates"], m["NudgeDraws"] = str(sens.date.nunique()), str(sens.draw.nunique())
    cond = pd.read_csv(T / "phase2_condition.csv")
    m["KappaMed"], m["KappaMax"] = f"{cond.kappa.median():.0f}", f"{cond.kappa.max():,.0f}".replace(",", "{,}")

    # ---------------------------------------------------------------- robustness (R2)
    r2 = pd.read_csv(T / "r2_summary.csv", index_col=0)
    m["RTwentyLess"] = str(int(round(20 * r2.loc["share_S6_trades_less_than_S5", "median"])))
    m["RSFiveTurn"], m["RSSixTurn"] = pc(r2.loc["S5_turnover", "median"], 0), pc(r2.loc["S6_turnover", "median"], 0)
    m["RDiffMed"] = num(r2.loc["S6_minus_prior_sharpe", "median"])
    m["RDiffMin"], m["RDiffMax"] = num(r2.loc["S6_minus_prior_sharpe", "min"]), num(r2.loc["S6_minus_prior_sharpe", "max"])
    m["RBeatsPrior"] = str(int(round(20 * r2.loc["share_S6_beats_prior", "median"])))
    rank = pd.read_csv(T / "r2_rank.csv")
    g = lambda u, s, k: rank.query("universe==@u and strategy==@s and metric==@k").iloc[0]
    o = g("Original 51", "S6", "sharpe")
    m["ROrigSix"], m["RRandSix"], m["ROrigSixAbove"] = num(o.value), num(o.random_median), str(int(o.random_above))
    m["RLiqSix"] = num(g("2015 liquidity", "S6", "sharpe").value)
    o = g("Original 51", "S1", "return")
    m["ROrigEW"], m["RRandEW"] = pc(o.value), pc(o.random_median)

    # ---------------------------------------------------------------- tool and simulation
    ex = pd.read_csv(T / "pres_tool_examples.csv").set_index("risk")
    for key, risk in (("Lo", "low"), ("Me", "medium"), ("Hi", "high")):
        e = ex.loc[risk]
        m[f"Tool{key}Target"], m[f"Tool{key}Hold"] = str(int(e.n_target)), str(int(e.n_holdings))
        m[f"Tool{key}Cash"] = r"\$" + f"{e.cash:,.2f}".replace(",", "{,}")
        m[f"Tool{key}Vol"], m[f"Tool{key}Gap"] = pc(e.held_vol), num(100 * e.max_gap, 2)
    comp = pd.read_csv(T / "pres_comparison.csv")
    labels = {"Tool, low risk": r"Tool, low risk ($\gamma=10$)", "Tool, medium risk": r"Tool, medium risk ($\gamma=5$)",
              "Tool, high risk": r"Tool, high risk ($\gamma=2$)", "Markowitz, γ = 10": r"Markowitz, $\gamma=10$",
              "Markowitz, γ = 5": r"Markowitz, $\gamma=5$", "Markowitz, γ = 2": r"Markowitz, $\gamma=2$",
              "Equal weight (1/N)": "Equal weight (1/N)", "SPY index fund": "SPY (buy once)"}
    keys = {"Tool, low risk": "SimToolLo", "Tool, medium risk": "SimToolMe", "Tool, high risk": "SimToolHi",
            "Markowitz, γ = 10": "SimMkLo", "Markowitz, γ = 5": "SimMkMe", "Markowitz, γ = 2": "SimMkHi",
            "Equal weight (1/N)": "SimEW", "SPY index fund": "SimSPY"}
    for _, r in comp.drop_duplicates("portfolio").iterrows():
        k = keys[r.portfolio]
        m["Row" + k] = f"{labels[r.portfolio]} & {usd(r.end)} & {pc(r.cagr)} & {pc(r.vol)} & {pc(-r.max_drawdown)} \\\\"
        m[k + "End"], m[k + "CAGR"], m[k + "Vol"], m[k + "DD"] = usd(r.end), pc(r.cagr), pc(r.vol), pc(-r.max_drawdown, 0)

    # ---------------------------------------------------------------- Apple example (deck data)
    exa = json.loads(Path("report/presentation/deck_data.json").read_text())["example"]
    m["ApplePi"], m["AppleQ"], m["AppleBL"] = pc(exa["pi"], 2), pc(exa["q"], 2), pc(exa["mu_bl"], 2)
    m["AppleTrust"] = pc((exa["mu_bl"] - exa["pi"]) / (exa["q"] - exa["pi"]), 0)

    # ---------------------------------------------------------------- KKT check of the worked example
    wk = Path("report/phase5_walkthrough.md").read_text()
    vals = [float(v) for v in re.findall(r"(?:stationarity|primal|dual|complementarity) ([0-9.]+e[-+][0-9]+)", wk)]
    e = f"{max(vals):.1e}"
    m["KKTMax"] = f"${e.split('e')[0]}\\times 10^{{{int(e.split('e')[1])}}}$"

    # ---------------------------------------------------------------- sector cap binding (S6 headline)
    cfg = load_config()
    data = load_processed(cfg)
    stocks = list(cfg["universe"])
    dates = rebalance_dates(data["returns_monthly"].index, cfg["backtest"]["oos_start"])
    fc = pd.read_parquet(Path(cfg["phase3"]["forecast_dir"]) / "forecasts_elastic_net.parquet")
    w = run_backtest("S6", black_litterman_strategy(fc, None, stocks, cfg, cfg["risk_tolerance"]["medium"], "A",
                                                    cfg["black_litterman"]["tau"]), data, dates,
                     cfg["optimization"]["weight_tol"]).weights
    # without the rule: months in which the S6 portfolio would exceed the sector cap
    free = copy.deepcopy(cfg)
    free["optimization"]["sector_max"] = None
    wf = run_backtest("S6 free", black_litterman_strategy(fc, None, stocks, free, free["risk_tolerance"]["medium"], "A",
                                                          free["black_litterman"]["tau"]), data, dates,
                      free["optimization"]["weight_tol"]).weights
    secf = wf.T.groupby(data["sectors"]["sector"].reindex(wf.columns)).sum().T.max(axis=1)
    m["SectorWouldExceed"] = str(int((secf > cfg["optimization"]["sector_max"] + 1e-6).sum()))
    m["SectorMaxFree"] = pc(secf.max())
    # with the rule: months in which a sector multiplier is positive (the cap binds)
    binds = 0
    for t in dates:
        h = history_at(data, t)
        inp = bl_inputs(h, fc, None, stocks, cfg, "A", cfg["black_litterman"]["tau"])
        res = mean_variance(inp["mu_bl"], inp["Sigma"], cfg["risk_tolerance"]["medium"],
                            strategy_constraints(h, cfg), cfg["optimization"]["solver"])
        binds += int((np.asarray(res.rho_up) > 1e-8).any())
    m["SectorBinds"] = str(binds)
    m["NDates"] = str(len(dates))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by notebooks/final_report_numbers.py from report/tables. Do not edit by hand."]
    for k, v in m.items():
        assert re.fullmatch(r"[A-Za-z]+", k), k
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(m)} macros written to {OUT}")
    for k in ("FinalSharpe", "TurnCut", "VolCutTrail", "OverSample", "OverML", "PullF", "SectorBinds", "SectorWouldExceed", "SectorMaxFree", "KKTMax", "ToolMeGap"):
        print(k, "=", m[k])


if __name__ == "__main__":
    main()
