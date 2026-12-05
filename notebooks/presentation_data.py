"""Every number shown in the final presentation, read from ``report/tables``.

Run from the repo root after the other notebooks:  python -m notebooks.presentation_data

Writes ``report/presentation/deck_data.json``, which ``report/presentation/build_deck.js``
reads, so no figure on a slide is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_config, load_processed
from src.recommend import UserRequest, recommend

T = Path("report/tables")
OUT = Path("report/presentation/deck_data.json")


def r(x: float, k: int = 6) -> float:
    """Full precision for the deck, which does its own display rounding (k is ignored)."""
    return round(float(x), 6)


EXAMPLE_TICKER = "AAPL"
EXAMPLE_MONTHS = 6          # the example date is this many months before the last month-end


def apple_example(cfg: dict) -> dict:
    """Apple at a past date t0 (EXAMPLE_MONTHS before the end of the data), under the final
    design: market prior, model view and blend at t0; then, for each of the next months, the
    blend's forecast made at the start of the month and Apple's actual excess return; and what
    $10,000 placed with the tool at t0 (medium risk) was worth at the end, against SPY."""
    from notebooks.phase5_simulation import simulate
    from src.backtest import history_at
    from src.black_litterman import bl_inputs
    from src.recommend import forecasts_up_to

    data = load_processed(cfg)
    stocks = list(cfg["universe"])
    me = data["returns_monthly"].index
    t0 = me[-1 - EXAMPLE_MONTHS]
    dates = me[(me >= t0) & (me < me[-1])]
    fc, ev, vol = forecasts_up_to(data, cfg, dates[-1])
    tau = cfg["black_litterman"]["tau"]
    excess = data["returns_monthly"][stocks].sub(data["rf_monthly"]["rf"], axis=0)
    months = []
    for t in dates:
        inp = bl_inputs(history_at(data, t), fc, ev, stocks, cfg, cfg["final_design"]["omega"], tau,
                        vol_forecasts=vol)
        nxt = me[me > t][0]
        months.append({"t": str(t.date()), "month": nxt.strftime("%b"), "pi": r(inp["Pi"][EXAMPLE_TICKER]),
                       "q": r(inp["Q"][EXAMPLE_TICKER]), "mu_bl": r(inp["mu_bl"][EXAMPLE_TICKER]),
                       "omega_sd": r(np.sqrt(inp["Omega"][EXAMPLE_TICKER])),
                       "actual": r(excess.loc[nxt, EXAMPLE_TICKER])})
    amount = 10_000.0
    tool = simulate("medium", amount, data, cfg, dates, (fc, ev, vol))
    spy = data["prices"][cfg["data"]["benchmark"]]
    return {"ticker": EXAMPLE_TICKER, "t0": str(t0.date()), "end": str(me[-1].date()), **months[0],
            "months": months, "tool_start": amount, "tool_end": r(tool.iloc[-1]),
            "spy_end": r(amount * spy.loc[me[-1]] / spy.loc[t0])}


def main() -> None:
    p4 = pd.read_csv(T / "phase4_metrics.csv", index_col=0)
    p2 = pd.read_csv(T / "phase2_metrics.csv", index_col=0)
    p2 = p2.iloc[len(p2) // 3: 2 * len(p2) // 3]            # the 10 bps block (0 / 10 / 25)
    fd = pd.read_csv(T / "final_design_metrics.csv", index_col=0)
    fdt = pd.read_csv(T / "final_design_tests.csv")
    p4t = pd.read_csv(T / "phase4_sharpe_tests.csv")
    turn = pd.read_csv(T / "phase4_turnover_tests.csv")
    ev = pd.read_csv(T / "phase3_forecast_eval.csv", index_col="model")
    acc = pd.read_csv(T / "final_risk_accuracy.csv")
    dm = pd.read_csv(T / "final_risk_dm.csv")
    lvl = pd.read_csv(T / "final_risk_level.csv")
    pull = pd.read_csv(T / "bl_pull.csv", index_col="design")
    sens = pd.read_csv(T / "pres_sensitivity.csv")
    cond = pd.read_csv(T / "phase2_condition.csv")
    r2 = pd.read_csv(T / "r2_summary.csv", index_col=0)
    rank = pd.read_csv(T / "r2_rank.csv")
    ex = pd.read_csv(T / "phase5_examples.csv").set_index("scenario")
    sec = pd.read_csv(T / "phase5_walkthrough_sectors.csv")
    sim = pd.read_csv(T / "phase5_simulation.csv", index_col=0)

    head = "S6 Elastic net Ω-A γ=5 τ=0.05"
    final = "Final: EN + LightGBM averaged, ML Σ"

    def row(df, name):
        m = df.loc[name]
        return {"ret": r(m["ann_return"]), "vol": r(m["ann_vol"]), "sharpe": r(m["sharpe"]),
                "lo": r(m["sharpe_lo"]), "hi": r(m["sharpe_hi"]), "mdd": r(m["max_drawdown_d"]),
                "cvar": r(m["cvar_m"]), "turnover": r(m["avg_turnover"])}

    table = {"Equal weight (1/N)": row(p4, "S1 Equal weight"),
             "SPY index fund": row(p4, "S2 SPY buy-and-hold"),
             "Minimum variance": row(p2, "S3 Minimum variance"),
             "Markowitz, historical μ": row(p4, "S4 Markowitz γ=5"),
             "Markowitz, ML μ": row(p4, "S5 Elastic net γ=5"),
             "BL + elastic net (pre-registered)": row(p4, head),
             "BL, no views (prior only)": row(p4, "BL prior only γ=5"),
             "Final design (EN + LightGBM, ML risk)": row(fd, final)}

    t_rows = {m: turn[(turn["a"] == f"S6 {m} Ω-A γ=5 τ=0.05")].iloc[0]
              for m in ("Elastic net", "LightGBM", "MLP")}
    a_ = acc.set_index(["model", "period"])["mse_log_vol"]
    full = "2016–2026"
    ft = fdt.set_index(["a", "b"])
    walk = ex.loc["A: $10,000, medium risk"]
    cfg = load_config()
    rec = recommend(UserRequest(float(walk["amount"]), walk["risk"]), cfg, load_processed(cfg),
                    as_of=walk["as_of"])
    assert len(rec.holdings) == walk["n_holdings"], "tool output differs from phase5_examples.csv"
    data = {
        "table": table,
        "turnover": {m: {"s5": r(x["turnover_b"]), "s6": r(x["turnover_a"]), "t": r(x["t_nw"], 1)}
                     for m, x in t_rows.items()},
        "forecast": {m: {"ic": r(ev.loc[m, "ic_mean"], 4), "ic_t": r(ev.loc[m, "ic_t_nw"], 2),
                         "hit": r(ev.loc[m, "hit_rate"], 4)}
                     for m in ("Elastic net", "LightGBM", "MLP")},
        "base_rate_up": r(ev.loc["Elastic net", "base_rate_up"], 4),
        "tests": {"n": int(len(p4t)), "min_holm": r(p4t["boot_p_holm"].min()),
                  "head_vs_prior": r(p4t.iloc[-1]["sharpe_diff"]),
                  "final_vs_prior": r(ft.loc[(final, "BL prior only, sample Σ"), "sharpe_diff"]),
                  "final_vs_prior_p": r(ft.loc[(final, "BL prior only, sample Σ"), "boot_p_holm"]),
                  "final_vs_head": r(ft.loc[(final, "S6 headline: elastic net, sample Σ"), "sharpe_diff"]),
                  "mlsigma_vs_prior": r(ft.loc[("BL prior only, ML Σ", "BL prior only, sample Σ"), "sharpe_diff"]),
                  "mlsigma_vs_prior_p": r(ft.loc[("BL prior only, ML Σ", "BL prior only, sample Σ"), "boot_p"])},
        "risk": {"mse_trailing": r(a_[("Trailing 63-day volatility", full)], 4),
                 "mse_har": r(a_[("HAR", full)], 4), "mse_en": r(a_[("Elastic net (ML)", full)], 4),
                 "dm_p_max": r(dm["p_value"].max(), 3),
                 "bias_sample": r(lvl[(lvl.portfolio.str.startswith("BL prior")) & (lvl.risk_matrix == "sample Σ")].bias.iloc[0]),
                 "bias_ml": r(lvl[(lvl.portfolio.str.startswith("BL prior")) & (lvl.risk_matrix != "sample Σ")].bias.iloc[0]),
                 "prior_ml_turnover": r(fd.loc["BL prior only, ML Σ", "avg_turnover"]),
                 "prior_ml_sharpe": r(fd.loc["BL prior only, ML Σ", "sharpe"]),
                 "final_bias_sample": r(lvl[(lvl.portfolio.str.startswith("Final")) & (lvl.risk_matrix == "sample Σ")].bias.iloc[0]),
                 "final_bias_ml": r(lvl[(lvl.portfolio.str.startswith("Final")) & (lvl.risk_matrix != "sample Σ")].bias.iloc[0])},
        "pull": {d: {k: r(v) for k, v in pull.loc[d].items()} for d in pull.index},
        "sensitivity": {"markowitz": r(sens["markowitz"].median()),
                        "bl": r(sens["black_litterman"].median()),
                        "error_sd": r(sens["forecast_error_sd"].median(), 4),
                        "n_dates": int(sens["date"].nunique()), "n_draws": int(sens["draw"].nunique())},
        "kappa": {"median": int(round(cond["kappa"].median())), "max": int(round(cond["kappa"].max()))},
        "r2": {"share_less": r(r2.loc["share_S6_trades_less_than_S5", "median"]),
               "s5_turn": r(r2.loc["S5_turnover", "median"]), "s6_turn": r(r2.loc["S6_turnover", "median"]),
               "diff_med": r(r2.loc["S6_minus_prior_sharpe", "median"]),
               "diff_min": r(r2.loc["S6_minus_prior_sharpe", "min"]),
               "diff_max": r(r2.loc["S6_minus_prior_sharpe", "max"]),
               "beats_prior": r(r2.loc["share_S6_beats_prior", "median"]),
               "orig_s6_sharpe": r(rank.query("universe=='Original 51' and strategy=='S6' and metric=='sharpe'").value.iloc[0]),
               "rand_s6_sharpe": r(rank.query("universe=='Original 51' and strategy=='S6' and metric=='sharpe'").random_median.iloc[0]),
               "orig_s1_ret": r(rank.query("universe=='Original 51' and strategy=='S1' and metric=='return'").value.iloc[0]),
               "rand_s1_ret": r(rank.query("universe=='Original 51' and strategy=='S1' and metric=='return'").random_median.iloc[0])},
        "tool": {"as_of": walk["as_of"], "n_holdings": int(walk["n_holdings"]),
                 "n_target": int((rec.target > 0).sum()),
                 "cash": r(walk["cash"], 2), "invested": r(walk["invested"], 2),
                 "held_vol": r(walk["held_vol_pa"]), "target_vol": r(walk["target_vol_pa"]),
                 "gap": r(walk["max_abs_weight_gap"], 4),
                 "sectors": {s: r(v) for s, v in zip(sec["sector"], sec["target"])}},
        "example": apple_example(cfg),
        "sim_stats": {c: {"start": r(sim[c].iloc[0]), "end": r(sim[c].iloc[-1]),
                          "ann": r((sim[c].iloc[-1] / sim[c].iloc[0]) ** (365.25 / (pd.Timestamp(sim.index[-1]) - pd.Timestamp(sim.index[0])).days) - 1),
                          "worst": r((sim[c] / sim[c].cummax() - 1).min()),
                          "vol": r(sim[c].pct_change().std() * np.sqrt(12))}
                      for c in sim.columns},
        "compare": {risk: [{k: (r(v) if isinstance(v, float) else v) for k, v in row.items()}
                           for row in grp.drop(columns="risk").to_dict("records")]
                    for risk, grp in pd.read_csv(T / "pres_comparison.csv").groupby("risk", sort=False)},
        "tool_examples": {row["risk"]: {k: (r(v) if isinstance(v, float) else v) for k, v in row.items()}
                          for row in pd.read_csv(T / "pres_tool_examples.csv").to_dict("records")},
        "ref": (lambda ser, comp: {
            "series": {c: [round(float(v), 2) for v in ser[c]] for c in ("Equal weight (1/N)", "Markowitz, medium risk")},
            "stats": {k: {"end": r(row.end), "ann": r(row.cagr), "vol": r(row.vol), "worst": r(row.max_drawdown)}
                      for k, row in (("Equal weight (1/N)", comp[comp.portfolio.str.startswith("Equal")].iloc[0]),
                                     ("Markowitz, medium risk", comp[(comp.risk == "medium") & comp.portfolio.str.startswith("Markowitz")].iloc[0]))},
            "n": len(ser)})(pd.read_csv(T / "pres_reference_series.csv", index_col=0), pd.read_csv(T / "pres_comparison.csv")),
        "sim": {"dates": [d[:7] for d in sim.index],
                **{c: [round(float(v), 2) for v in sim[c]] for c in sim.columns}},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in data.items() if k != "sim"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
