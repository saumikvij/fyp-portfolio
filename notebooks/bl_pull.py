"""How far Black–Litterman moves toward the views, and why (advisor A5.1 item 3).

Run from the repo root after Phase 4 and the final design:  python -m notebooks.bl_pull

Definitions, at each of the 128 rebalance dates t (P = I, so μ_BL − Π = M(Q − Π) with
M = τΣ(τΣ + Ω)⁻¹, T6):
- pull = ‖μ_BL − Π‖₂ / ‖Q − Π‖₂ (0 = stays at the prior, 1 = takes the views);
- ratio = median over stocks of Ω_ii / (τΣ_ii) (how much less the views are trusted
  than the prior, stock by stock);
- diagonal pull = the pull if Σ were diagonal, M_ii = 1 / (1 + Ω_ii / (τΣ_ii));
- with v₁ the top eigenvector of Σ (the market factor) and λ₁ its eigenvalue:
  top_over_avg = λ₁ / (tr Σ / n); share_top = (v₁ᵀ(Q − Π))² / ‖Q − Π‖²;
  move_top = v₁ᵀ(μ_BL − Π) / v₁ᵀ(Q − Π); move_rest = the pull in the directions
  orthogonal to v₁. Exactly: pull² = share_top·move_top² + (1 − share_top)·move_rest².

For the Phase 4 headline (elastic net, sample Σ) and the final design (EN + LightGBM
averaged, Σ = D·R·D), both Ω-A and τ = 0.05. Writes ``report/tables/bl_pull.csv``
(medians over the 128 dates) and ``bl_pull_monthly.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import history_at, rebalance_dates
from src.black_litterman import bl_inputs
from src.data import load_config, load_processed


def decompose(inp: dict, tau: float) -> dict:
    """The pull and its split along the top eigenvector of Σ, at one date."""
    S = inp["Sigma"].values
    d_view = (inp["Q"] - inp["Pi"]).values
    d_post = (inp["mu_bl"] - inp["Pi"]).values
    om = inp["Omega"].values
    lam, V = np.linalg.eigh(S)
    v1 = V[:, -1]
    a_view, a_post = v1 @ d_view, v1 @ d_post
    r_view, r_post = d_view - a_view * v1, d_post - a_post * v1
    diag_m = 1 / (1 + om / (tau * np.diag(S)))
    return {"pull": np.linalg.norm(d_post) / np.linalg.norm(d_view),
            "ratio": float(np.median(om / (tau * np.diag(S)))),
            "diagonal_pull": np.linalg.norm(diag_m * d_view) / np.linalg.norm(d_view),
            "top_over_avg": lam[-1] / lam.mean(),
            "share_top": a_view ** 2 / (d_view @ d_view),
            "move_top": a_post / a_view,
            "move_rest": np.linalg.norm(r_post) / np.linalg.norm(r_view)}


def main() -> None:
    cfg = load_config()
    data = load_processed(cfg)
    stocks = list(cfg["universe"])
    fc_dir = Path(cfg["phase3"]["forecast_dir"])
    tab_dir = Path(cfg["final_design"]["table_dir"])
    tau = cfg["black_litterman"]["tau"]
    dates = rebalance_dates(data["returns_monthly"].index, cfg["backtest"]["oos_start"])
    en = pd.read_parquet(fc_dir / "forecasts_elastic_net.parquet")
    views = {m: pd.read_parquet(fc_dir / f"forecasts_{m}.parquet")
             for m in cfg["final_design"]["view_models"]}
    avg = sum(views.values()) / len(views)
    vol = pd.read_parquet(fc_dir / "vol_forecasts_elastic_net.parquet")
    designs = {"Headline S6 (elastic net, sample Σ)": (en, None),
               "Final design (EN + LightGBM, ML Σ)": (avg, vol)}

    rows = []
    for name, (fc, v) in designs.items():
        for t in dates:
            inp = bl_inputs(history_at(data, t), fc, None, stocks, cfg, "A", tau,
                            vol_forecasts=v)
            rows.append({"design": name, "date": t, **decompose(inp, tau)})
    monthly = pd.DataFrame(rows)
    gap = (monthly["pull"] ** 2 - (monthly["share_top"] * monthly["move_top"] ** 2
                                   + (1 - monthly["share_top"]) * monthly["move_rest"] ** 2))
    assert gap.abs().max() < 1e-10, "pull decomposition identity fails"
    monthly.to_csv(tab_dir / "bl_pull_monthly.csv", index=False)
    summary = monthly.drop(columns="date").groupby("design", sort=False).median()
    summary.to_csv(tab_dir / "bl_pull.csv")
    pd.set_option("display.width", 200)
    print("Medians over the 128 rebalance dates:")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
