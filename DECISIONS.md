# Decision log

Every choice not fixed by the project plan is recorded here: what was chosen, what else was considered, and why. Newest entries go at the bottom of each phase.

## Phase 0 — Setup & data (23 Sep 2026)

### D0.1 Repo lives in `FYP/`, not `fyp-portfolio/`
- **Chosen:** use the existing `FYP/` git repo as the project root; plan Section 7 updated to match.
- **Alternative:** a `fyp-portfolio/` subfolder, as the plan originally showed.
- **Why:** the plan and git history already live in `FYP/`; a subfolder adds nesting for no benefit.

### D0.2 Stock universe: 51 stocks, fixed in `config.yaml`
- **Chosen:** 51 current S&P 500 large caps, 4–6 per GICS sector (6 in IT; 5 each in Consumer Discretionary, Consumer Staples, Health Care, Financials, Industrials; 4 each in the other five), all trading since before January 2010.
- **Rule:** the stock must have a full price history from the start of the sample, so every stock is in the backtest for the whole period and the covariance matrix is always n × n with n fixed.
- **Consequences:** stocks listed after 2010 are excluded even though they are large today, for example META (IPO 2012), TSLA (IPO June 2010), ABBV (2013), PYPL (2015), and LIN (current listing 2018). This makes survivorship bias stronger (plan Section 3), which the report must discuss.
- **Alternative:** a point-in-time S&P 500 membership list. Rejected because it needs membership data that isn't freely available, and a changing universe complicates Σ and the BL prior.

### D0.3 Sectors are GICS labels fixed in the config, not taken from Yahoo
- **Why:** Yahoo uses its own sector names (e.g. "Technology", "Consumer Cyclical") that don't match GICS, and they can change between downloads. Fixed labels keep sector constraints reproducible.

### D0.4 Adjusted close and simple returns
- **Chosen:** Yahoo's adjusted close (includes splits and dividends), simple returns r = P_t/P_{t−1} − 1.
- **Why:** portfolio returns are weighted sums of simple returns (μᵀw), which the whole mean-variance framework relies on. Log returns don't aggregate across assets.

### D0.5 Trading calendar = SPY's trading days
- **Why:** gives one NYSE calendar for all series. ^IRX trades on the bond calendar and has a few different holidays; it is aligned to this calendar.

### D0.6 Cleaning rules
- Short gaps (≤ 5 trading days) are forward filled with the last price, which uses only past data. A ticker with > 1% missing days, a longer gap, or no price on the first day is rejected with an error, not silently repaired.
- Volume is set to 0 on filled days (no trading happened).
- Non-positive prices are treated as missing.
- Daily moves above 40% are logged to `extreme_returns.csv` for manual review, not removed. None occurred in the current data (largest: ORCL +36% in Sept 2025, which is genuine).
- All thresholds live in `config.yaml`.

### D0.7 Risk-free rate conversion and timing
- **Chosen:** y = ^IRX / 100, treated as an annual rate and compounded: r_monthly = (1+y)^(1/12) − 1, r_daily = (1+y)^(1/252) − 1.
- **Timing:** the risk-free return for the month ending at t uses the yield observed at the previous month-end (known when the month starts). No look-ahead.
- **Approximation:** ^IRX is quoted on a discount basis, not as an effective annual yield. The difference is a few basis points per year, negligible next to equity returns. Note it in the report.
- **Alternative:** simple division y/12. The compounded version is almost identical and slightly more correct.

### D0.8 Sample end fixed at 2026-08-31
- **Chosen:** a fixed end date in the config (the last complete month) rather than "latest available".
- **Why:** reproducibility. The raw download is cached in `data/raw`, so re-running gives identical data. A fresh download (`--force`) can differ slightly because Yahoo rescales past adjusted prices after each new dividend; returns barely change. To extend the sample, change `data.end` and re-run with `--force`.

### D0.9 Shares outstanding: one snapshot (23 Sep 2026), all share classes
- Saved in `shares_outstanding.csv` with an `as_of` date. Used only in Phase 4 for the approximate market-cap weights of the BL prior (plan Section 3 limitation).
- **Chosen:** Yahoo's `impliedSharesOutstanding`, which counts all share classes and matches Yahoo's reported market cap for all 51 stocks.
- **Rejected:** Yahoo's `sharesOutstanding` (first version). It counts one share class only and understated five market caps: GOOGL by 2.08× (class A only: $2.0T instead of $4.3T), NKE 1.23×, SPG 1.17×, UPS 1.14×, PLD 1.02×. That would have distorted w_mkt and so the BL prior Π. Found in the data audit (D0.12); the single-class count is kept as `shares_primary` for reference.
- **Caveat:** for SPG and PLD the implied count includes operating-partnership units that convert into shares. This matches how Yahoo computes market cap.

### D0.10 Environment: Python 3.14 venv, pinned versions
- Versions pinned in `requirements.txt`. LightGBM needs the OpenMP runtime on macOS (`brew install libomp`); installed 23 Sep 2026 and LightGBM 4.7.0 verified to train.

### D0.11 Plan parameters entered in `config.yaml` now
- γ levels (10/5/2), τ = 0.05 and its grid, δ = 2.5, cost levels (0/10/25 bps), w_max = 10%, out-of-sample start 2016-01, 252-day covariance window, α = 0.95 are copied from the plan. The τ grid values (0.01–0.25) are my choice; the plan only says "a grid".

### D0.12 Data audit (23 Sep 2026): result and what was checked
A full audit of `data/raw` and `data/processed` beyond the unit tests. Result: **clean**, after the share-count fix in D0.9.
- **Integrity:** no NaN, no inf, no duplicate dates in any table; all 52 price series complete from 4 Jan 2010 (zero forward-filled days for stocks; 2 holiday days filled for ^IRX).
- **Calendar:** no weekends; 250–253 trading days per year. The only gap longer than a normal weekend is 29–30 Oct 2012 (market closed for Hurricane Sandy), which is genuine.
- **Stale prices:** longest run of unchanged prices is 2 days; ≤ 1.5% of days have zero return for any stock.
- **Splits:** no day where the unadjusted close jumps > 35% without the adjusted price following (the only > 35% move is ORCL +35.9% on 10 Sep 2025, a real earnings jump).
- **Dividends:** the adjustment factor (Adj Close / Close) is ≤ 1 and never decreases over time for any stock.
- **Spin-offs:** Yahoo has already adjusted past prices for every spin-off checked (ABT→AbbVie 2013, COP→Phillips 66 2012, HON 2018 and 2025, MRK→Organon 2021, PFE→Viatris 2020, SPG 2014, APD 2016, CMCSA→Versant 2026): no artificial price drop on the spin-off dates.
- **Large moves:** 73 daily moves above 15%. Most fall on market-wide event days (COVID crash and rebound March 2020, vaccine news 9 Nov 2020); the rest are single-stock moves on known news dates (e.g. NVDA earnings, UNH 2025). A bad price usually shows as a spike that reverses the next day: all 26 such cases are 9–23 Mar 2020, when SPY itself moved about ±9% a day, and there are none outside that window. None removed.
- **Volume:** split-adjusted (no step change at the AAPL, NVDA, AMZN, GOOGL, WMT splits), no zero-volume days.
- **Sanity:** SPY 14.2% per year over the sample; the equal-weight stock return has 0.95 correlation with SPY; ^IRX between −0.1% and 5.35%, with year-end levels matching the known rate history (near zero 2010–2015 and 2020–21, about 5% in 2023). The 7 slightly negative days are all 19–27 Mar 2020, when T-bill yields briefly dipped below zero.

## Phase 1 — Optimization core (23 Sep 2026)

### D1.1 Covariance: trailing 252 days, scaled to monthly by × 21
- Σ_monthly = (252/12) × Σ_daily, which assumes daily returns are uncorrelated over time. Using daily data keeps the estimate recent; monthly returns over 252 days would give only 12 observations for a 51 × 51 matrix, which would be singular.
- Checked on the real data: Σ is positive definite at every yearly check date (the standing assumption of T1–T5).

### D1.2 Historical mean: expanding window of raw (not excess) monthly returns
- **Why raw is fine:** with the budget constraint 1ᵀw = 1, adding a constant c to every μᵢ adds c to the objective and doesn't change the optimal w, even with bounds. So subtracting r_f doesn't matter for mean-variance. Only the tangency portfolio needs μ − r_f 1, and it takes r_f explicitly.
- Window length is in the config (`estimators.mean_window_months`, null = expanding).

### D1.3 Solver: CLARABEL (interior point) rather than OSQP
- T4 needs accurate Lagrange multipliers. CLARABEL returns duals accurate to about 1e-9; OSQP (first-order ADMM) is faster but less accurate. At n = 51 speed doesn't matter.

### D1.4 KKT sign convention and multiplier meaning
- Stationarity is written as ∇f + ν1 − λ + η + Sᵀ(ρ_up − ρ_low) = 0 for f = (γ/2)wᵀΣw − μᵀw, matching cvxpy's duals (verified numerically).
- Equivalently μᵢ − γ(Σw)ᵢ = ν − λᵢ + ηᵢ: every asset held strictly inside its bounds has the same marginal utility ν; a zero-weight asset has marginal utility ν − λᵢ ≤ ν; an asset at the cap has ν + ηᵢ ≥ ν. Tested in `test_T4_multiplier_interpretation`. Use the same convention in the written T4 proof.

### D1.5 Weight tolerance 1e-5 for "at the bound"
- Interior-point solvers stop a small distance inside active bounds (e.g. 4e-7 instead of 0, 0.1999993 instead of 0.2). `optimization.weight_tol` = 1e-5 decides when a weight counts as zero or capped (tests, holdings counts). Solver weights are not rounded, so the KKT checks stay exact.

### D1.6 How T1 is tested
- Instead of comparing two solvers, the test checks the inequality behind the uniqueness proof: at the optimum w*, U(w*) − U(w) ≥ (γ/2)(w − w*)ᵀΣ(w − w*) for 200 random feasible w. With Σ ≻ 0 the right side is > 0 for w ≠ w*, so no other feasible point ties.

### D1.7 Sector constraints as {sector: (lower, upper)}
- One format covers the plan's "optional sector constraints" and the user's sector preferences (Phase 5): excluding a sector is (0, 0), capping one is (0, u). Default: none (`optimization.sector_bounds: {}`). Unknown sector names raise an error rather than being ignored.

### D1.8 Figures come from a script, not a Jupyter notebook
- `notebooks/phase1_frontier.py` runs with one command and always rebuilds the figures from the config. Jupyter isn't installed, and a script is easier to re-run after data changes.
- Axes are annualized (mean × 12, volatility × √12). Stocks with volatility above 40% per year or returns above the plot range are left out of the zoomed view and counted in a note (3 stocks).
- r_f for the tangency portfolio is the T-bill yield observed at the estimation date (3.67% per year on 2026-08-31).

### D1.9 Finding to discuss in the report: in-sample optimism of historical means
- At 2026-08-31 the ex-ante Sharpe ratios are about 1.6–2.5 per year (`phase1_portfolios.csv`), far above what stocks deliver out of sample (SPY: about 0.74 over 2010–2026, from 14.2% return, 17.1% volatility, 1.5% average r_f). This is estimation error in μ (plus survivorship bias, D0.2) being "optimized" into the portfolio. It is the motivation for T5 (sensitivity) and for Black–Litterman, and the Phase 2 backtest will measure it out of sample.

## Advisor meeting (23 Sep 2026)

### A1 Phases 0–1 approved as they stand
- Presented: the data pipeline and audit, the optimization core, the T1–T4 checks and the frontier figures (progress page).
- Four points were raised for confirmation: universe of stocks listed before 2010 (D0.2), covariance from daily returns scaled × 21 (D1.1), current share counts for BL market caps (D0.9), and proving T5 for the unconstrained / equality-constrained case.
- **Outcome:** the advisor said all of it is fine as it is. No changes; the decisions above stand.

## Phase 2 — Backtest engine & baselines (26 Sep 2026)

### D2.1 Look-ahead is prevented by construction
- The engine slices every table to `.loc[:t]` into a `History` object before calling a strategy, so a strategy cannot read future data even by mistake. Phase 3 models and the Phase 4 BL strategy will use the same interface.
- Two tests back this up: a strategy asserts it never sees a date after t, and scrambling all data after t leaves every weight and return dated ≤ t unchanged.

### D2.2 Timing: 128 out-of-sample months, Jan 2016 – Aug 2026
- The first portfolio is chosen at 31 Dec 2015 using only data to that date and held over January 2016; the last is chosen at 31 Jul 2026 and held over August 2026.

### D2.3 Turnover measured against drifted weights; the first trade counts
- Turnover at t = Σ|w_target − w_drifted|, where drifted weights are last month's after a month of price moves. So even 1/N trades a little each month (4.6% on average).
- Building the portfolio from cash is turnover 1 and is charged costs, the same for every strategy. The *average* turnover reported leaves this first month out, so SPY buy-and-hold shows 0.

### D2.4 Costs: multiplicative, charged at the start of the month
- Net return = (1 − c·turnover)(1 + gross) − 1 with c = bps / 10 000 (grid 0 / 10 / 25). For the daily series the cost is charged on the month's first trading day, so daily net returns compound exactly to the monthly net return (tested).
- Weights don't depend on costs, so each strategy runs once and costs are applied afterwards.

### D2.5 Solver dust removed from backtest weights
- Weights below `weight_tol` (1e-5) are set to 0 and the rest rescaled to sum to 1, so solver noise of ~1e-9 doesn't show up as turnover.

### D2.6 VaR and CVaR estimators
- VaR_α is the lower empirical quantile of the loss (smallest ℓ with F̂(ℓ) ≥ α). CVaR is computed with the Rockafellar–Uryasev formula at ζ = VaR_α; the tests confirm it equals both the direct tail average and the RU minimum over ζ.
- **Caveat for the report:** 128 monthly returns give a 5% tail of only about 6.4 observations, so monthly VaR / CVaR are noisy. As the plan suggests, daily VaR / CVaR (about 2,680 days) are reported as a check, and they give the same ranking.

### D2.7 Sharpe confidence interval: Lo (2002), i.i.d. version
- SE = √((1 + SR²/2)/T) per month, annualized by √12, z = 1.96. The formula is cited (proof is optional item O1). A Monte Carlo test confirms about 95% coverage for i.i.d. normal returns. Lo's autocorrelation-adjusted version isn't used.

### D2.8 T7 counterexample used in the tests
- Two independent loans, each losing 100 with probability 4% (else 0). Alone, P(loss > 0) = 4% < 5%, so VaR₉₅ = 0; together, P(any default) = 1 − 0.96² = 7.84% > 5%, so VaR₉₅(A+B) = 100 > 0 + 0. The same numbers can be used in the written proof of T7.

### D2.9 Strategy set
- S3 and S4 use the same constraints as the plan's main problem: long-only, 10% cap, no sector bounds (config default). S4 is run for all three γ levels; γ = 5 (medium) is the headline S4 in figures.
- Weight stability = mean Σ|w_t − w_{t−1}| between consecutive *target* portfolios, which separates the optimizer changing its mind (T5) from price drift.

### D2.10 Findings from the baseline backtest (10 bps)
- **Markowitz doesn't beat 1/N out of sample**, in line with DeMiguel et al. (2009): Sharpe 0.96 for S1 against 0.85–0.95 for S4. *(Corrected 3 Oct, see A2: the original wording inferred non-significance from overlapping individual intervals, which is not valid. The paired tests in D2.11 now support it.)*
- **Drawdowns (corrected 3 Oct, see D2.12):** on month-end values S4 has the worst drawdowns (26–30% against 19% for 1/N and 24% for SPY), but on the daily path the order reverses: 1/N 33%, SPY 34%, S4 29–31%, S3 28%. Month-end prices hid how far 1/N and SPY fell inside March 2020, so *no strategy can be said to have the worst drawdown*. S4 does have the least stable weights. Its *target* weights change by 13–20% a month (Σ|w_t − w_{t−1}|), and its *turnover* after price drift is 16–21% a month (Σ|w_t − w_drifted|), against 0% and 4.6% for 1/N. See A2 for the difference between the two measures. This is the empirical side of T5.
- **Minimum variance (S3) does what it promises:** lowest volatility (11.9%), CVaR (6.4% monthly) and drawdown (16%), but also the lowest return (12.0%) and the highest turnover (25%).
- **Variance and CVaR disagree once:** SPY has lower volatility than S4 (γ = 5) (15.1% vs 15.3%) but a worse CVaR (monthly 9.1% vs 8.7%; daily 2.71% vs 2.57%). The gap is small but consistent at both frequencies. This is the tail-risk discussion the plan asks for.
- **κ(Σ)** ranges from 129 to 1,540 (median 371), with the maximum in April 2020, when the COVID crash made one market-wide eigenvalue dominate. Errors in μ can therefore be amplified by factors in the hundreds (T5).
- Costs matter most for the high-turnover strategies: going from 0 to 25 bps lowers S3's Sharpe from 0.86 to 0.79 but barely moves 1/N or SPY.

### D2.11 Paired tests of Sharpe-ratio differences (added 3 Oct after advisor feedback)
- **Chosen:** for every pair of strategies, a paired circular block bootstrap of the annualized Sharpe difference (block 6 months ≈ T^(1/3), 10 000 samples, p-value from the re-centred bootstrap distribution, in the spirit of Ledoit & Wolf 2008). It draws the same months for both strategies, so it keeps their correlation and short-run autocorrelation, and it doesn't assume normality.
- **Check:** the Jobson–Korkie test with Memmel's (2003) correction, an analytic test that accounts for the correlation ρ between the two strategies but assumes i.i.d. normal returns. Both are in `src/metrics.py`; tests confirm Memmel's test has ≈ 5% size for equal Sharpes with ρ = 0.9, and that the bootstrap detects a real gap.
- **Result (10 bps, `phase2_sharpe_tests.csv`):** none of the 15 pairs differs significantly at 5%. Smallest bootstrap p-value 0.29 (S4 γ = 5 vs γ = 2); 1/N vs SPY +0.09 [−0.11, 0.30], p = 0.37; 1/N vs Markowitz γ = 5 +0.08 [−0.33, 0.48], p = 0.70. The two methods agree on every pair (all p > 0.29).
- Because the strategies are highly correlated (ρ = 0.71–0.97), the intervals for the *differences* are much narrower than the individual Sharpe intervals suggested, so the paired test is the right tool. No multiple-testing correction is needed since nothing rejects.

## Advisor feedback (received 3 Oct 2026, on the Phase 2 report)

### A2 Three points, and what was done
1. **Statistical significance.** Overlapping individual Sharpe intervals do not show that a difference is insignificant. → Added direct paired tests of Sharpe differences that account for dependence between strategies (D2.11). The conclusion now rests on those tests, and D2.10 is corrected.
2. **"13–20% monthly change" was ambiguous.** That figure is the change in *target* weights between consecutive months, Σ|w_t − w_{t−1}| (weight stability). The amount actually *traded* is turnover, Σ|w_t − w_drifted|, measured after a month of price drift: 16–21% a month for Markowitz. Both sum buys and sells, so 20% turnover means about 10% of the portfolio sold and 10% bought. From now on reports name the measure every time and lead with turnover (what costs are charged on). D2.10 updated.
3. **Next-week priority: one forecasting model first.** → Phase 3 starts with a single model (elastic net) and a documented chronological training/validation procedure, compared with simple baselines, before LightGBM and the MLP are added (D3.x).

## Phase 3 — ML forecasting, step 1 (3 Oct 2026)

### D3.1 One model first: elastic net
- Per the advisor (A2.3), one model is completed and compared with baselines before LightGBM and the MLP. The elastic net goes first: it is linear, its coefficients can be read directly, and ridge and lasso are special cases.

### D3.2 Features: 13, not "about 15"
- The plan's list, with one merge: "1-month momentum" and "1-month reversal" are the same signal (last month's return; the sign is learned), so it appears once as `rev_1m`. Definitions are in `src/features.py`.
- Windows: 21 / 63 / 252 trading days. RSI uses simple 14-day averages of gains and losses (Wilder's exponential smoothing would also be point-in-time, but the simple version is easier to state). "Volume trend" uses share volume (log of 1-month over 12-month average), because historical shares outstanding aren't available for a true turnover ratio.
- Features start in Jan 2011, the first month-end with 12 months of monthly prices and 252 trading days.

### D3.3 Cross-sectional rank normalization to [−0.5, 0.5]
- Each month every feature is replaced by its rank among the 51 stocks, scaled to [−0.5, 0.5], ties averaged (plan 4.1). This removes outliers and level shifts over time.

### D3.4 Target: next-month excess return, not ranked
- target(i, t) = r_{i,s} − r_f,s for the next month-end s, kept in return units because the Black–Litterman views Q (Phase 4) must be return forecasts. The realization date s is stored with every row, so training sets are cut by when a target became known, not by feature date.

### D3.5 Chronological training and validation procedure
At each forecast date t (Dec 2015 – Jul 2026, 128 month-ends):
1. **Available data:** rows with target realized by t (target_date ≤ t), i.e. feature months up to t − 1 month. Expanding window starting Jan 2011.
2. **Retrain once a year** (plan 4.3), starting Dec 2015. Split the available feature months in time order: the **last 24 months are validation**; all earlier months are the **tuning set**. Fit every (α, l1_ratio) on the tuning set, score by validation MSE, keep the best.
3. **Refit** the chosen setting on tuning + validation months, so the most recent data is used.
4. **Forecast** every month until the next retrain, using the fixed model and that month's features.
- Example, first retrain (Dec 2015): tuning Jan 2011 – Nov 2013, validation Dec 2013 – Nov 2015, refit on Jan 2011 – Nov 2015 (3,009 rows, last target realized Dec 2015), forecasts made Dec 2015 – Nov 2016.
- Every retrain is logged in `phase3_training_log.csv` (11 retrains).
- No random k-fold anywhere; the seed is fixed (42) for reproducibility.

### D3.6 Hyperparameter grid
- α ∈ {1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2}, l1_ratio ∈ {0.1, 0.5, 0.9, 1.0}: 28 settings. The α range is set so that, for rank features in [−0.5, 0.5] and monthly returns with sd ≈ 7%, it spans "all features kept" to "all coefficients zero".

### D3.7 Baselines
- **Historical mean (plan baseline):** each stock's average realized excess return so far, refit monthly (expanding).
- **Zero forecast:** the Gu, Kelly & Xiu (2020) benchmark for R²_oos.

### D3.8 Leakage guarantees
- Features: each month-end's features are computed from data sliced to that date; a test scrambles all data after t and checks no feature dated ≤ t changes.
- Training: the procedure only uses rows with target_date ≤ t. Tests check, for every retrain, that the last target used is realized by the retrain date, that validation months lie after the tuning months and before the forecast date, and (end to end) that scrambling all raw data after t leaves every forecast dated ≤ t identical.
- Target alignment was checked on the real data: the target at t has correlation 0.9998 with next month's return (the gap is r_f) and −0.003 with the current month's.

### D3.9 Evaluation definitions
- R²_oos pooled over all stock-months, against zero and against the historical mean.
- Rank IC: monthly Spearman correlation; its mean and t-statistic are over months where the forecasts differ across stocks (all 128 for the historical mean, 80 for the elastic net, see D3.11). The difference to the baseline uses a paired t-test on the monthly IC.
- Hit rate reported with the base rate (share of positive realized returns, 56.5%).
- Quintile spread: top minus bottom fifth by forecast, equal-weighted, monthly.
- Permutation importance: each retrained model is scored only on the months it actually forecast; MSE increase when one feature is shuffled, 20 repeats, weighted by block size.

### D3.10 S5 definition
- Mean-variance with μ = elastic-net forecasts, the same Σ and constraints as S4 (long-only, 10% cap), all three γ levels.

### D3.11 Findings (step 1): no reliable predictive benefit detected under the tested conditions
- **Forecast accuracy:** R²_oos against zero is 2.01% (elastic net) vs 1.72% (historical mean). Most of both comes from predicting a positive average return (mean² / variance of the target ≈ 2.7%), not from telling stocks apart. Against the historical mean the elastic net improves R²_oos by only 0.30%.
- **Ranking stocks:** the elastic net's rank IC is −0.013 (t = −0.48), the historical mean's +0.018 (t = 0.80); the difference has t = −1.44. Quintile spread: elastic net −0.14% a month (t = −0.26), historical mean +0.40% (t = 0.81). Hit rate 56.5% for both, equal to the base rate. Neither model ranks stocks better than chance.
- **The model often switches itself off:** in 4 of 11 retrains (Dec 2016, 2017, 2020, 2021) validation chose α large enough to zero every coefficient, so every stock got the same forecast (48 of 128 months). The procedure is doing its job: in those years no feature helped on validation data.
- **Why:** no feature has a significant univariate rank IC in this universe, either out of sample or over 2011–2026 (largest t-statistic 1.67, for 1-month volatility). This fits the literature that return anomalies are much weaker among the largest stocks (e.g. Gu, Kelly & Xiu 2020; Hou, Xue & Zhang 2020).
- **Permutation importance:** beta, idiosyncratic volatility and RSI helped out of sample; 1-month volatility, max drawdown, max daily return and 12–1 momentum made forecasts worse.
- **S5 (10 bps):** Sharpe 0.69–0.76 against 0.85–0.95 for S4 and 0.96 for 1/N, with much lower drawdowns (16–19%) but **turnover of 60–80% a month** after drift (target weights change 58–79% a month). Against S4 the differences are not significant (bootstrap p 0.44–0.50); against 1/N they are borderline (p = 0.07, 0.08, 0.21 for γ = 10, 5, 2).
- **Interpretation for the project:** noisy forecasts fed straight into mean-variance produce unstable, expensive portfolios, which is exactly the T5 problem. This is the case Black–Litterman is designed for: with Ω set from each stock's past forecast errors, weak forecasts should be shrunk toward the market prior. S6 vs S5 in Phase 4 tests that directly.

### D3.12 Open question for the advisor before step 2
- Given D3.11, LightGBM and the MLP might find nothing a linear model missed. **Resolved 3 Oct:** the student chose option (a), to proceed as planned and report all three models honestly (D3.13–D3.17).

### D2.12 Robustness of the Phase 2 results (added 3 Oct)
- **Bootstrap block length:** Sharpe-difference p-values with 3- and 12-month blocks are close to the 6-month ones for every pair (`boot_p_block3`, `boot_p_block12` in `phase2_sharpe_tests.csv`); no conclusion changes.
- **Multiple testing:** the 15 pairwise tests form one family; Holm-adjusted p-values (`boot_p_holm`) are all 1.0. Nothing was significant before adjustment either.
- **Daily drawdowns:** `max_drawdown_d` is now reported next to the month-end figure; it changes the drawdown ranking (D2.10 corrected).
- **Execution timing:** the main backtest trades at the close of the decision day t, as in the academic literature, since all signals use data up to that close. Trading one day later instead (`phase2_execution_lag.csv`) changes no Sharpe ratio by more than 0.02.

## Phase 3 — ML forecasting, step 2: all three models (3 Oct 2026)

### D3.13 LightGBM and MLP set-up
- **LightGBM:** grid num_leaves ∈ {7, 15} × min_child_samples ∈ {100, 300}; learning rate 0.02, row and feature subsampling 0.8, L2 penalty 1. For each setting the number of trees (up to 2,000) is chosen by early stopping on the chronological validation months; the final refit uses that count. Deterministic mode, one thread, fixed seed.
- **MLP:** scikit-learn MLPRegressor with 2 or 3 hidden layers ((32, 16) or (32, 16, 8)) × L2 penalty {1e-4, 1e-2}, Adam, batch 256, targets scaled to unit variance. **Early stopping uses the chronological validation months**: the network is trained one epoch at a time and the epoch with the lowest validation MSE is kept (patience 20, up to 200). scikit-learn's built-in early stopping is *not* used because it holds out a random 10% of rows, which would mix future months into training (plan 4.3). A test checks it stays off.
- Same splits, retrain dates and leakage tests as the elastic net (D3.5, D3.8); the leakage and look-ahead tests now run for all three models.
- **Capability check:** with a planted U-shaped signal that has no linear trend, LightGBM and the MLP reach rank IC > 0.3 while the elastic net stays near 0 (test). So the weak real-data results are not from models unable to learn.

### D3.14 Ω-B ensembles
- For each model and retrain, 10 extra copies are fitted on bootstrap samples of whole months (keeps each month's cross-section), each with its own seed. Ω-B for stock i at t = variance of the 10 copies' forecasts. The main forecast stays the single tuned model; the copies only measure disagreement. Saved to `data/ml/omega_b_<model>.parquet` for Phase 4.

### D3.15 Findings: nonlinearity does not help, in forecasts or portfolios
- **Validation kept the models very simple:** LightGBM chose 1–136 trees (of 2,000 allowed); the MLP chose 1–27 epochs, mostly ≤ 8; the elastic net zeroed every coefficient in 4 of 11 years. All three point the same way: no reliable predictive benefit was detected under the tested conditions (these 13 features, these 51 stocks, 2016–2026).
- **Forecasts (Dec 2015 – Jul 2026):**

| | R²_oos vs 0 | vs hist. mean | Rank IC (NW t) | Quintile spread/month (NW t) | Hit rate |
|---|---|---|---|---|---|
| Historical mean | 1.72% | 0 | +0.018 (0.71) | +0.40% (0.69) | 56.4% |
| Elastic net | 2.01% | +0.30% | −0.013 (−0.55) | −0.14% (−0.29) | 56.5% |
| LightGBM | 2.01% | +0.30% | +0.005 (0.35) | +0.20% (0.73) | 56.4% |
| MLP | 1.53% | −0.19% | −0.007 (−0.50) | +0.07% (0.28) | 55.8% |

  Base rate of positive returns: 56.5%. No model ranks stocks better than chance; LightGBM vs elastic net IC difference t = 1.12, MLP vs elastic net t = −0.09.
- **Portfolios (S5, 10 bps):** Sharpe 0.69–0.76 (elastic net), 0.62–0.70 (LightGBM), 0.48–0.55 (MLP), against 0.85–0.95 for S4 and 0.96 for 1/N. Turnover a month after drift: 60–80%, 66–106% and 113–133%. Nonlinearity does not help the portfolio: S5 LightGBM − S5 elastic net = −0.02 (p = 0.89), MLP − elastic net = −0.17 (p = 0.23) at γ = 5.
- **Significance after Holm correction (20 tests):** only "S5 with the MLP is worse than 1/N" survives (adjusted p = 0.010–0.017 at all γ). Everything else, including every S5-vs-S4 comparison, is not significant.
- **Robustness:** conclusions unchanged with 3- or 12-month bootstrap blocks and with Newey–West t-statistics; trading one day later moves S5 Sharpe ratios by ≤ 0.03; daily drawdowns of S5 are 28–33%, similar to the baselines.
- **Permutation importance** differs across models; the one consistent message is that 1-month volatility hurt out-of-sample forecasts in all three.

### D3.16 Ω-B check: does disagreement track forecast errors?
- Within each month, stocks with more ensemble disagreement do have larger squared forecast errors: average monthly rank correlation 0.13–0.14 (t = 7.7–9.0). Pooled over time it is ≈ 0, because the overall level of disagreement moves with how much each model was allowed to learn, not with how hard the month was.
- Much of the within-month link is volatility: disagreement has rank correlation 0.42–0.51 with 3-month volatility, which itself predicts squared errors (0.22). After controlling for volatility a small link remains (partial correlation 0.03–0.05, t = 2.1–3.3).
- For Phase 4: Ω-B should give larger uncertainty to more volatile stocks and is mildly informative beyond that; Ω-A (past errors) is the natural comparison (plan 4.4).

### D3.17 What Phase 3 means for the project
- The ML forecasts are weak, so the main research question moves to Phase 4: whether Black–Litterman, with Ω set from forecast errors (Ω-A) or disagreement (Ω-B), turns weak, noisy forecasts into stable portfolios (S6 vs S5) without losing to the classical benchmarks (S6 vs S4, S1). With weak views BL should stay close to the market prior, which is the intended behaviour.

## Methodology review (3 Oct 2026)

### R1 Review of Phases 0–3 before reporting
Checked every method and claim for points an examiner could challenge. Changes made:
1. Paired Sharpe-difference tests replace the comparison of separate intervals (D2.11).
2. Holm correction for each family of Sharpe tests (D2.12, D3.15).
3. Bootstrap p-values at 3 / 6 / 12-month blocks (D2.12).
4. Newey–West t-statistics for IC and quintile spreads (D3.15).
5. Daily drawdowns reported; this **corrected a Phase 2 claim** about drawdowns (D2.10, D2.12).
6. One-day execution-lag robustness for every backtest (D2.12, D3.15).
7. MLP early stopping on chronological, not random, validation (D3.13).
8. Turnover vs target-weight change named explicitly everywhere (A2).
9. Planted-signal tests show each model can find a real signal, linear or nonlinear, so weak results come from the data, not the code (D3.13).
10. Ω-B checked against realized errors and volatility before it is used (D3.16).

Unchanged and already documented: survivorship bias (D0.2, approved A1), current share counts (D0.9), daily-to-monthly covariance scaling (D1.1), Lo's i.i.d. Sharpe interval for single strategies (D2.7), simple-average RSI (D3.2).

## Phase 4 — Black–Litterman integration (10 Oct 2026)

### D4.1 Headline configuration fixed in advance
- Headline S6 = elastic net views, Ω-A, τ = 0.05, γ = 5 (medium), written into `config.yaml` before any Phase 4 result was computed. Elastic net because it was the first, documented model (A2.3); Ω-A because it is the plan's main specification (Section 2.4); τ and γ are the plan's defaults. Every other combination is reported as an ablation, so the main conclusion cannot come from picking the best-looking variant.

### D4.2 Market weights for the prior
- w_mkt at t = close_t × shares outstanding, normalized over the 51 stocks. The close is split-adjusted but not dividend-adjusted (a true price level), added to the Phase 0 data as `close.parquet`; all earlier outputs are unchanged (largest difference 3e-15). Shares are the current all-class snapshot (D0.9, approved A1).

### D4.3 Prior: Π = δΣw_mkt with δ = 2.5
- Monthly Σ (same estimate the optimizer uses), so Π is a monthly excess return. A test confirms the defining property: with only the budget constraint and γ = δ, mean-variance at μ = Π returns exactly w_mkt.

### D4.4 Ω-A: past squared errors with a warm-up
- σ²ᵢ = (Σ of the last 24 squared errors + 12·varᵢ) / (nᵢ + 12), where varᵢ is the stock's monthly return variance (diagonal of Σ). Only errors already realized at t are used (forecasts made before t, whose month has ended).
- **Why the warm-up:** forecasts start in Dec 2015, so early in the backtest there are no past errors. varᵢ is the error variance of a forecast with no skill, a neutral starting value that fades as errors accumulate (half weight after 12 months).

### D4.5 Ω-B: raw (plan definition) and level-calibrated
- **Raw Ω-B** = variance of the 10 bootstrap copies' forecasts. Its median is about 0.05 × τσ², against about 19 × τσ² for Ω-A: the copies agree far more closely than the forecasts match reality. Disagreement measures how much the *estimate* depends on the sample, not how wrong the *forecast* is.
- **Calibrated Ω-B ("B-cal")** keeps the relative disagreement across stocks but rescales the level each month so its average equals Ω-A's. Reported as a variant so the comparison Ω-A vs Ω-B isn't decided by scale alone. A floor of 1e-12 keeps Ω positive when copies agree exactly.

### D4.6 Posterior computation and the covariance used in the optimizer
- μ_BL uses the update form Π + τΣ(τΣ + Ω)⁻¹(Q − Π), which equals the T6 precision form (tested, with the GLS form too) and stays stable as Ω → 0.
- The optimizer uses Σ, not the posterior predictive Σ + M of He & Litterman (2002). Since M ⪯ τΣ, Σ + M ⪯ 1.05Σ at τ = 0.05: at most the effect of a 5% higher γ. Using Σ keeps S4, S5 and S6 on the same risk model, so they differ only in μ.

### D4.7 Strategy set and tests
- S6 for every model × {Ω-A, Ω-B, Ω-B-cal} at γ = 5; "BL prior only" (μ = Π, the Ω → ∞ limit of Cor. 6.1) as a reference. Same constraints as S4 and S5.
- Sharpe tests: S6 vs S5, S4 and S1 for all nine S6 variants plus headline vs prior: one family of 28 tests, Holm-adjusted, with 3- and 12-month blocks as a check.
- Stability: paired test of the monthly turnover difference S6 − S5, Newey–West t.

### D4.8 Findings
- **BL makes ML portfolios far more stable.** Headline turnover 30% a month against 72% for S5 (difference −41.5 points, NW t = −5.3). With Ω-A the reduction holds for every model: LightGBM 83% → 32% (t = −9.0), MLP 125% → 52% (t = −20.2). Calibrated Ω-B gives similar reductions (t = −5.6 to −20.7).
- **Raw Ω-B does not stabilize anything:** turnover is unchanged (difference −3 to +3 points) because the views are treated as almost certain (μ_BL moves 92–99% of the way to the views).
- **Returns:** headline Sharpe 0.876 against 0.693 (S5), 0.876 (S4), 0.957 (1/N), 0.963 (prior only). After Holm correction no Sharpe difference in the family of 28 is significant (smallest adjusted p = 0.13). Before correction, BL improves the MLP portfolio (S6 Ω-A vs S5: +0.34, p = 0.011; Ω-B-cal: +0.36, p = 0.004), which does not survive the correction.
- **The views do not add value over the prior:** headline vs prior only −0.09 (p = 0.23). This is consistent with Phase 3: where no reliable predictive benefit was detected, the best BL can do is stay near the market prior, and it does better the closer it stays (D4.9).
- **Tail risk and drawdowns** of S6 (monthly CVaR 7.6%, daily drawdown 31.5%) are in the same range as the other strategies; no strategy is clearly worse in the tail.

### D4.9 Ablations (around the headline)
- **τ:** Sharpe falls and turnover rises steadily as τ grows (τ = 0.01: 0.94 and 19%; 0.25: 0.79 and 52%). **Ω scale:** ×4 gives 0.94 and 19%, ×0.25 gives 0.81 and 49%. Both say the same: the less weight on the views, the better, as expected when the views show no reliable predictive benefit.
- **γ:** S6 beats S5 at every γ (γ = 10: 0.85 vs 0.69; γ = 2: 1.00 vs 0.76). γ = 2 has the highest Sharpe of any strategy (1.00), but it is one of many ablations, not a pre-specified hypothesis, so it is not presented as a finding.
- **Costs:** the BL advantage over S5 grows with costs (headline vs S5 at 25 bps: 0.835 vs 0.592), because S5 trades so much more.
- **Models:** with Ω-A the three models end close together (0.86–0.89), because BL shrinks all of them toward the same prior.

### D4.10 Why the views still move μ_BL noticeably
- Diagonal Ω-A is about 19 × τσ², yet μ_BL moves about 50% of the way to the views across stocks (elastic net). The reason is that τΣ is far from diagonal: along the few market and sector directions with large eigenvalues the prior is uncertain, so views pass through there, while stock-specific differences are shrunk hard. A diagonal ratio understates the views' influence; the diagnostics table reports the actual movement.

## Advisor feedback (received 17 Oct 2026, on the Phase 4 report)

### A3 Comments and actions
- **Positive:** BL integration clearly explained; reduced turnover correctly separated from statistically unconfirmed performance gains; the Ω-A vs Ω-B comparison and the diagnosis and rescaling of bootstrap disagreement were noted as thoughtful; negative findings and sensitivity checks strengthen the work.
- **Wording:** replace "forecasts carry no real signal" with "no reliable predictive benefit was detected under the tested conditions." → Done in D3.11, D3.15, D4.8, D4.9 and in all reports from now on. The precise claim is about these features, this universe and this period, not about prediction in general.
- **Next-week priority:** one reproducible, tested example of the tool, showing how amount, risk tolerance and sector preferences determine an allocation that satisfies the constraints. → Phase 5, D5.x.
- **Reports:** explain not only which model is used but how it is set up and used (inputs, parameters, procedure). → From this week the weekly report includes a set-up section with every parameter.

## Phase 5 — Recommendation tool (17 Oct 2026)

### D5.1 One tested, reproducible example first (advisor A3)
- The tool is built as a command-line program (`python -m src.recommend`) plus six fixed worked examples in `config.yaml`, all covered by tests. A Streamlit interface is optional (the plan's first cut if time is short) and can sit on top of the same `recommend()` function later.

### D5.2 The model behind a recommendation
- The Phase 4 headline, unchanged: elastic-net forecasts → Black–Litterman (Ω-A, τ = 0.05, δ = 2.5, market-cap prior) → constrained mean-variance. No new model choice is made for the tool, so its behaviour is the one that was backtested.
- Forecasts are produced by re-running the Phase 3 walk-forward up to the recommendation date (same yearly retrain dates). A test confirms they equal the Phase 3 forecasts on every shared date. Runtime about 2 seconds.
- **Date:** the latest month-end in the data (31 Aug 2026) by default, or any earlier month-end with `--as-of`. Everything is read from data up to that date (tested by scrambling all later data). Prices are therefore those of the data end date, not today's: the tool is a simulation, as the plan states.

### D5.3 Risk tolerance
- low / medium / high → γ = 10 / 5 / 2 (plan 2.6). The output reports the resulting expected volatility so the choice has a concrete meaning: 8.4% / 10.2% / 15.2% a year in the worked examples B–D.

### D5.4 Sector preferences are constraints, not filters
- Exclude → sector bound (0, 0); maximum → (0, u); minimum → (l, 1). They enter the same optimization problem as the per-stock cap, so the solver guarantees them (T4 holds with the extra multipliers) and the rest of the portfolio is re-optimized around them, instead of deleting stocks afterwards and rescaling.
- Requests are validated before solving, with a message saying what to change: amount ≤ 0, unknown risk level or sector, bounds outside [0, 1] (not silently clipped), minimum > maximum (e.g. excluding a sector and also asking for a minimum in it), minimums summing to more than 100%, or too few allowed stocks to reach 100% under the 10% cap.

### D5.5 From weights to whole shares
- Price = close at the recommendation date (split-adjusted, not dividend-adjusted: the real share price).
- Step 1: round each holding down. Step 2a: if rounding left a sector below its minimum, buy shares in that sector first. Step 2b: buy single shares only where it brings the holding closer to its target (gap > price/2), choosing the largest improvement, within every stock and sector cap.
- **Rejected:** "spend the cash on whatever is most under-filled". The first version did this and bought one $944 COST share to fill a $236 gap, putting 9.4% in a stock targeted at 2.4%. Within the caps, but away from the optimizer's portfolio.
- **Rejected:** fractional shares. Not every broker offers them, and the plan asks for whole-share allocations with leftover cash.
- Weights of the holdings are measured against the full amount, so cash counts as unallocated; that is the stricter way to check minimums.

### D5.6 Worked examples (as of 31 Aug 2026; `phase5_examples.csv`)
| Scenario | γ | Holdings | Cash | Vol (target → held) | Max weight gap |
|---|---|---|---|---|---|
| A: $10k, medium, no preferences | 5 | 36 | $526 | 10.2% → 9.7% | 1.5 pts |
| B: $10k, medium, no Energy, IT ≤ 20% | 5 | 31 | $1,400 | 10.2% → 8.9% | 2.4 pts |
| C: $10k, low, as B | 10 | 31 | $129 | 8.4% → 8.2% | 3.8 pts |
| D: $10k, high, as B | 2 | 14 | $1,652 | 15.2% → 12.6% | 4.9 pts |
| E: $250k, medium, as B | 5 | 44 | $958 | 10.2% → 10.2% | 0.1 pts |
| F: $10k, medium, Health Care ≥ 15% | 5 | 31 | $870 | 10.2% → 9.1% | 2.4 pts |
- Every constraint holds in every scenario, for target weights and for whole shares.
- Preferences change the allocation as intended: in B, Energy goes from 4.9% to 0 and IT from 23.3% to exactly 20%, with the freed weight spread mainly into Consumer Discretionary, Consumer Staples and Industrials. The model's expected excess return barely changes (5.86% → 5.85% a year), so in this model these preferences cost almost nothing.

### D5.7 Limitation found: small amounts can't follow the target closely
- At $10,000, whole shares of high-priced stocks leave 1–17% in cash and holdings up to 4.9 points away from target; held volatility is below the target's because cash has none. At $250,000 the gap is 0.1 points and cash 0.4%. The output always shows target vs held weights and both volatilities, so the user sees the difference. Measured for scenario B's preferences: largest weight gap 2.40 / 1.38 / 0.75 / 0.44 / 0.14 points at $10k / $25k / $50k / $100k / $250k (cash 14.0% / 1.9% / 0.2% / 0.0% / 0.4%). So about $100,000 keeps every holding within half a point of its target. Fractional shares or a stated minimum amount would fix it; noted for the report's limitations.

### D5.8 Wording of model outputs
- The expected excess return is labelled "a model estimate, not a promise" in the output, given the Phase 3–4 finding that no reliable predictive benefit was detected under the tested conditions.

## Decisions for the week of 19 Oct 2026 (recorded 17 Oct, before any work on them)

### A4 Advisor: sectors are chosen for the user (it's a project, not an app)
- The tool will take only **amount** and **risk tolerance**. Sector constraints are set by us in `config.yaml`; the user has no sector input.
- **Rule chosen: no sector above 25% of the portfolio, no sector excluded**, on top of the 10% per-stock cap. Reasons: a standard diversification limit; it rarely binds (IT reaches 23.3% without it), so it changes the tested strategy as little as possible; it needs no view on which sectors are "good".
- **Consistency:** the same rule will be applied to every optimized strategy in the backtest (S3–S6) and Phases 2–4 re-run, so the tool still runs exactly the strategy that was evaluated. Implementation next week; the user-preference code (`--exclude`, `--max-sector`, `--min-sector`) and its tests will be removed or turned into fixed config.

### E1 Planned experiment: weekly rebalancing (specified before any weekly result)
- **Question:** do the conclusions hold at a weekly frequency, and do the forecast tests gain power from ~4× more cross-sections?
- **Why weekly, not daily:** the precision of Sharpe-ratio estimates depends on the length of the sample in years, not on the number of observations (Lo 2002: the annualized standard error ≈ √((1 + SR²/2)/years), frequency cancels), so higher frequency will not sharpen the portfolio tests. Daily targets are the noisiest and daily rebalancing the most expensive; the advisor's own guidance (meeting of 15 Oct) was to aggregate to lower frequency.
- **One change only:** rebalance and forecast weekly (last trading day of each week); target = next-week excess return. Everything else as in the monthly headline: same 13 feature definitions and windows in trading days, same universe, elastic net with the same α / l1-ratio grid, Black–Litterman with Ω-A, τ = 0.05, δ = 2.5, γ = 5, 10% stock cap, 10 bps costs. Horizon-dependent settings scaled to keep the same calendar length: retrain every 52 weeks; validation = last 104 weeks; Ω-A window 104 weeks with a 52-week warm-up; covariance from 252 trading days scaled ×5 to weekly; out-of-sample from the first week of 2016.
- **Reported:** the same forecast metrics (R²_oos, rank IC with Newey–West t, quintile spread) and portfolio metrics (annualized ×52), S1, S4, S5, S6 side by side with the monthly results.
- **Status:** a robustness experiment. **The monthly results stay the main results whatever the weekly ones show**, and the weekly ones are reported in full either way.


## D6 Final design (23 Oct 2026), after the experiment branch

The experiments of 17–23 Oct ran on the git branch `experiment/model-search` (its DECISIONS.md, sections MS1–MS16, WU1–WU7, BL1, WK1–WK2, FN1–FN2, records every design and result; nothing from it changed the main branch until this section). Summary of what was learned there:
- **Return forecasts:** about 1,100 model setups (15 families, 5 training windows, 2 targets, 4 signal sets), a placebo with shuffled targets, a 3-block consistency rule on 2016–21 and a single look at 2022–26: no setup gave a reliable monthly return forecast on the 51 stocks; the best real scores were no better than the placebo's. On 1,047 S&P 1500 stocks at a weekly horizon, four tree models showed a small but consistent ranking skill (rank IC ≈ 0.015, t ≈ 2 in both periods, placebo ≈ 0), too small to improve a Black–Litterman portfolio after costs. Up/down classifiers, IPCA, learning to rank, industry rotation and four ways of changing how BL uses the views did not beat BL without views.
- **Risk forecasts:** an elastic net forecasting next-month volatility beat trailing volatility and the HAR model in both periods (Diebold–Mariano), the one ML result that held out of sample.

### D6.1 What enters the main branch
- **ML risk model** (`src/risk_model.py`): next-month log volatility from 6 volatility inputs, the Phase 3 elastic net and walk-forward; Σ = D·R·D (D = forecast volatilities, R = trailing 252-day correlation). Optional in `black_litterman_strategy` / `bl_inputs` (`vol_forecasts=`); when it is not passed, everything is exactly as before (tested). Diebold–Mariano test added to `src/ml_eval.py` (plan item O3).
- **Views:** the Phase 3 elastic-net and LightGBM forecasts averaged into one view set (both plan models). Averaged, not stacked: their forecast errors are almost perfectly correlated (0.999), so two separate views would count the same evidence twice and over-trust the ML (stacked: Sharpe 2022–26 0.46 vs 0.53 averaged, FN2). LightGBM was chosen among the tree models without using 2022–26 (FN2).
- **Final design** = BL with these averaged views, Ω-A, τ = 0.05, γ = 5, Σ from the risk model (`config.yaml: final_design`, `notebooks/final_design.py`).

### D6.2 How it is reported
- It was chosen **after** seeing results, including 2022–26, so it is reported **next to** the pre-registered Phase 4 headline (S6 with elastic net, D4.1), not instead of it, and its 2022–26 numbers are not an untouched test.

### D6.3 Results (`report/tables/final_design_*.csv`, `final_risk_*.csv`)
- **Risk model:** MSE of log volatility 2016–21 / 2022–26: trailing 63-day 0.194 / 0.119, HAR 0.157 / 0.108, elastic net 0.149 / 0.097; Diebold–Mariano vs trailing volatility t = −2.70 / −2.33, vs HAR −4.60 / −6.13 (all p < 0.02). Over 2016–26: MSE 0.127 vs HAR 0.136 (−7%) and trailing 0.162 (−22%); rank correlation with realized volatility 0.60 vs 0.56 / 0.57 (`final_risk_accuracy.csv`, `final_risk_dm.csv`). For the BL prior portfolio, the stated next-month volatility is closer to the realized one with ML Σ (bias +0.03, RMSE 0.44 in log terms, i.e. risk overstated by about 3% on average) than with the sample Σ (+0.16, 0.53, overstated by about 17%) (`final_risk_level.csv`).
- **What the risk model does not do (A6):** better risk forecasts do not give a better portfolio. BL prior with ML Σ vs sample Σ: Sharpe 0.91 vs 0.96 (difference −0.05, 95% CI [−0.15, +0.03], p 0.26), turnover 49% vs 24% a month (`final_design_tests.csv`, `final_design_metrics.csv`). The improvement claimed for the volatility model is in forecast accuracy only.
- **Portfolios, 2016–2026, 10 bps** (return a year, $10,000 → end, Sharpe; Sharpe 2016–21 / 2022–26; turnover): BL prior 14.6%, $42.6k, 0.96 (1.23 / 0.63), 24%; S6 headline (elastic net) 13.8%, $39.8k, 0.88 (1.16 / 0.50), 30%; EN + LightGBM averaged 13.9%, $40.2k, 0.89; **final design 14.3%, $41.7k, 0.90 (1.17 / 0.53), 52%**; 1/N 15.8%, $48.0k; SPY 15.0%, $44.6k.
- **Paired tests (Holm):** final vs BL prior −0.07 (p 0.83), final vs S6 headline +0.02 (p 0.83). No difference is significant.
- **Reading:** the final design improves on the pre-registered headline and ends close to BL without views, but does not beat it; its clear ML contribution is the more accurate risk forecast, not higher returns. The turnover roughly doubles with the ML Σ (volatility forecasts change every month).

### D6.4 The tool (updated 30 Nov 2026)
- Until 30 Nov the Phase 5 tool ran the Phase 4 headline; switching it was left to the advisor (the tool should run whichever strategy the report presents as the model). Approved 30 Nov: see D7.

## A4 implemented (24 Oct 2026): sector rule in the tool and the backtest, and one complete example

Advisor (meeting after the Phase 5 report): document one complete example from input to recommendation, and apply the proposed sector constraint consistently to both the tool and its backtest, before expanding into volatility forecasting.

### A4.1 What changed
- **One rule, one place:** `optimization.sector_max: 0.25` in `config.yaml`; `src.optimization.rule_sector_bounds` turns it into (0, 25%) for every sector, and `src.backtest.strategy_constraints` (long-only, ≤ 10% per stock, the sector rule) is used by every optimized strategy (S3–S6) **and** by the tool. The old empty `sector_bounds` setting is removed.
- **Tool:** the user gives only the amount and the risk tolerance. The sector preferences (`--exclude`, `--max-sector`, `--min-sector`), the minimum-sector refill in the whole-share step, and their tests are removed. Requests are still checked (amount > 0, known risk level) and a rule that leaves room for < 100% is rejected.
- **Consistency test:** at three dates (2019-03-29, 2022-06-30 and the latest), the tool's target weights equal the weights the backtested S6 strategy holds from that date (difference < 1e-9).
- **Worked example:** `notebooks/phase5_walkthrough.py` writes `report/phase5_walkthrough.md`: $10,000, medium risk, as of 2026-08-31, every step from input to whole shares (γ, forecasts, Π, Ω-A, μ_BL, the binding limits, the KKT check, holdings, checks). The worked examples in config are now amount + risk only (A–E).
- **Toy tests:** the synthetic data has 2 sectors, where a 25% cap is infeasible; those tests use a 60% cap so the rule is still exercised.

### A4.2 How often the rule binds (correcting A4)
A4 said the rule "rarely binds", from one date (IT at 23.3%). Over the whole backtest, without the rule: S6 headline above 25% in one sector in 14 of 128 months (up to 29.9%); S5 elastic net 58 months (44.3%); S4 Markowitz γ = 5 74 months and γ = 2 109 months (40%); BL prior γ = 2 109 months (49.9%). In the walkthrough example (medium risk, Aug 2026) no sector binds; at high risk Consumer Discretionary is held at exactly 25%.

### A4.3 Results after re-running Phases 2–5 and the final design (2016–2026, 10 bps)
| Strategy | Sharpe before → after | Return a year before → after | Max drawdown (daily) before → after |
|---|---|---|---|
| BL prior only (γ = 5) | 0.963 → 0.964 | 14.6% → 14.5% | 27.8% → 27.8% |
| **S6 headline (elastic net, Ω-A, γ = 5)** | 0.876 → 0.872 | 13.8% → 13.8% | 31.5% → 31.5% |
| S6 elastic net, γ = 2 | 0.999 → 0.962 | 19.7% → 18.9% | 32.9% → 35.3% |
| S4 Markowitz γ = 5 | 0.876 → 0.906 | 15.5% → 15.9% | 30.6% → 29.4% |
| S4 Markowitz γ = 2 | 0.947 → 1.018 | 18.3% → 19.5% | 30.9% → 30.0% |
| S5 elastic net γ = 5 | 0.693 → 0.706 | 10.8% → 11.0% | 29.7% → 29.9% |
| Final design (D6) | 0.898 → 0.897 | 14.3% → 14.3% | 31.6% → 31.6% |

- S1 and S2 are unchanged (not optimized). The headline and the final design barely move; Markowitz improves (the rule removes some of its concentration); the high-risk BL portfolio loses some return. Monthly simulation from $10,000 (Dec 2015): low risk $34,450 → $34,700, medium $39,779 → $39,793, high $66,824 → $62,012.
- No paired Sharpe test changes its conclusion (all Holm-adjusted p stay at 0.82–1.0). Every Phase 2–5 table and figure in `report/` now includes the rule.

## Advisor feedback on the mid-term report (received 31 Oct 2026)

> "The next revision should make the mathematical conventions and statistical procedures more precise, particularly the interpretation of sector constraints and the scaling of forecast and covariance quantities." Major points: (1) the tangency formula subtracts r_f although μ was defined as an excess return, and the KKT interpretation needs the sector multipliers; (2) the link between the variance ratio of 19 and the 43% movement toward the views is under-defined; (3) the 28-comparison family and the bootstrap / lag settings are not fully specified; (4) whole-share allocations are not identical to target weights.

### A5.1 Fixes (for the final report; proofs in `report/proofs/proof_outlines.md`)
1. **Tangency (T3).** With μ the vector of *excess* returns, w_T = Σ⁻¹μ / (1ᵀΣ⁻¹μ), defined when 1ᵀΣ⁻¹μ > 0, with maximal Sharpe ratio √(μᵀΣ⁻¹μ). The form Σ⁻¹(μ − r_f 1) is only for total returns. The code (`tangency_closed_form`) takes total returns and r_f, so it agrees.
2. **KKT with sectors (T4).** Stationarity is μᵢ − γ(Σw)ᵢ = ν − λᵢ + ηᵢ + ρ_{k(i)}, where k(i) is stock i's sector and ρ_k ≥ 0 is the multiplier of Σ_{j∈k} wⱼ ≤ 0.25 (ρ_k = 0 unless the cap binds). Interior stocks share the marginal utility ν + ρ_k *within* a sector; ρ_k is the shadow price of sector k's cap.
3. **The 19 vs 43% link.** Definition: pull = ‖μ_BL − Π‖₂ / ‖Q − Π‖₂, and "19" = median over stocks of Ω_ii / (τΣ_ii). With P = I, μ_BL − Π = M(Q − Π), M = τΣ(τΣ + Ω)⁻¹. If Σ were diagonal, M_ii = 1/(1 + 19) ≈ 5%. Measured (128 months, median): the largest eigenvalue of Σ (the market factor) is 17× the average variance; 60% of ‖Q − Π‖² lies along that eigenvector, where μ moves 55% of the way; in the remaining directions it moves 23%; together the pull is 43%. The 43% is therefore driven by the common (market) part of the views, not by a stock-by-stock ratio.
4. **Test family and settings.** The 28 paired Sharpe tests = {elastic net, LightGBM, MLP} × {Ω-A, Ω-B, Ω-B-cal} × {S6 vs S5 of the same model, S6 vs S4, S6 vs S1} (27) + headline S6 vs BL prior only (1); Holm over these 28. Paired circular block bootstrap: block length 6 months (≈ T^{1/3}, T = 128), 10,000 resamples, seed 42, p-value from the recentred bootstrap distribution; blocks of 3 and 12 months and the Memmel-corrected Jobson–Korkie test as checks. Sharpe CI: Lo (2002) i.i.d. SE √((1 + SR²/2)/T) on monthly excess returns, annualized ×√12. Newey–West: Bartlett kernel, lag ⌊4(T/100)^{2/9}⌋ = 4.
5. **Whole shares.** The tool's *target* weights equal the backtested S6 weights; the whole-share holdings do not (largest per-stock gap 1.47 percentage points; 36 of 49 target stocks bought; $526 cash for $10,000). The report must say "target weights".
6. **Scaling.** Everything is monthly: μ, Π, Q are monthly excess returns; Σ = daily sample covariance × 21; Ω is a monthly variance; τ and δ are dimensionless. Annualization (×12 for means, ×√12 for volatility and Sharpe) is used only for reporting.
7. **Sector constraint.** S is the 11 × 51 matrix with S_{k,i} = 1 if stock i is in sector k; each stock is in exactly one sector, so (Sᵀρ)ᵢ = ρ_{k(i)}. Only upper bounds (0.25); lower bounds are not imposed (they would duplicate w ≥ 0).

## R2 Survivorship and universe-selection check (designed 31 Oct 2026, before any result)

The plan lists survivorship bias as a known limitation to test if time allows (Section 3): the 51 stocks are large companies *today*, so they are, in part, the winners of 2010–2026.

### R2.1 What can and cannot be tested
- A full correction needs historical index memberships including delisted firms (e.g. CRSP), which Yahoo Finance does not provide. That stays a stated limitation.
- What can be tested with our data: (a) how much the hand-picked 51 flatter the *level* of returns; (b) whether the *conclusions* (Black–Litterman cuts turnover; no reliable Sharpe difference) depend on which stocks were picked.

### R2.2 Design
- **Pool:** the 417 S&P 500 members with complete prices since January 2010 and a share count (from the 1,047-stock dataset built by `src/wide_universe.py`; candidate list = S&P 1500 members from Wikipedia, saved in `resources/sp1500_candidates.csv`). The pool is itself made of today's members, so it carries survivorship bias too; R2 measures sensitivity to the *choice* of stocks, not the full bias.
- **Universes, each with the original sector counts** (IT 6; Consumer Discretionary, Consumer Staples, Health Care, Financials, Industrials 5 each; the other five sectors 4 each = 51):
  1. the original 51 (rerun through this pipeline as a check that it reproduces the main results);
  2. **"2015 liquidity":** in each sector, the stocks with the highest average daily dollar volume (close × volume) in calendar 2015, i.e. chosen with information available at the start of the backtest;
  3. **20 random universes** (seeds 0–19), drawn uniformly within each sector.
- **Pipeline (unchanged from the main project):** the 13 base features, elastic net with the Phase 3 walk-forward and settings, retrained on each universe; strategies S1 (1/N), S5 (elastic net, γ = 5), S6 (Black–Litterman, elastic net, Ω-A, γ = 5, τ = 0.05) and BL prior only; 10% stock cap, 25% sector rule, 10 bps, Dec 2015 – Jul 2026.
- **Level comparison:** 1/N on the original 51 vs 1/N on all 417 pool stocks vs SPY (an index fund, so free of selection after the fact).
- **Reported:** per universe, annual return and Sharpe of each strategy, turnover of S5 and S6, and the differences S6 − S5 and S6 − prior; across the 20 random universes: median, range, and how often S6 trades less than S5 and beats the prior.
- **Reading rule:** the conclusions are robust if Black–Litterman cuts turnover in (almost) every universe and the S6 − prior Sharpe difference is centred near zero; a large gap between the original 51 and the random/2015 universes would signal that the stock choice drives the results.

### R2.3 Results (`report/tables/r2_universes.csv`, `r2_summary.csv`, `r2_levels.csv`)
- **Check:** the original 51 rerun through this pipeline reproduces the main results exactly (S6 Sharpe 0.872, prior 0.964, turnover 72% → 30%).
- **Black–Litterman cuts turnover in every universe:** 20 of 20 random universes (median S5 65% → S6 25% a month; range of the cut 10–76 points) and the 2015-liquidity universe (50% → 26%).
- **The views do not beat the prior:** S6 − prior Sharpe has median −0.06 (range −0.16 to +0.05); S6 beats the prior in 5 of 20 random universes; 2015-liquidity −0.02. S6 beats raw-forecast S5 in 14 of 20 (median +0.11).
- **Levels:** 1/N earns 15.8% a year on the original 51, the same as the median random universe (15.8%; 10 of 20 random universes earn more), 16.5% on all 417 pool stocks, and 15.0% for SPY. So for equal weighting, the hand-picked 51 do not flatter returns relative to other current S&P 500 members; the ~1-point gap of all these equal-weight portfolios over SPY is consistent with survivorship (and with equal weighting tilting toward smaller stocks), and cannot be separated without delisted firms.
- **But the optimized strategies do look better on the original 51** (`r2_rank.csv`; random universes above it, of 20): Sharpe S6 0.87 vs random median 0.75 (1 above), BL prior 0.96 vs 0.82 (1 above), 1/N 0.96 vs 0.88 (4 above); return S6 13.8% vs 12.3% (4 above), prior 14.5% vs 12.6% (2 above). The 2015-liquidity universe, chosen with 2015 information only, is just as high for S6 and the prior (Sharpe 0.90 / 0.92, 1 above each), so the likely cause is that the 51 are large, liquid, lower-volatility stocks, which a mean–variance portfolio favours, rather than hindsight. With 20 draws this cannot be shown beyond doubt.
- **Reading (qualified, A6):** the *relative* conclusions (BL cuts turnover; the views do not beat the prior) hold in every universe tested. The *levels* do depend on the stocks: Sharpe ratios of the optimized strategies on the original 51 are near the top of the random range, so they should be read as results for large liquid stocks, not as typical for the S&P 500. All 22 universes are drawn from today's members (survivors), so none of this measures the full survivorship bias, which stays a stated limitation.

## A6 Advisor feedback on the weekly report (7 Nov 2026)

"Clear progress in proof outlines, numerical checks, and alternative-universe experiments, with well-defined priorities. Qualify the conclusion that stock selection does not inflate results, and provide numerical evidence for the claimed volatility-model improvement. Distinguish completed checks from proofs still being written."

### A6.1 What changed
1. **Stock selection, qualified** (R2.3): only the equal-weight return level is not flattered. The optimized strategies' Sharpe ratios on the original 51 beat 19 of 20 random universes; an ex-ante 2015-liquidity pick is just as high, which points to large liquid stocks rather than hindsight. Relative conclusions hold in all universes; levels do not generalize. New table `report/tables/r2_rank.csv` (`rank_among_random` in `notebooks/universe_robustness.py`, computed from the saved results, no rerun).
2. **Volatility model, with numbers** (D6.3): MSE −7% vs HAR and −22% vs trailing volatility, Diebold–Mariano p < 0.02 in both periods, portfolio risk overstated by ~3% instead of ~17%; and stated plainly that the portfolio does not improve (Sharpe 0.91 vs 0.96, p 0.26; turnover doubles).
3. **Checks vs proofs** (`report/proofs/proof_outlines.md`, Status table): for each of T1–T7, whether the statement is fixed, the outline written, the numerical check passing, and the proof written. All checks pass; no proof is written yet.

## D7 Volatility model approved; the tool runs the final design (30 Nov 2026)

The advisor approved the volatility model (D6), so the recommendation tool now runs the final design.

### D7.1 What changed
- `config.yaml`: `recommend.model: final_design` (`headline` keeps the Phase 4 S6 available).
- `src/recommend.py`: `tool_design(cfg)` reads the design; `forecasts_up_to` runs every view model with the Phase 3 walk-forward up to t and averages them, and, for the final design, the risk model's volatility forecasts on data up to t; it now returns (forecasts, ensemble_var, vol). `recommend` passes `vol_forecasts` to `bl_inputs`, so Σ = D·R·D.
- Tests: `test_tool_target_equals_backtest_weights` runs for both designs at three dates (difference 0 to 1e-9); `test_forecasts_match_phase3` also checks the volatility forecasts; the no-look-ahead test now covers the volatility forecasts too.
- Rerun: `phase5_walkthrough` (text now describes D·R·D and the averaged views; PDF rebuilt), `phase5_examples`, `phase5_simulation`.

### D7.2 Results (as of 31 Aug 2026; `report/tables/phase5_*.csv`)
- Walkthrough ($10,000, medium): 49 stocks in the target, none at the 10% cap, no sector at 25% (largest IT 21.9%); pull ‖μ_BL − Π‖ / ‖Q − Π‖ = 26%; 35 stocks held, $471.86 cash; expected volatility 9.2% a year (headline: 10.2%).
- Following the tool every month from Dec 2015, $10,000 grows to $35.5k / $40.9k / $66.0k for low / medium / high risk (headline: $34.7k / $39.8k / $62.0k; SPY $44.6k). This is the same evaluation as D6.3, so the same caveat applies: D6 was chosen after seeing results.
