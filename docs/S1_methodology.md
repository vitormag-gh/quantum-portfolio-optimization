# S1 — Financial data methodology and validation protocol

**Status:** code implemented; source collection pending execution with network access.

## Scope

- **Core U8:** SPY, IWM, VEA, VWO, IEF, LQD, TIP, VNQ.
- **Extended U10:** U8 + QQQ, EFA (simulation-only option).
- **Extended U12:** U10 + GLD, HYG (simulation-only option).
- **Archive:** Jan 2005–Dec 2025, actual available ETF history only. Download
  adjusted prices from Dec 2004 onward so Jan 2005 returns, when applicable,
  have a prior month-end denominator.
- **Primary 60-month rolling evaluation:** target Jan 2012–Dec 2025; actual
  first valid date depends on latest-incepted ETF and complete return history.
- **No index proxies** in the default pipeline. A 2008 proxy exercise must be
  maintained separately with documented provenance and period-specific data.

## Source conventions

1. Yahoo Finance accessed via `yfinance.download(..., auto_adjust=True)`:
   daily split/dividend-adjusted close. Resample to last actual adjusted close
   observed within each calendar month. Compute simple monthly returns with
   `pct_change(fill_method=None)`. The adjusted close is a practical total-return
   *proxy*, subject to vendor corrections, distribution adjustment conventions,
   errors, and possible licensing restrictions.
2. FRED **GS3M**: annualized investment-basis monthly-average market yield on
   US Treasury securities at 3-month constant maturity. This is not a directly
   traded 1-month risk-free total-return index. For a decision at end of month t,
   use the previous calendar month's GS3M observation (t-1): conservative
   publication lag. Convert annual yield `y` as `(1+y/100)^(1/12)-1` for the
   estimated 1-month cash return; document as approximation. A rigorous cash
   P&L study could replace this with historically investable T-bill returns.
3. **UTC vendor download provenance:** file SHA-256, tool version, data-range
   metadata and raw observations are archived. Vendor data are not guaranteed
   point-in-time data as originally disseminated.

## Timing and information sets

At close of month t:

- Use the 60 *consecutive* observed ETF monthly returns **through t**, never
  the t+1 realized return.
- Use the known risk-free proxy based on GS3M month t-1; do not use same-month
  GS3M when it might be published only after t.
- Compute `mu_t = mean(r_{t-59:t})` and unbiased covariance `Sigma_t` with
  59 degrees of freedom.
- `next_month_returns[t] = r_{t+1}` is exported in a separate
  `*_forward_returns_EVAL_ONLY.csv` (not included in model input NPZ), **only for ex-post
  validation**. It is forbidden as an input to an optimizer or parameter tuner.
- Include 2025-12 as a decision date with unavailable 2026-01 realized returns
  marked NaN; for 2012–2025 backtest results use only dates with t+1 outcomes.
- If experimental dates are selected for scarce QPU runs, publish a pre-declared
  rule or manifest before examining their quantum outcomes.

## Missing-history policy

Never forward-fill unobserved ETF returns. Do not impute pre-inception ETF
prices. Every core/extended snapshot is available only when **all** tickers
in that universe have 60 consecutive nonmissing monthly returns. Report each
ETF's first price month, first return month and last price month. Raise an
error for missing *interior* price months (requires inspection).

## Financial allocation reminder (S2)

For universe with N ETF binary selections `x_i`, define ETF weights `x_i/N`
and cash `1 - sum(x_i)/N`. All-zero selection is 100% cash. Under U8, weight
block is 12.5%; U10 is 10%; U12 is 8.333...%. Since feasible portfolios
and allocation granularity differ, these nested universes are not a clean
single-factor quantum-size scaling comparison. Results must discuss this.

## Acceptance checks

- [ ] Download real source data and inspect first/last available month per ETF.
- [ ] Archive raw source CSVs and SHA-256 manifest.
- [ ] Verify no interstitial missing ETF months or future prices in estimates.
- [ ] Verify GS3M is lagged one month at each rebalancing date.
- [ ] Verify all U8/U10/U12 windows contain exactly 60 observations.
- [ ] Verify first valid estimate and 2012 start expectation against real data.
- [ ] Confirm monthly mu, covariance symmetry and positive semidefiniteness.
- [ ] Label all-cash, ETF weight increments, and cash yield conventions clearly.
- [ ] Keep direct-observed ETF archive separate from any 2008 index proxies.
- [ ] Run `pytest -q` before committing and document source vintages.

## Upstream source links

- Yahoo Finance / yfinance API: https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html
- FRED GS3M: https://fred.stlouisfed.org/series/GS3M
