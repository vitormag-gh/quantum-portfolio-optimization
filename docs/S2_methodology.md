# QPO S2 — Cash-aware Markowitz portfolio objective

**Status:** Implemented and unit-tested against synthetic fixtures. Actual research results require the user's verified S1 `.npz` data. **S1 financial specification remains v1.4.**

## 1. Research objective and policy

Let `N=8` for the principal experiment (optional `N=10,12` uses the same code), with ETFs in **exact S1 ticker order**. A binary vector `x` encodes the ETF allocation:

$$
w_i = \frac{x_i}{N}, \qquad
w_{\mathrm{cash}} = 1 - \frac{1}{N}\sum_{i=1}^N x_i,
\qquad x_i\in\{0,1\}.
$$

Cash + ETFs always sum to one. A portfolio with no ETFs earns the assumed monthly cash proxy rate `rf`. This discrete policy has **fixed 1/N allocations**, not continuously optimized Markowitz weights. Long-only, no borrowing/short positions. **All** `2^N` binary states are feasible.

## 2. Monthly return and risk

The S1 rolling file for a decision month `t` contains `mu_t`, `Sigma_t`, and `rf_t` estimated using information **through** `t` only. The approximate next-month risk-free rate is assumed known from S1's lagged GS3M series.

$$
E[R_p] = r_f + \frac{1}{N}(\mu-r_f\mathbf{1})^\top x
$$

$$
\operatorname{Var}(R_p) = \frac{1}{N^2}x^\top\Sigma x,
\qquad \sigma_p = \sqrt{\operatorname{Var}(R_p)}.
$$

Expected return and risk use a **single monthly horizon**. The risk-free proxy is deterministic in the objective; no cash covariance is modeled.

## 3. Transaction-cost conventions

The reference previous portfolio `x_prev` must be in the **same ETF block encoding**. Every asset transition `0→1` buys `1/N` of capital; `1→0` sells `1/N`. Holding `0→0` or `1→1` incurs no ETF trade.

$$
T(x;x^{prev}) = \frac{1}{N}\sum_i |x_i-x_i^{prev}|.
$$

`T` is **total absolute ETF traded notional** per unit of portfolio capital: buys plus sells. It is not the one-half sum convention sometimes called turnover. A swap with one buy and one sell at 12.5% each has `T=25%` of notional traded. The per-dollar ETF trade cost rate `tau` applies to both buys and sells: cost `tau*T`. Cash reallocations carry no separate cost, because they settle ETF trades.

This cost model ignores bid–ask variability, market impact, taxes, futures, fund-specific liquidity, and drifted portfolio weights prior to rebalancing. It is a simplified illustrative constraint.

## 4. Objective

$$
\boxed{
C(x) = -\frac{1}{N}(\mu-r_f\mathbf 1)^\top x
+\frac{\lambda}{N^2} x^\top\Sigma x
+\frac{\tau}{N}\sum_i |x_i-x_i^{prev}|
}
$$

Minimization is equivalent to minimizing `-expected_total_return + lambda*variance + cost`, because `-rf` is a constant across all states at one decision date. For S2 CSVs:

- `objective` is the constant-free formula above; **lower is better**.
- `objective_full = objective - rf` is the full `-E[Rp]+lambda*variance+cost` value.
- `expected_net_return_monthly = expected_return_monthly - trading_cost_monthly`.
- `cash_weight`, `buys_notional`, `sells_notional`, and `traded_notional` are reported separately for financial interpretation.

**Parameter interpretation:** `lambda>=0` is a dimensionless study risk aversion coefficient under this monthly scaling, not calibrated client preferences; `tau>=0` is the fraction of each dollar traded paid in costs. `tau=.001` means 10 basis points per dollar bought or sold, not 10 basis points of the total portfolio automatically. Values must be specified before QPU tests, rather than retrofitted to obtain interesting outcomes.

## 5. Boundary checks

- All-cash state from an all-cash previous portfolio: `E[Rp]=rf`, zero variance, no trades, `C(x)=0`.
- All-cash target from an invested prior portfolio: `E[Rp]=rf`, zero variance, **positive liquidation costs**.
- Fully invested target: no cash, nonzero variance based on ETFs and their covariances.
- Each state has weights adding to 1; return/risk/cost and objective are finite.
- Numerical objective agrees with an independently written scalar expression for **all 256 U8 states** in the synthetic unit tests.

## 6. Scope and scientific interpretation

S2 **evaluates** the cost and financial statistics of feasible candidate portfolios. It does **not** find the optimum and does not execute quantum algorithms. S3 converts exactly this expression to QUBO and Ising and verifies all state energies; S4 will implement exact classical solution and heuristics. Note that all 256 portfolio costs can be exhaustively enumerated, while the continuous quantum-angle landscape cannot.

The default starting holdings `10101010` (in U8 ticker order) are a **declared illustrative previous portfolio**, not historically observed holdings. A realistic out-of-sample rebalancing strategy in S7 must track actual previous holdings and portfolio drift over time, or explicitly adopt frictionless block resets. S2's results should not be described as an actual trading backtest.

## 7. Run

```bash
python scripts/run_s2.py --universe U8
# A predeclared decision date and starting holdings:
python scripts/run_s2.py --universe U8 --date 2020-02-29 --previous 10101010
# Larger optional universes:
python scripts/run_s2.py --universe U10 --previous 1010101010
```

The script uses **only local `data/processed/{U8,U10,U12}_rolling_inputs.npz`**, never the `*_forward_returns_EVAL_ONLY.csv` files. It writes one row per state and scenario to `results/S2/{universe}_{date}_portfolio_costs.csv` and records a `*_scenario_manifest.json` with the exact source SHA-256, ticker/bitstring order, scenario parameters, modeling assumptions and run metadata. All sample outputs must be generated from the user's actual S1 files; the distributed source package has **no invented financial observations**.

Only load trusted locally generated `.npz` archives: legacy S1 versions require NumPy `allow_pickle=True` for object-dtype dates. New S1 outputs should be written with plain string or datetime arrays where possible.
