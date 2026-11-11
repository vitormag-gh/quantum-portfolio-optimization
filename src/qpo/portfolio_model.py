"""S2 — Cash-aware discrete Markowitz model with ETF trading costs.

For N assets, each x_i in {0,1} represents a fixed 1/N ETF allocation.
Cash = 1 - sum(x)/N, so every binary portfolio is feasible and fully funded.

At a decision month t, all inputs (mu, sigma, rf) are estimates available at t.
No forward t+1 returns are read by this module.

Objective (monthly units; lower is better):
    C(x) = -(mu - rf 1)@x/N + lam*x@Sigma@x/N**2
           + tau*sum(abs(x - previous_x))/N

This omits the constant -rf from -E[Rp], which does not change the minimizer.
The term tau measures one-way cost on each dollar of ETF notional bought or sold.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FinancialSnapshot:
    universe: str
    decision_date: str
    tickers: tuple[str, ...]
    mu: np.ndarray
    sigma: np.ndarray
    rf: float

    def __post_init__(self) -> None:
        n = len(self.tickers)
        if n < 1 or len(set(self.tickers)) != n:
            raise ValueError("Tickers must be a nonempty unique list")
        mu, sigma = np.asarray(self.mu, dtype=float), np.asarray(self.sigma, dtype=float)
        if mu.shape != (n,) or sigma.shape != (n, n):
            raise ValueError(f"Invalid inputs: mu must be ({n},), sigma must be ({n},{n})")
        if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or not np.isfinite(self.rf):
            raise ValueError("Financial inputs must all be finite")
        if self.rf <= -1:
            raise ValueError("Invalid monthly cash return <= -100%")
        if not np.allclose(sigma, sigma.T, rtol=0, atol=1e-10):
            raise ValueError("Covariance matrix must be symmetric")
        if np.linalg.eigvalsh(sigma).min() < -1e-10:
            raise ValueError("Covariance matrix must be positive semidefinite")
        if sigma.diagonal().min() < -1e-10:
            raise ValueError("Covariance diagonal contains invalid negative variance")
        object.__setattr__(self, "mu", mu.copy())
        object.__setattr__(self, "sigma", sigma.copy())
        object.__setattr__(self, "rf", float(self.rf))

    @property
    def n(self) -> int:
        return len(self.tickers)


def read_s1_snapshot(npz_file: str | Path, *, decision_date: str | None = None,
                     expected_universe: str | None = None) -> FinancialSnapshot:
    """Read only S1 mu/sigma/rf and portfolio metadata; never reads forward returns.

    Files here are the user's *own trusted* S1 generated outputs. `allow_pickle`
    is necessary for some earlier S1 file versions that saved dates as object
    arrays. Never use this reader on NPZs from unknown third parties.
    """
    npz_file = Path(npz_file)
    if not npz_file.is_file():
        raise FileNotFoundError(f"S1 rolling inputs missing: {npz_file}. Run S1 first.")
    with np.load(npz_file, allow_pickle=True) as pack:
        required = {"dates", "mu", "sigma", "rf", "tickers"}
        missing = required.difference(pack.files)
        if missing:
            raise ValueError(f"{npz_file.name} lacks required arrays: {sorted(missing)}")
        dates = pd.to_datetime(pack["dates"], errors="raise")
        mu = np.asarray(pack["mu"], dtype=float)
        sigma = np.asarray(pack["sigma"], dtype=float)
        rf = np.asarray(pack["rf"], dtype=float)
        tickers = tuple(str(t) for t in pack["tickers"])
        universe = str(pack["universe"].item()) if "universe" in pack.files else npz_file.name.split("_")[0]
    if expected_universe is not None and universe != expected_universe:
        raise ValueError(f"Expected {expected_universe}, found {universe} in S1 file")
    if mu.shape != (len(dates), len(tickers)):
        raise ValueError("S1 mu shape mismatches dates/tickers")
    if sigma.shape != (len(dates), len(tickers), len(tickers)):
        raise ValueError("S1 covariance shape mismatches dates/tickers")
    if rf.shape != (len(dates),):
        raise ValueError("S1 risk-free shape mismatches dates")
    if len(dates) == 0 or pd.Index(dates).has_duplicates or not pd.Index(dates).is_monotonic_increasing:
        raise ValueError("S1 dates must be nonempty, sorted, unique")
    if decision_date is None:
        idx = len(dates) - 1
    else:
        wanted = pd.Timestamp(decision_date).normalize()
        match = np.flatnonzero(pd.DatetimeIndex(dates).normalize() == wanted)
        if len(match) != 1:
            raise ValueError(f"Date {wanted.date()} is not a valid S1 decision date in {npz_file.name}. "
                             f"Available: {dates[0].date()} to {dates[-1].date()}")
        idx = int(match[0])
    return FinancialSnapshot(universe, dates[idx].strftime("%Y-%m-%d"),
                             tickers, mu[idx], sigma[idx], float(rf[idx]))


def validate_states(states: np.ndarray, n: int) -> np.ndarray:
    """Accept one state (n,) or many states (m,n); return a 2D int8 array."""
    a = np.asarray(states)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != n or not np.isin(a, (0, 1)).all():
        raise ValueError(f"Each state must be {n} binary 0/1 decisions in S1 ticker order")
    return a.astype(np.int8, copy=True)


def parse_holdings(bits: str, n: int) -> np.ndarray:
    """Human-facing left-to-right order matches `tickers` (NOT Qiskit bit order)."""
    if len(bits) != n or set(bits).difference({"0", "1"}):
        raise ValueError(f"Provide exactly {n} zero/one digits in S1 ticker order")
    return np.fromiter((int(c) for c in bits), dtype=np.int8)


def enumerate_states(n: int) -> np.ndarray:
    if n < 1 or n > 20:
        raise ValueError("Enumeration restricted to 1..20 decision bits")
    return np.asarray(list(product((0, 1), repeat=n)), dtype=np.int8)


def portfolio_statistics(snapshot: FinancialSnapshot, states: np.ndarray,
                         previous: np.ndarray, *, risk_aversion: float,
                         trading_cost_rate: float) -> pd.DataFrame:
    """Evaluate portfolio *candidates*, not solve the optimization problem.

    `traded_notional` is the sum of absolute changes of ETF weights (buys +
    sells), not half-turnover. Costs are charged per dollar traded, including
    ETF liquidation when moving into cash. Cash itself has no trading cost.

    `objective` omits constant -rf; `objective_full` includes it. For all
    portfolios at the same t, argmin(objective)==argmin(objective_full).
    """
    if not np.isfinite(risk_aversion) or risk_aversion < 0:
        raise ValueError("Risk aversion lambda must be finite and nonnegative")
    if not np.isfinite(trading_cost_rate) or trading_cost_rate < 0:
        raise ValueError("Trading-cost rate tau must be finite and nonnegative")
    n = snapshot.n
    x = validate_states(states, n)
    prev = validate_states(previous, n)
    if prev.shape[0] != 1:
        raise ValueError("Previous holdings must be one binary portfolio")
    prev = prev[0]
    w = x.astype(float) / n
    cash = 1.0 - w.sum(axis=1)
    assert np.allclose(w.sum(axis=1) + cash, 1.0, atol=1e-12)
    prev_w = prev.astype(float) / n
    dw = w - prev_w
    buys = np.maximum(dw, 0.0).sum(axis=1)
    sells = np.maximum(-dw, 0.0).sum(axis=1)
    turnover = buys + sells
    trading_cost = trading_cost_rate * turnover
    expected_excess_return = w @ (snapshot.mu - snapshot.rf)
    expected_return = snapshot.rf + expected_excess_return
    variance = np.einsum("bi,ij,bj->b", w, snapshot.sigma, w, optimize=True)
    if variance.min() < -1e-10:
        raise ArithmeticError("Calculated negative portfolio variance")
    variance = np.maximum(variance, 0)
    objective = -expected_excess_return + risk_aversion * variance + trading_cost
    frame = pd.DataFrame({
        "bitstring": ["".join(map(str, row)) for row in x],
        "etf_count": x.sum(axis=1),
        "etf_weight_total": w.sum(axis=1),
        "cash_weight": cash,
        "expected_return_monthly": expected_return,
        "expected_excess_return_monthly": expected_excess_return,
        "variance_monthly": variance,
        "volatility_monthly": np.sqrt(variance),
        "buys_notional": buys,
        "sells_notional": sells,
        "traded_notional": turnover,
        "trading_cost_monthly": trading_cost,
        "expected_net_return_monthly": expected_return - trading_cost,
        "objective": objective,
        "objective_full": objective - snapshot.rf,
    })
    return frame


def exact_cost_by_algebra(snapshot: FinancialSnapshot, state: np.ndarray,
                          previous: np.ndarray, risk_aversion: float,
                          trading_cost_rate: float) -> float:
    """Independent, scalar check of the mathematical S2 objective for tests/S3."""
    x = validate_states(state, snapshot.n)[0].astype(float)
    p = validate_states(previous, snapshot.n)[0].astype(float)
    n = snapshot.n
    return float(-(snapshot.mu - snapshot.rf).dot(x)/n
                 + risk_aversion*x.dot(snapshot.sigma @ x)/n**2
                 + trading_cost_rate*np.abs(x - p).sum()/n)
