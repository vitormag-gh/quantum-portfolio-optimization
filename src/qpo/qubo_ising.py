"""S3 — Exact QUBO and Ising encoding of the S2 cash-aware ETF objective.

S2 convention: x[i]=1 means ETF i receives exactly 1/N of portfolio capital.
Cash is 1-sum(x)/N. No cardinality or budget penalty is needed.

The *optimization-relevant* S2 objective, in monthly units, is:
    C(x) = -(mu-rf)@x/N + lam*x.T@Sigma@x/N**2
           + tau*sum(abs(x-previous))/N.

This module deliberately retains the constant from the turnover linearization,
so both encoded energies agree with S2 C(x) exactly (within FP precision).
The omitted -rf constant from the full financial utility is harmless for the
argmin and is also omitted here, consistently with S2.

Ising convention: Z_i |x_i> = (1-2*x_i) |x_i>. Thus x_i=(I-Z_i)/2.
Hamiltonian: H = offset*I + sum_i h[i]*Z_i + sum_{i<j} J[i,j]*Z_i*Z_j.

Qiskit convention: ticker index i maps to *qubit i*. Qiskit printed/count
bitstrings have qubit 0 at the right. Reverse a displayed bitstring to obtain
human-facing holdings in S1 ETF/ticker order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .portfolio_model import (
    FinancialSnapshot,
    enumerate_states,
    portfolio_statistics,
    validate_states,
)

if TYPE_CHECKING:
    from qiskit.quantum_info import SparsePauliOp


@dataclass(frozen=True)
class QUBOModel:
    """Symmetric matrix convention C(x)=x.T Q x + constant.

    A QUBO polynomial written with each i<j term *once* has pair coefficient
    2*Q[i,j]. The diagonal includes any x_i^2 terms, since x_i^2=x_i.
    """
    matrix: np.ndarray
    constant: float
    tickers: tuple[str, ...]

    def __post_init__(self) -> None:
        q = np.asarray(self.matrix, dtype=float)
        if q.ndim != 2 or q.shape[0] != q.shape[1] or q.shape[0] != len(self.tickers):
            raise ValueError("Q must be an N-by-N matrix in S1 ticker order")
        if not np.isfinite(q).all() or not np.isfinite(self.constant):
            raise ValueError("Q and constant must be finite")
        if not np.allclose(q, q.T, atol=1e-12, rtol=0):
            raise ValueError("Q must be symmetric")
        object.__setattr__(self, "matrix", q.copy())
        object.__setattr__(self, "constant", float(self.constant))

    @property
    def n(self) -> int:
        return len(self.tickers)

    @property
    def pair_coefficients(self) -> np.ndarray:
        """Upper-triangular coefficients of x_i*x_j, i<j, each counted once."""
        return np.triu(2 * self.matrix, k=1)


@dataclass(frozen=True)
class IsingModel:
    """H = offset I + sum h_i Z_i + sum_{i<j} J_ij Z_i Z_j.

    `couplings` is stored as symmetric with zero diagonal. Each undirected
    interaction must be counted only once when calculating energy.
    """
    offset: float
    fields: np.ndarray
    couplings: np.ndarray
    tickers: tuple[str, ...]

    def __post_init__(self) -> None:
        h = np.asarray(self.fields, dtype=float)
        j = np.asarray(self.couplings, dtype=float)
        n = len(self.tickers)
        if h.shape != (n,) or j.shape != (n, n):
            raise ValueError("Ising fields/couplings do not match ticker count")
        if not np.isfinite(self.offset) or not np.isfinite(h).all() or not np.isfinite(j).all():
            raise ValueError("Ising coefficients must all be finite")
        if not np.allclose(j, j.T, atol=1e-12, rtol=0):
            raise ValueError("Ising couplings must be symmetric")
        if not np.allclose(np.diag(j), 0, atol=1e-14, rtol=0):
            raise ValueError("Ising couplings must have zero diagonal")
        object.__setattr__(self, "offset", float(self.offset))
        object.__setattr__(self, "fields", h.copy())
        object.__setattr__(self, "couplings", j.copy())

    @property
    def n(self) -> int:
        return len(self.tickers)

    def count_zz_pairs(self, *, tolerance: float = 1e-12) -> int:
        """Logical nonzero ZZ terms, not hardware native two-qubit gate count."""
        return int(np.count_nonzero(abs(np.triu(self.couplings, 1)) > tolerance))


def build_qubo(snapshot: FinancialSnapshot, previous: np.ndarray, *,
               risk_aversion: float, trading_cost_rate: float) -> QUBOModel:
    """Build symmetric Q and *full* turnover constant for the S2 objective.

    |x_i - prev_i| = prev_i + (1-2*prev_i)*x_i, prev_i in {0,1}.
    Q = lam*Sigma/N**2 + diag(-(mu-rf)/N + tau*(1-2*prev)/N).
    constant = tau*sum(prev)/N.
    """
    if not np.isfinite(risk_aversion) or risk_aversion < 0:
        raise ValueError("Risk aversion must be finite and nonnegative")
    if not np.isfinite(trading_cost_rate) or trading_cost_rate < 0:
        raise ValueError("Trading cost must be finite and nonnegative")
    p = validate_states(previous, snapshot.n)
    if len(p) != 1:
        raise ValueError("Previous holdings must represent one portfolio")
    p = p[0].astype(float)
    n = snapshot.n
    linear = -(snapshot.mu - snapshot.rf) / n + trading_cost_rate * (1.0 - 2.0 * p) / n
    q = (risk_aversion / n**2) * snapshot.sigma + np.diag(linear)
    constant = trading_cost_rate * float(p.sum()) / n
    return QUBOModel(q, constant, snapshot.tickers)


def qubo_energies(model: QUBOModel, states: np.ndarray) -> np.ndarray:
    """Energies for binary states; output is one float per state."""
    x = validate_states(states, model.n).astype(float)
    return np.einsum("bi,ij,bj->b", x, model.matrix, x, optimize=True) + model.constant


def qubo_to_ising(qubo: QUBOModel) -> IsingModel:
    """Exact mapping x_i=(1-Z_i)/2 for symmetric QUBO convention.

    Offset: c + (tr(Q) + sum(Q))/4
    h_i: -sum_j Q_ij/2
    J_ij: Q_ij/2, for i!=j
    """
    q = qubo.matrix
    offset = qubo.constant + (np.trace(q) + np.sum(q)) / 4.0
    fields = -q.sum(axis=1) / 2.0
    couplings = q.copy() / 2.0
    np.fill_diagonal(couplings, 0.0)
    return IsingModel(offset, fields, couplings, qubo.tickers)


def ising_energies(model: IsingModel, states: np.ndarray) -> np.ndarray:
    """Evaluate Ising H on computational-basis portfolios (not QAOA states)."""
    x = validate_states(states, model.n).astype(float)
    z = 1.0 - 2.0 * x
    # couplings stored twice: 1/2 * z.T J z = sum_{i<j} J_ij z_i z_j.
    return (model.offset + z @ model.fields
            + 0.5 * np.einsum("bi,ij,bj->b", z, model.couplings, z, optimize=True))


def qiskit_counts_key_to_ticker_bits(qiskit_key: str, n: int) -> str:
    """Reverse a Qiskit display/counts key to S1 left-to-right ticker order.

    Only applies to a single measured n-qubit classical register with c_i=q_i.
    Other measurement mappings must be handled explicitly by the caller.
    """
    bits = qiskit_key.replace(" ", "")
    if len(bits) != n or set(bits) - {"0", "1"}:
        raise ValueError(f"Expected {n} bits from one classical register")
    return bits[::-1]


def to_qiskit_sparse_pauli_op(model: IsingModel, *, include_identity: bool = True,
                               tolerance: float = 1e-15) -> "SparsePauliOp":
    """Export Pauli Hamiltonian to Qiskit, when Qiskit is installed.

    Including offset gives *exact* equality to S2 objective. Omitting it
    changes energies by a constant and is fine for phase-separated QAOA gates.
    A Qiskit Pauli string prints qubit (n-1) ... qubit 0, hence reversed order.
    """
    try:
        from qiskit.quantum_info import SparsePauliOp
    except ImportError as exc:
        raise ImportError("Qiskit is optional for S3; install qiskit to export SparsePauliOp") from exc
    n = model.n
    terms: list[tuple[str, float]] = []
    if include_identity:
        terms.append(("I" * n, model.offset))
    for i, val in enumerate(model.fields):
        if abs(val) > tolerance:
            p = ["I"] * n
            p[n-1-i] = "Z"
            terms.append(("".join(p), float(val)))
    for i in range(n):
        for j in range(i+1, n):
            val = model.couplings[i,j]
            if abs(val) > tolerance:
                p = ["I"] * n
                p[n-1-i] = "Z"
                p[n-1-j] = "Z"
                terms.append(("".join(p), float(val)))
    if not terms:
        terms.append(("I" * n, 0.0))
    return SparsePauliOp.from_list(terms).simplify(atol=tolerance)


def validate_all_basis_energies(snapshot: FinancialSnapshot, previous: np.ndarray, *,
                                risk_aversion: float, trading_cost_rate: float,
                                tolerance: float = 1e-11) -> dict:
    """Exhaustively verify S2, QUBO and Ising for N<=20 decision bits.

    This verifies all *computational-basis* energies, NOT the continuous QAOA
    gamma/beta parameter landscape. S4 handles exact classical optima formally.
    """
    states = enumerate_states(snapshot.n)
    financial = portfolio_statistics(snapshot, states, previous,
                                     risk_aversion=risk_aversion,
                                     trading_cost_rate=trading_cost_rate)["objective"].to_numpy()
    qubo = build_qubo(snapshot, previous, risk_aversion=risk_aversion,
                      trading_cost_rate=trading_cost_rate)
    ising = qubo_to_ising(qubo)
    q_vals = qubo_energies(qubo, states)
    h_vals = ising_energies(ising, states)
    max_s2_q = float(np.max(np.abs(financial - q_vals)))
    max_s2_h = float(np.max(np.abs(financial - h_vals)))
    max_q_h = float(np.max(np.abs(q_vals - h_vals)))
    if max(max_s2_q, max_s2_h, max_q_h) > tolerance:
        raise AssertionError("Energy mismatch: "
                             f"S2/QUBO={max_s2_q:.3g}, S2/Ising={max_s2_h:.3g}")
    best_s2 = np.isclose(financial, financial.min(), atol=tolerance, rtol=0)
    best_q = np.isclose(q_vals, q_vals.min(), atol=tolerance, rtol=0)
    best_h = np.isclose(h_vals, h_vals.min(), atol=tolerance, rtol=0)
    if not (np.array_equal(best_s2, best_q) and np.array_equal(best_s2, best_h)):
        raise AssertionError("Mismatch between optimal bitstring sets (including ties)")
    return {
        "num_assets": snapshot.n,
        "num_states_checked": len(states),
        "num_logical_zz_pairs": ising.count_zz_pairs(),
        "max_abs_s2_qubo": max_s2_q,
        "max_abs_s2_ising": max_s2_h,
        "max_abs_qubo_ising": max_q_h,
        "minimum_objective": float(financial.min()),
        "num_tied_optima": int(best_s2.sum()),
        "optimal_ticker_bitstrings": ["".join(map(str,s)) for s in states[best_s2]],
    }
