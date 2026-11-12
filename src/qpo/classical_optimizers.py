"""S4 — Auditable exact, simulated-annealing, and random QUBO portfolio solvers.

All solvers minimize the same *S3* QUBO energy, in monthly financial units:
    C(x) = x.T @ Q @ x + constant,  x in {0,1}^N.

Under Option C every binary portfolio is feasible (unselected capital remains
in risk-free cash). No cardinality penalty, normalization of portfolio weights
by selected count, or access to S1 forward returns is used here.

- Exact enumeration provides ground truth, including all tied minimizers.
- Simulated annealing uses Metropolis single-bit flips; temperatures are based
  only on QUBO coefficients, never tuned using the oracle's optimum.
- Uniform random search provides a matched proposed-candidate budget control.

Random-search and annealing costs are computed in the same QUBO convention.
The reported "evaluations" counts initial + proposed states, *not* equal CPU
operations: annealing uses cheaper O(N) incremental flip energies, whereas a
random proposal calculates its full energy. Wall-clock times are diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np

from .portfolio_model import validate_states
from .qubo_ising import QUBOModel, qubo_energies


@dataclass(frozen=True)
class ExactSolution:
    """Exact optimum and full ground-state set for an N-bit QUBO."""
    best_energy: float
    worst_energy: float
    optimum_bitstrings: tuple[str, ...]
    optimal_states: np.ndarray
    number_states: int
    elapsed_seconds: float

    @property
    def n_optima(self) -> int:
        return len(self.optimum_bitstrings)

    @property
    def span(self) -> float:
        return self.worst_energy - self.best_energy


@dataclass(frozen=True)
class SearchRun:
    """A single stochastic optimizer trial, with best-so-far trace."""
    method: str
    seed: int
    best_bits: str
    best_energy: float
    final_energy: float
    evaluations: int
    accepted_moves: int
    elapsed_seconds: float
    best_energy_trace: np.ndarray


def bitstring(state: np.ndarray) -> str:
    return ''.join(str(int(v)) for v in np.asarray(state).reshape(-1))


def exact_enumeration(model: QUBOModel, *, tie_tolerance: float = 1e-12,
                      maximum_bits: int = 20) -> ExactSolution:
    """Enumerate all 2^N states; suited to small instances only.

    Use a *fixed absolute* tie tolerance in monthly objective units, with no
    relative tolerance (negative objective values make relative tests fragile).
    Report the chosen tolerance, especially if optimal gaps are extremely small.
    """
    if not np.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError('tie_tolerance must be finite and nonnegative')
    if model.n > maximum_bits or model.n < 1:
        raise ValueError(f'Exact enumeration supports 1..{maximum_bits} bits')
    start = perf_counter()
    states = np.asarray(list(product((0, 1), repeat=model.n)), dtype=np.int8)
    values = qubo_energies(model, states)
    minimum = float(np.min(values))
    optimum = np.abs(values - minimum) <= tie_tolerance
    opt_states = states[optimum].copy()
    return ExactSolution(
        best_energy=minimum,
        worst_energy=float(np.max(values)),
        optimum_bitstrings=tuple(bitstring(x) for x in opt_states),
        optimal_states=opt_states,
        number_states=len(states),
        elapsed_seconds=perf_counter() - start,
    )


def one_flip_energy_delta(model: QUBOModel, state: np.ndarray, index: int) -> float:
    """Exact energy change from flipping one ETF bit, in O(N) arithmetic.

    For symmetric Q, delta = (1-2x_i) * (Q_ii + 2 sum_{j!=i} Q_ij*x_j).
    """
    x = validate_states(state, model.n)
    if len(x) != 1 or not 0 <= index < model.n:
        raise ValueError('Expected one binary state and a valid bit index')
    x = x[0].astype(float)
    q = model.matrix
    return float((1.0 - 2.0*x[index]) *
                 (q[index, index] + 2.0 * (q[index] @ x - q[index,index]*x[index])))


def characteristic_flip_scale(model: QUBOModel) -> float:
    """Deterministic temperature scale upper bounding single-flip |delta E|.

    Uses only Q, not enumerated energies or optimum information. If Q is
    constant zero, any positive temperature works; default to 1 in that case.
    """
    q = model.matrix
    abs_non_diag = np.abs(q).copy()
    np.fill_diagonal(abs_non_diag, 0.0)
    scale = float(np.max(np.abs(np.diag(q)) + 2.0 * abs_non_diag.sum(axis=1)))
    return scale if scale > 0.0 else 1.0


def simulated_annealing(model: QUBOModel, *, evaluations: int = 96, seed: int = 0,
                        start_temperature_ratio: float = 0.5,
                        end_temperature_ratio: float = 0.001,
                        start_bits: np.ndarray | None = None) -> SearchRun:
    """Metropolis simulated annealing with a logarithmically spaced schedule.

    'evaluations' counts initial state plus attempted flips; output is the
    best energy *encountered*, not necessarily the final Markov-chain state.
    Schedule ratios multiply characteristic_flip_scale(Q) and do not use the
    exact optimum. For reproducibility the seed controls all random draws.
    """
    if int(evaluations) != evaluations or evaluations < 1:
        raise ValueError('evaluations must be a positive integer')
    if not np.isfinite(start_temperature_ratio) or start_temperature_ratio <= 0:
        raise ValueError('start_temperature_ratio must be positive and finite')
    if not np.isfinite(end_temperature_ratio) or not (0 < end_temperature_ratio <= start_temperature_ratio):
        raise ValueError('end_temperature_ratio must be finite, >0 and <= start')
    rng = np.random.default_rng(seed)
    n = model.n
    if start_bits is None:
        state = rng.integers(0, 2, n, dtype=np.int8)
    else:
        state = validate_states(start_bits, n)
        if len(state) != 1:
            raise ValueError('start_bits must denote exactly one portfolio')
        state = state[0]
    timer = perf_counter()
    energy = float(qubo_energies(model, state)[0])
    best_energy, best = energy, state.copy()
    trace = np.empty(evaluations, dtype=float)
    trace[0] = energy
    accepts = 0
    scale = characteristic_flip_scale(model)
    for step in range(1, evaluations):
        fraction = (step-1) / max(evaluations - 2, 1)
        temp = scale * start_temperature_ratio * (end_temperature_ratio / start_temperature_ratio)**fraction
        idx = int(rng.integers(0, n))
        delta = one_flip_energy_delta(model, state, idx)
        if delta <= 0 or rng.random() < np.exp(-delta / temp):
            state[idx] = 1 - state[idx]
            energy += delta
            accepts += 1
            if energy < best_energy:
                best_energy = energy
                best = state.copy()
        trace[step] = best_energy
    # Recompute once to avoid accumulation of small incremental FP errors.
    checked = float(qubo_energies(model, best)[0])
    return SearchRun('simulated_annealing', int(seed), bitstring(best), checked,
                     float(qubo_energies(model, state)[0]), int(evaluations), accepts,
                     perf_counter() - timer, trace)


def random_search(model: QUBOModel, *, evaluations: int = 96, seed: int = 0) -> SearchRun:
    """Uniform independent random bitstrings, sampled with replacement.

    Same number of candidates as annealing; no access to exact ground truth.
    Random selections may repeat. Every candidate is feasible for Option C.
    """
    if int(evaluations) != evaluations or evaluations < 1:
        raise ValueError('evaluations must be a positive integer')
    rng = np.random.default_rng(seed)
    timer = perf_counter()
    candidates = rng.integers(0, 2, (evaluations, model.n), dtype=np.int8)
    energies = qubo_energies(model, candidates)
    running = np.minimum.accumulate(energies)
    idx = int(np.argmin(energies))
    return SearchRun('random_search', int(seed), bitstring(candidates[idx]),
                     float(energies[idx]), float(energies[-1]), int(evaluations),
                     0, perf_counter() - timer, running)


def wilson_interval(successes: int, trials: int, *, z: float = 1.959963984540054) -> tuple[float,float]:
    """95% Wilson interval by default for independent stochastic *trial* hits."""
    if trials <= 0 or not (0 <= successes <= trials) or not np.isfinite(z) or z <= 0:
        raise ValueError('Invalid successes/trials or z')
    p = successes/trials
    denominator = 1 + z*z/trials
    centre = (p + z*z/(2*trials))/denominator
    half = z*np.sqrt(p*(1-p)/trials + z*z/(4*trials*trials))/denominator
    return float(max(0,centre-half)),float(min(1,centre+half))
