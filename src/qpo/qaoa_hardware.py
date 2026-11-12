"""S6 hardware handoff: independent circuit validation and measured-portfolio analytics.

No network calls or hardware execution occur in this module. Qiskit is imported
lazily for validation/transpilation; the financial calculations require only
S3/S5 core classes and NumPy. No quantum-advantage claims are implied.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Mapping

import numpy as np

from .qaoa_simulation import QAOAProblem, ideal_probabilities, to_qiskit_circuit
from .classical_optimizers import wilson_interval
from .qubo_ising import IsingModel


def qiskit_statevector_crosscheck(problem: QAOAProblem, angles, depth: int,
                                 tolerance: float = 1e-10) -> dict:
    """Compare the *independent* Qiskit circuit to S5 NumPy probabilities.

    Also compare relative amplitudes up to a single global phase, because the
    S5 circuit deliberately omits the Ising identity offset.
    """
    from qiskit.quantum_info import Statevector
    from .qaoa_simulation import ideal_statevector

    circuit = to_qiskit_circuit(problem, angles, depth=depth, measure=False)
    observed = np.asarray(Statevector.from_instruction(circuit).data, dtype=complex)
    expected = ideal_statevector(problem, angles, depth=depth)
    overlap = np.vdot(expected, observed)
    phase = overlap / abs(overlap) if abs(overlap) else 1.0 + 0j
    amplitude_error = float(np.max(np.abs(observed - phase * expected)))
    probability_error = float(np.max(np.abs(np.abs(observed)**2 - np.abs(expected)**2)))
    passed = amplitude_error < tolerance and probability_error < tolerance
    if not passed:
        raise AssertionError(
            f'Qiskit/S5 cross-check failed: amplitudes={amplitude_error:.3e}, '
            f'probabilities={probability_error:.3e} (tolerance={tolerance:.3e})'
        )
    return {
        'passed': passed, 'depth': int(depth), 'num_qubits': int(problem.n),
        'max_amplitude_error_global_phase_corrected': amplitude_error,
        'max_probability_error': probability_error,
        'logical_depth': int(circuit.depth()),
        'logical_operations': dict(circuit.count_ops()),
    }


def clean_counts(counts: Mapping[str, int], n: int) -> dict[str, int]:
    """Require one n-bit measurement register mapped c_i <- q_i.

    Keys returned by Sampler are printed MSB-first (q_(n-1)..q_0).
    This is *not* the display order of the ETF variables in S1.
    """
    cleaned: Counter[str] = Counter()
    if not 1 <= n <= 20:
        raise ValueError('Unsupported bit count')
    for key, value in counts.items():
        s = str(key).replace(' ', '')
        if len(s) != n or set(s) - {'0', '1'}:
            raise ValueError(f'Invalid {n}-bit Sampler key: {key!r}')
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f'Invalid count for {key!r}: {value!r}')
        cleaned[s] += int(value)
    if sum(cleaned.values()) <= 0:
        raise ValueError('No measurement shots returned')
    return dict(sorted(cleaned.items()))


def count_summary(problem: QAOAProblem, counts: Mapping[str, int],
                  optimum_indices, previous_bits: str, angles, depth: int,
                  *, circuit_problem: QAOAProblem | None = None) -> dict:
    counts = clean_counts(counts, problem.n)
    if len(previous_bits) != problem.n or set(previous_bits) - {'0', '1'}:
        raise ValueError('Previous bits must be in S1 ticker order')
    n = problem.n
    total = sum(counts.values())
    optimal = set(map(int, optimum_indices))
    if not optimal or min(optimal) < 0 or max(optimal) >= 2**n:
        raise ValueError('Invalid optimal states')
    idx = np.fromiter((int(k, 2) for k in counts.keys()), dtype=int)
    shots = np.fromiter(counts.values(), dtype=float)
    p = shots / total
    energies = problem.energies[idx]
    circuit_problem = problem if circuit_problem is None else circuit_problem
    if circuit_problem.n != problem.n:
        raise ValueError('Circuit and financial evaluation must use the same qubit count')
    ideal = ideal_probabilities(circuit_problem, angles, depth=depth)
    p_obs = np.zeros(1 << n, dtype=float)
    p_obs[idx] = p
    optimum_hits = sum(v for k, v in counts.items() if int(k, 2) in optimal)
    lower, upper = wilson_interval(optimum_hits, total)
    prev = np.fromiter((int(v) for v in previous_bits), dtype=np.int8)
    bits = ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)
    cash = 1.0 - bits.sum(axis=1) / n
    turnover = (bits != prev).sum(axis=1) / n
    observed_minimum_index = int(idx[np.argmin(energies)])
    exact_minimum = float(np.min(problem.energies))
    expectation = float(np.dot(p, energies))
    return {
        'shots': int(total),
        'optimal_hits': int(optimum_hits),
        'measured_probability_exact_optimum': optimum_hits / total,
        'measured_probability_wilson95_low': float(lower),
        'measured_probability_wilson95_high': float(upper),
        'ideal_probability_exact_optimum': float(ideal[list(optimal)].sum()),
        'measured_expected_objective_monthly': expectation,
        'ideal_expected_objective_monthly': float(ideal @ problem.energies),
        'exact_optimum_monthly': exact_minimum,
        'measured_expected_objective_gap': float(max(0.0, expectation-exact_minimum)),
        'best_observed_gap_monthly': float(max(0.0, problem.energies[observed_minimum_index]-exact_minimum)),
        'best_observed_ticker_bits': ''.join(str((observed_minimum_index >> i) & 1) for i in range(n)),
        'measured_mean_cash_weight': float(np.dot(p, cash)),
        'measured_mean_traded_notional': float(np.dot(p, turnover)),
        'total_variation_from_ideal': float(0.5 * np.sum(np.abs(p_obs - ideal))),
    }


def scrambled_cost_problem(problem: QAOAProblem, seed: int = 20261111) -> QAOAProblem:
    """Construct a non-financial control with same support and coefficient magnitudes.

    Reversing random signs maintains logical Z/ZZ *locations* but intentionally
    destroys their association with the portfolio's financial energy landscape.
    A transpiler may still give different native depth/gates; record both.
    """
    from .qaoa_simulation import make_problem
    rng = np.random.default_rng(seed)
    old = problem.ising
    n = old.n
    hs = np.asarray(old.fields) * rng.choice([-1, 1], size=n)
    js = np.zeros_like(old.couplings)
    for i in range(n):
        for j in range(i + 1, n):
            js[i, j] = js[j, i] = old.couplings[i, j] * rng.choice([-1, 1])
    new = IsingModel(old.offset, hs, js, old.tickers)
    alternate = make_problem(new)
    assert np.isclose(alternate.scale, problem.scale, rtol=1e-12, atol=1e-16)
    return alternate


def native_circuit_metrics(circuit, backend, seed_transpiler: int = 42,
                           optimization_level: int = 1):
    """Compile *measured* circuit to target ISA and return resource audit.

    Native two-qubit gates are counted by the actual number of qargs (not only
    by matching names like CX/CZ/ECR). A SWAP can be decomposed away and no
    reliable post-transpilation 'number of SWAPs' exists; do not invent it.
    """
    from qiskit.transpiler import generate_preset_pass_manager

    pm = generate_preset_pass_manager(
        optimization_level=int(optimization_level), backend=backend,
        seed_transpiler=int(seed_transpiler)
    )
    isa = pm.run(circuit)
    gate_counts = dict(isa.count_ops())
    two_q = Counter()
    for inst in isa.data:
        if len(inst.qubits) == 2:
            two_q[inst.operation.name] += 1
    mapping = {}
    try:
        il = isa.layout.initial_layout
        if il is not None:
            mapping = {str(qubit): int(index) for qubit, index in il.get_virtual_bits().items()}
    except (AttributeError, TypeError, ValueError):
        mapping = {'note': 'Layout not exposed by installed Qiskit'}
    final_order = None
    try:
        final_order = isa.layout.final_index_layout(filter_ancillas=True)
    except (AttributeError, TypeError, ValueError):
        pass
    metrics = {
        'backend': str(getattr(backend, 'name', 'unknown')),
        'physical_qubits_backend': int(getattr(backend, 'num_qubits', 0)),
        'logical_qubits': circuit.num_qubits,
        'logical_depth': int(circuit.depth()),
        'transpiled_depth': int(isa.depth()),
        'transpiled_size': int(isa.size()),
        'transpiled_operations': gate_counts,
        'native_two_qubit_gates': int(sum(two_q.values())),
        'two_qubit_gate_breakdown': dict(two_q),
        'remaining_explicit_swap_operations': int(gate_counts.get('swap', 0)),
        'initial_layout': mapping,
        'final_index_layout': final_order,
        'seed_transpiler': int(seed_transpiler),
        'optimization_level': int(optimization_level),
        'isa_qasm_sha256': None,
    }
    try:
        from qiskit import qasm3
        text = qasm3.dumps(isa)
        metrics['isa_qasm_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    except Exception:
        pass
    return isa, metrics


def mock_sparse_backend(num_logical_qubits: int):
    """Synthetic sparse-coupled backend for *local transpilation only*.

    It is not a calibration snapshot, IBM topology guarantee, or noise model.
    """
    from qiskit.providers.fake_provider import GenericBackendV2
    cols = 4
    rows = max(2, int(np.ceil(num_logical_qubits / cols)))
    count = max(num_logical_qubits, rows * cols)
    edges = []
    for index in range(count):
        row, col = divmod(index, cols)
        if col + 1 < cols and index + 1 < count:
            edges.append((index, index + 1))
        if row + 1 < rows and index + cols < count:
            edges.append((index, index + cols))
    return GenericBackendV2(num_qubits=count, coupling_map=edges,
                            basis_gates=['rz','sx','x','cz'], seed=42)
