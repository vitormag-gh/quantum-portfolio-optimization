"""S3 math checks: all states must agree with independent S2 calculations."""
import numpy as np
import pytest

from qpo.portfolio_model import FinancialSnapshot, enumerate_states, portfolio_statistics
from qpo.qubo_ising import (
    QUBOModel, IsingModel, build_qubo, qubo_to_ising, qubo_energies,
    ising_energies, validate_all_basis_energies, qiskit_counts_key_to_ticker_bits,
)


def make_snapshot(n=8, seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    sigma = a.T @ a * .000015  # PSD, dense
    mu = rng.normal(.008, .014, size=n)
    return FinancialSnapshot(f"U{n}", "2020-02-29",
                             tuple(f"ETF_{i}" for i in range(n)), mu, sigma, .002)


@pytest.mark.parametrize("n", [2, 8, 10, 12])
@pytest.mark.parametrize("lam,tau", [(0.0, 0.0), (0.0, .005), (3.0, .001), (10.0, .005)])
def test_all_binary_states_agree_with_s2(n, lam, tau):
    snapshot = make_snapshot(n)
    prev = np.asarray([(i + 1) % 2 for i in range(n)])
    report = validate_all_basis_energies(
        snapshot, prev, risk_aversion=lam, trading_cost_rate=tau,
    )
    assert report["num_states_checked"] == 2**n
    assert report["max_abs_s2_ising"] < 1e-11
    assert report["max_abs_s2_qubo"] < 1e-11
    assert report["num_logical_zz_pairs"] == (0 if lam == 0 else n*(n-1)//2)


def test_qubo_does_not_drop_turnover_constant_for_all_cash():
    snap = make_snapshot(8)
    prev = np.array([1,1,0,1,0,0,0,1])
    tau = .005
    qubo = build_qubo(snap, prev, risk_aversion=3, trading_cost_rate=tau)
    zero = np.zeros(8, dtype=int)
    assert np.isclose(qubo.constant, tau*prev.sum()/8)
    assert np.isclose(qubo_energies(qubo, zero)[0], qubo.constant)
    assert np.isclose(ising_energies(qubo_to_ising(qubo), zero)[0], qubo.constant)


def test_one_etf_buys_and_sells_correctly():
    snap = FinancialSnapshot("U2", "2020-02-29", ("AAA", "BBB"),
                             np.array([.02, .01]), np.zeros((2, 2)), .001)
    prev = np.array([1,0])
    q = build_qubo(snap, prev, risk_aversion=0, trading_cost_rate=.006)
    x = enumerate_states(2)
    table = portfolio_statistics(snap, x, prev, risk_aversion=0, trading_cost_rate=.006)
    expected = table["objective"].to_numpy()
    assert np.allclose(qubo_energies(q, x), expected, atol=1e-15)
    assert np.allclose(ising_energies(qubo_to_ising(q), x), expected, atol=1e-15)
    # Liquidating AAA into cash when previous AAA=1 costs 0.5 * 0.006.
    assert np.isclose(qubo_energies(q, [0,0])[0], .003)
    # Staying in AAA avoids transaction cost.
    assert np.isclose(qubo_energies(q, [1,0])[0], -(.02-.001)/2)


def test_q_matrix_symmetric_polynomial_convention():
    q = QUBOModel(np.array([[1., .4], [.4, 2.]]), constant=.2,
                  tickers=("AAA","BBB"))
    energies = qubo_energies(q, enumerate_states(2))
    assert np.allclose(energies, [.2, 2.2, 1.2, 4.0])
    # Off-diagonal Q=.4 contributes .8*x0*x1, not .4.
    assert np.isclose(q.pair_coefficients[0,1], .8)
    h = qubo_to_ising(q)
    assert np.allclose(ising_energies(h, enumerate_states(2)), energies)
    assert np.isclose(h.couplings[0,1], .2)


def test_all_cash_optimum_and_ties():
    n=8
    snap = FinancialSnapshot("U8", "2020-02-29", tuple(f"E{i}" for i in range(n)),
                             np.full(n, -.01), np.diag(np.full(n,.0004)), .002)
    prev = np.zeros(n,dtype=int)
    report=validate_all_basis_energies(snap,prev,risk_aversion=5,trading_cost_rate=.001)
    assert report["optimal_ticker_bitstrings"] == ["0"*n]
    # Completely flat case has 256 tied optima.
    flat = FinancialSnapshot("U8", "2020-02-29", snap.tickers,
                             np.zeros(n), np.zeros((n,n)), 0)
    ties=validate_all_basis_energies(flat,prev,risk_aversion=0,trading_cost_rate=0)
    assert ties["num_tied_optima"] == 256


def test_counts_key_endianness():
    assert qiskit_counts_key_to_ticker_bits("00000101",8)=="10100000"
    assert qiskit_counts_key_to_ticker_bits("11 00",4)=="0011"
    with pytest.raises(ValueError):
        qiskit_counts_key_to_ticker_bits("101",8)


def test_invalid_inputs_rejected():
    snap = make_snapshot(8)
    prev = np.zeros(8,dtype=int)
    with pytest.raises(ValueError):
        build_qubo(snap,prev,risk_aversion=-1,trading_cost_rate=0)
    with pytest.raises(ValueError):
        build_qubo(snap,prev,risk_aversion=1,trading_cost_rate=float("nan"))
    with pytest.raises(ValueError):
        build_qubo(snap, np.array([1]*7),risk_aversion=1,trading_cost_rate=0)
    with pytest.raises(ValueError):
        IsingModel(0.0,np.zeros(2),np.eye(2),("A","B"))
