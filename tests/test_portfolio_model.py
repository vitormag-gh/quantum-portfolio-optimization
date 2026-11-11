"""S2 mathematics and I/O checks, using only labeled synthetic test inputs."""
import numpy as np
import pandas as pd
import pytest

from qpo.portfolio_model import (
    FinancialSnapshot, enumerate_states, exact_cost_by_algebra,
    parse_holdings, portfolio_statistics, read_s1_snapshot,
)


def snap(n=8):
    return FinancialSnapshot(
        "U8" if n == 8 else "U_TEST", "2025-12-31",
        tuple(f"A{i}" for i in range(n)),
        mu=np.linspace(-.001, .018, n),
        sigma=np.diag(np.linspace(.0002, .002, n)) + .00008 * np.ones((n,n)),
        rf=.002,
    )


def test_all_256_states_fully_funded_and_valid():
    s = snap()
    states = enumerate_states(8)
    out = portfolio_statistics(s, states, parse_holdings("00000000", 8),
                               risk_aversion=3, trading_cost_rate=.001)
    assert out.shape[0] == 256
    assert out["bitstring"].nunique() == 256
    assert np.allclose(out["etf_weight_total"] + out["cash_weight"], 1)
    assert (out["cash_weight"] >= -1e-12).all()
    assert (out["cash_weight"] <= 1+1e-12).all()
    assert out.loc[out["bitstring"] == "00000000", "cash_weight"].iloc[0] == 1
    assert out.loc[out["bitstring"] == "11111111", "cash_weight"].iloc[0] == 0


def test_objective_scalar_equivalence_every_bitstring():
    s = snap()
    prev = parse_holdings("10101010", 8)
    states = enumerate_states(8)
    for lam, tau in [(0.,0.), (3.,.001), (10.,.005)]:
        out = portfolio_statistics(s, states, prev, risk_aversion=lam, trading_cost_rate=tau)
        expected = np.array([exact_cost_by_algebra(s, row, prev, lam, tau) for row in states])
        np.testing.assert_allclose(out["objective"], expected, rtol=0, atol=2e-15)
        np.testing.assert_allclose(out["objective_full"], out["objective"]-s.rf, rtol=0, atol=1e-15)


def test_all_cash_has_rf_return_and_selling_cost():
    s = snap()
    zero = parse_holdings("0"*8, 8)
    prev = parse_holdings("11110000", 8)
    out = portfolio_statistics(s, zero, prev, risk_aversion=3., trading_cost_rate=.005).iloc[0]
    assert out["cash_weight"] == 1
    assert out["expected_return_monthly"] == pytest.approx(s.rf)
    assert out["variance_monthly"] == 0
    assert out["sells_notional"] == pytest.approx(.5)
    assert out["buys_notional"] == 0
    assert out["trading_cost_monthly"] == pytest.approx(.0025)
    assert out["objective"] == pytest.approx(.0025)
    assert out["expected_net_return_monthly"] == pytest.approx(s.rf-.0025)


def test_same_previous_target_no_trades():
    s = snap()
    x = parse_holdings("01010101", 8)
    out = portfolio_statistics(s, x, x, risk_aversion=5, trading_cost_rate=.02).iloc[0]
    assert out["buys_notional"] == out["sells_notional"] == out["traded_notional"] == 0


def test_buy_and_sell_both_charged():
    s = snap()
    prev = parse_holdings("10000000", 8)
    target = parse_holdings("01000000", 8)
    out = portfolio_statistics(s, target, prev, risk_aversion=0, trading_cost_rate=.01).iloc[0]
    assert out["buys_notional"] == pytest.approx(.125)
    assert out["sells_notional"] == pytest.approx(.125)
    assert out["traded_notional"] == pytest.approx(.25)
    assert out["trading_cost_monthly"] == pytest.approx(.0025)


def test_expected_return_variance_and_lambda_analytical():
    s = FinancialSnapshot("X", "2025-12-31", ("A","B"),
                          np.array([.02,.04]), np.array([[.0004,.0001],[.0001,.0009]]), .002)
    out = portfolio_statistics(s, [1,1], [0,0], risk_aversion=4., trading_cost_rate=.001).iloc[0]
    assert out["expected_return_monthly"] == pytest.approx(.03)
    assert out["variance_monthly"] == pytest.approx((.0004 + 2*.0001 + .0009)/4)
    assert out["cash_weight"] == 0
    assert out["objective"] == pytest.approx(-(.03-.002) + 4*(.0015/4) + .001)


def test_rejects_bad_decisions_or_risk():
    s = snap()
    with pytest.raises(ValueError, match="exactly"):
        parse_holdings("101", 8)
    with pytest.raises(ValueError, match="binary"):
        portfolio_statistics(s, [2]*8, [0]*8, risk_aversion=1, trading_cost_rate=0)
    with pytest.raises(ValueError, match="nonnegative"):
        portfolio_statistics(s, [0]*8, [0]*8, risk_aversion=-1, trading_cost_rate=0)
    with pytest.raises(ValueError, match="nonnegative"):
        portfolio_statistics(s, [0]*8, [0]*8, risk_aversion=1, trading_cost_rate=-.1)
    with pytest.raises(ValueError, match="one binary"):
        portfolio_statistics(s, [0]*8, np.zeros((2,8)), risk_aversion=1, trading_cost_rate=0)


def test_rejects_invalid_covariance():
    with pytest.raises(ValueError, match="positive semidefinite"):
        FinancialSnapshot("X", "2025-12-31", ("A","B"), [0,0], [[1,2],[2,1]], 0)
    with pytest.raises(ValueError, match="symmetric"):
        FinancialSnapshot("X", "2025-12-31", ("A","B"), [0,0], [[1,1],[0,1]], 0)


def test_loads_older_object_date_npz_and_exact_snapshot(tmp_path):
    s = snap(8)
    # Legacy format saved date objects, which requires allow_pickle=True.
    dates = np.asarray([pd.Timestamp('2025-11-30').date(), pd.Timestamp('2025-12-31').date()], dtype=object)
    mu = np.stack([s.mu - .01, s.mu])
    sigma = np.stack([s.sigma, s.sigma])
    p = tmp_path / 'U8_rolling_inputs.npz'
    np.savez_compressed(p, dates=dates, mu=mu, sigma=sigma, rf=np.array([0.,s.rf]),
                        tickers=np.array(s.tickers, dtype=object), universe='U8')
    found = read_s1_snapshot(p, decision_date='2025-12-31', expected_universe='U8')
    assert found.decision_date == '2025-12-31'
    assert found.tickers == s.tickers
    np.testing.assert_allclose(found.mu, s.mu)
    assert read_s1_snapshot(p, expected_universe='U8').decision_date == '2025-12-31'
    with pytest.raises(ValueError, match="not a valid S1 decision date"):
        read_s1_snapshot(p, decision_date='2025-10-31')
