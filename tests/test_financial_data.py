import numpy as np
import pandas as pd
import pytest

from qpo.financial_data import (
    availability_report, monthly_prices_and_returns, portfolio_weights,
    risk_free_at_decision, rolling_inputs,
)


def _month_ends(start="2011-01-31", periods=9):
    return pd.date_range(start, periods=periods, freq="ME")


def test_binary_selection_always_fully_invested_in_etfs_plus_cash():
    for state in range(256):
        bits = [(state >> j) & 1 for j in range(8)]
        w, cash = portfolio_weights(bits)
        assert np.isclose(w.sum() + cash, 1.0)
        assert np.isclose(w.sum(), sum(bits) / 8)
        assert cash >= 0
    assert portfolio_weights([0] * 8)[1] == 1
    assert portfolio_weights([1] * 8)[1] == 0
    with pytest.raises(ValueError):
        portfolio_weights([0, 2, 1])


def test_monthly_prices_are_last_real_observed_day_and_no_forward_fill():
    daily = pd.DataFrame({"SPY": [100.0, 105.0, 110.0, 115.0, 120.0, 123.0]},
                         index=pd.to_datetime([
                             "2004-12-30", "2004-12-31", "2005-01-03",
                             "2005-01-31", "2005-03-01", "2005-03-31"]))
    price, ret = monthly_prices_and_returns(daily, "2005-01-01", "2005-03-31")
    assert price.loc["2005-01-31", "SPY"] == 115
    assert np.isnan(price.loc["2005-02-28", "SPY"])
    assert np.isnan(ret.loc["2005-03-31", "SPY"])
    assert np.isclose(ret.loc["2005-01-31", "SPY"], 115/105-1)
    with pytest.raises(ValueError, match="interior"):
        availability_report(price, ret)


def test_risk_free_uses_previous_month_not_current_month():
    gs3m = pd.Series([6.0, 12.0, 9.0], index=_month_ends("2011-11-30", 3))
    months = _month_ends("2011-12-31", 2)
    risk = risk_free_at_decision(gs3m, months)
    assert risk.loc["2011-12-31", "GS3M_prior_month_percent"] == 6
    assert risk.loc["2012-01-31", "GS3M_prior_month_percent"] == 12
    assert np.isclose(risk.loc["2011-12-31", "rf_monthly_at_decision"], (1.06)**(1/12)-1)


def test_rolling_inputs_uses_only_past_months():
    months = _month_ends("2012-01-31", 6)
    returns = pd.DataFrame({"A": [0.01,0.02,0.03,0.04,0.05,0.06],
                            "B": [0.02,0.01,0.06,0.03,0.01,-0.01]}, index=months)
    riskfree = pd.DataFrame({"rf_monthly_at_decision": [0.001]*len(months)}, index=months)
    e = rolling_inputs(returns, riskfree, ["A","B"], "U2", window=3,
                       eval_start="2012-01-01", eval_end="2012-12-31")
    assert list(e.dates) == list(months[2:])
    assert np.allclose(e.mu[0], returns.iloc[:3].mean().to_numpy())
    assert np.allclose(e.sigma[0], returns.iloc[:3].cov().to_numpy())
    assert np.allclose(e.next_month_returns[0], returns.iloc[3].to_numpy())
    assert np.isnan(e.next_month_returns[-1]).all()
    altered = returns.copy()
    altered.loc[months[-1], "A"] = 987.0
    e2 = rolling_inputs(altered, riskfree, ["A","B"], "U2", window=3,
                        eval_start="2012-01-01", eval_end="2012-12-31")
    assert np.allclose(e.mu[:-1], e2.mu[:-1])
    assert np.allclose(e.sigma[:-1], e2.sigma[:-1])


def test_rejects_incomplete_window_and_nonconsecutive_dates():
    months = _month_ends("2012-01-31", 6)
    returns = pd.DataFrame({"A": [.01]*6,"B": [.02]*6}, index=months)
    riskfree = pd.DataFrame({"rf_monthly_at_decision": [0.001]*6}, index=months)
    returns.loc[months[1], "B"] = np.nan
    e = rolling_inputs(returns, riskfree, ["A", "B"], "U2", window=3,
                       eval_start="2012-01-01", eval_end="2012-12-31")
    assert len(e.dates) == 2  # only Apr+May? first fully clean Mar..May -> May, Apr..Jun -> Jun
    assert e.dates[0] == pd.Timestamp("2012-05-31")
    removed = returns.drop(index=months[3])
    with pytest.raises(ValueError, match="Non-consecutive"):
        rolling_inputs(removed.fillna(0), riskfree, ["A","B"], "U2",
                       window=3, eval_start="2012-01-01", eval_end="2012-12-31")
