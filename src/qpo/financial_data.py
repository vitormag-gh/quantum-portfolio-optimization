"""S1: auditable ETF monthly returns and trailing Markowitz inputs.

Real downloads are required for empirical research. This module never synthesizes
or backfills pre-inception ETF observations and never silently forward-fills gaps.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
import time
from typing import Iterable

import numpy as np
import pandas as pd
import requests


FRED_GS3M_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GS3M"


@dataclass
class RollingInputs:
    """Monthly decision dates and inputs based solely on information through date t.

    An observation at index t uses ETF total returns t-59,...,t. The risk-free
    proxy at decision t uses GS3M for month t-1 (conservative publication lag).
    `next_month_returns` is for AFTER-THE-FACT evaluation only, NEVER estimation.
    """

    universe: str
    tickers: tuple[str, ...]
    dates: pd.DatetimeIndex
    mu: np.ndarray                  # [dates, assets] mean monthly simple returns
    sigma: np.ndarray               # [dates, assets, assets] sample covariance
    rf: np.ndarray                  # [dates] decision-time monthly cash proxy
    next_month_returns: np.ndarray  # [dates, assets] realized t+1; exported separately


def all_universes(config: dict) -> dict[str, list[str]]:
    u8 = list(config["core_u8"])
    u10 = u8 + list(config["extra_u10"])
    u12 = u10 + list(config["extra_u12"])
    if len(set(u12)) != 12 or (len(u8), len(u10)) != (8, 10):
        raise ValueError("U8/U10/U12 ticker definitions must contain 8/10/12 unique assets")
    return {"U8": u8, "U10": u10, "U12": u12}


def _normalize_daily_frame(daily_close: pd.DataFrame) -> pd.DataFrame:
    if daily_close.empty:
        raise ValueError("ETF data is empty. Check connectivity / Yahoo Finance responses.")
    df = daily_close.copy()
    ix = pd.DatetimeIndex(pd.to_datetime(df.index))
    if ix.tz is not None:
        ix = ix.tz_localize(None)
    df.index = ix.normalize()
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for ticker in df.columns:
        df[ticker] = pd.to_numeric(df[ticker], errors="coerce")
    if (df < 0).any().any() or (df == 0).any().any():
        raise ValueError("Non-positive adjusted price detected; inspect source data")
    if df.columns.duplicated().any():
        raise ValueError("Duplicate ticker columns detected")
    return df


def _close_from_yfinance(frame: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Handle both supported yfinance MultiIndex orders and a single ticker."""
    if frame.empty:
        raise ValueError("Yahoo Finance returned zero rows")
    if isinstance(frame.columns, pd.MultiIndex):
        levels = frame.columns
        if "Close" in levels.get_level_values(0):
            close = frame.xs("Close", axis=1, level=0)
        elif "Close" in levels.get_level_values(1):
            close = frame.xs("Close", axis=1, level=1)
        else:
            raise ValueError(f"Yahoo data lacks adjusted Close: {frame.columns}")
    else:
        if len(tickers) != 1 or "Close" not in frame.columns:
            raise ValueError("Unrecognized Yahoo Finance column layout")
        close = frame[["Close"]].rename(columns={"Close": tickers[0]})
    close.columns = [str(c).upper() for c in close.columns]
    return _normalize_daily_frame(close.reindex(columns=tickers))


def download_daily_adjusted_closes(tickers: Iterable[str], start: str,
                                    end_exclusive: str, max_retries: int = 2) -> pd.DataFrame:
    """Fetch dividend/split-adjusted closing prices from Yahoo via yfinance.

    `end_exclusive` matters: use 2026-01-01 to include 2025-12 prices.
    Yahoo data is not point-in-time vendor-grade data; archive results + hashes.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install S1 dependencies: pip install -r requirements-s1.txt") from exc
    tickers = list(tickers)
    combined: pd.DataFrame | None = None
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            frame = yf.download(
                tickers=tickers, start=start, end=end_exclusive,
                auto_adjust=True, progress=False, actions=False,
                threads=False, group_by="column", timeout=30,
            )
            combined = _close_from_yfinance(frame, tickers)
            break
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(3 * (attempt + 1), 10))
    if combined is None:
        raise RuntimeError(f"ETF download failed: {last_exc}") from last_exc

    # When a bulk response drops a ticker, retry that ticker on its own.
    missing = [t for t in tickers if combined[t].notna().sum() == 0]
    for ticker in missing:
        try:
            single = yf.download(
                tickers=ticker, start=start, end=end_exclusive,
                auto_adjust=True, progress=False, actions=False,
                threads=False, timeout=30,
            )
            recovered = _close_from_yfinance(single, [ticker])
            combined = combined.combine_first(recovered)
        except Exception as exc:
            raise RuntimeError(f"Missing all prices for {ticker}; retry source download") from exc
    missing = [t for t in tickers if combined[t].notna().sum() == 0]
    if missing:
        raise ValueError(f"No valid adjusted closing prices for: {missing}")
    return _normalize_daily_frame(combined.reindex(columns=tickers))


def download_gs3m(url: str = FRED_GS3M_URL) -> pd.Series:
    """Download FRED GS3M monthly annualized rates, in *percentage points*.

    GS3M is Treasury constant-maturity investment-basis monthly-average yield.
    It is a practical CASH RETURN PROXY, not an observed investable 1-month rate.
    """
    response = requests.get(url, timeout=35, headers={"User-Agent": "QPO-S1-research/0.1"})
    response.raise_for_status()
    df = pd.read_csv(BytesIO(response.content))
    if "GS3M" not in df.columns or len(df.columns) < 2:
        raise ValueError(f"Unexpected FRED CSV columns: {list(df.columns)}")
    col_date = df.columns[0]
    idx = pd.DatetimeIndex(pd.to_datetime(df[col_date], errors="raise"))
    series = pd.Series(pd.to_numeric(df["GS3M"], errors="coerce").values,
                       index=idx.to_period("M").to_timestamp("M"), name="GS3M")
    if series.index.duplicated().any():
        raise ValueError("Duplicate months in GS3M source")
    return series.sort_index()


def monthly_prices_and_returns(daily_closes: pd.DataFrame, start: str,
                               end_inclusive: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last AVAILABLE trading day adjusted close of each month; no filling.

    Download at least one month before start to calculate first-month returns.
    The returns are simple total-return proxies calculated from adjusted prices.
    """
    daily = _normalize_daily_frame(daily_closes)
    price_month = daily.resample("ME").last()
    returns = price_month.pct_change(fill_method=None)
    archive_start = pd.Timestamp(start)
    archive_end = pd.Timestamp(end_inclusive)
    if archive_end < archive_start:
        raise ValueError("End date precedes start date")
    return (price_month.loc[archive_start:archive_end],
            returns.loc[archive_start:archive_end])


def risk_free_at_decision(gs3m_percent: pd.Series, months: pd.DatetimeIndex) -> pd.DataFrame:
    """Risk-free proxy known at the END of each decision month.

    Use the preceding month's published monthly-average GS3M to avoid using
    a current-month release that might only appear in early next month.
    Then approximate effective monthly return as (1+y_annual)^(1/12)-1.
    """
    months = pd.DatetimeIndex(months).to_period("M").to_timestamp("M")
    prev_month = months - pd.offsets.MonthEnd(1)
    historical = gs3m_percent.copy()
    historical.index = pd.DatetimeIndex(historical.index).to_period("M").to_timestamp("M")
    previous = historical.reindex(prev_month).to_numpy(dtype=float)
    annual = previous / 100.0
    if np.isfinite(annual).any() and np.nanmin(annual) <= -1:
        raise ValueError("Invalid annual yield <= -100%")
    monthly = np.power(1.0 + annual, 1.0 / 12.0) - 1.0
    return pd.DataFrame({
        "GS3M_prior_month_percent": previous,
        "rf_monthly_at_decision": monthly,
    }, index=months.rename("Date"))


def availability_report(prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Log real first/last observations and interior gaps (never backfill)."""
    rows = []
    for ticker in prices.columns:
        p = prices[ticker]
        observed = p.dropna()
        if observed.empty:
            raise ValueError(f"No monthly adjusted price observations: {ticker}")
        first, last = observed.index[0], observed.index[-1]
        interior_missing = int(p.loc[first:last].isna().sum())
        if interior_missing > 0:
            raise ValueError(f"{ticker}: {interior_missing} interior missing month(s) between {first} and {last}; investigate")
        actual_returns = returns[ticker].dropna()
        rows.append({
            "ticker": ticker, "first_price_month": first.date().isoformat(),
            "first_return_month": actual_returns.index[0].date().isoformat() if len(actual_returns) else "",
            "last_price_month": last.date().isoformat(),
            "price_months": int(observed.shape[0]),
            "return_months": int(actual_returns.shape[0]),
            "interior_price_gaps": interior_missing,
        })
    return pd.DataFrame(rows).set_index("ticker")


def rolling_inputs(monthly_returns: pd.DataFrame, riskfree: pd.DataFrame,
                   tickers: list[str], universe: str, window: int = 60,
                   eval_start: str = "2012-01-01",
                   eval_end: str = "2025-12-31") -> RollingInputs:
    """Compute 60-prior-month trailing inputs for decisions at month-end t.

    E[R_{t+1}] estimate uses R_{t-window+1},...,R_t; no future returns.
    Future realized R_{t+1} is stored separately for subsequent S7 evaluation.
    No fractional histories, dropna-filled gaps or proxy splices are allowed.
    """
    if window < 2:
        raise ValueError("Sample covariance requires window >= 2")
    missing = set(tickers) - set(monthly_returns.columns)
    if missing:
        raise KeyError(f"Missing universe tickers: {sorted(missing)}")
    base = monthly_returns.loc[:, tickers].sort_index()
    rf = riskfree["rf_monthly_at_decision"].reindex(base.index)
    start_t, end_t = pd.Timestamp(eval_start), pd.Timestamp(eval_end)
    date_buffer: list[pd.Timestamp] = []
    mu_buffer: list[np.ndarray] = []
    cov_buffer: list[np.ndarray] = []
    rf_buffer: list[float] = []
    next_buffer: list[np.ndarray] = []
    for i in range(window - 1, len(base)):
        t = base.index[i]
        if t < start_t or t > end_t or not np.isfinite(rf.loc[t]):
            continue
        history = base.iloc[i - window + 1:i + 1]
        if not np.isfinite(history.to_numpy(dtype=float)).all():
            continue
        if len(history.index.to_period("M").unique()) != window:
            raise ValueError("Non-consecutive or repeated monthly observations")
        # Guard against manually supplied missing calendar months.
        expected = pd.date_range(end=t, periods=window, freq="ME")
        if not history.index.equals(expected):
            raise ValueError(f"Non-consecutive monthly history ending {t.date()}")
        values = history.to_numpy(dtype=float)
        mu = values.mean(axis=0)
        sigma = np.cov(values, rowvar=False, ddof=1)
        nxt = i + 1
        next_obs = (base.iloc[nxt].to_numpy(dtype=float) if nxt < len(base)
                    else np.full(len(tickers), np.nan))
        date_buffer.append(t)
        mu_buffer.append(mu)
        cov_buffer.append(sigma)
        rf_buffer.append(float(rf.loc[t]))
        next_buffer.append(next_obs)
    if not date_buffer:
        raise ValueError(f"No full {window}-month valid decision windows for {universe}. Check inception dates.")
    return RollingInputs(
        universe=universe, tickers=tuple(tickers),
        dates=pd.DatetimeIndex(date_buffer, name="decision_month_end"),
        mu=np.stack(mu_buffer), sigma=np.stack(cov_buffer),
        rf=np.array(rf_buffer), next_month_returns=np.stack(next_buffer),
    )


def portfolio_weights(x: Iterable[int]) -> tuple[np.ndarray, float]:
    """Selection-based weights: x_i/n, with nonnegative residual cash."""
    selection = np.asarray(list(x))
    if selection.ndim != 1 or len(selection) == 0 or not np.isin(selection, [0, 1]).all():
        raise ValueError("Portfolio selection must be a non-empty 0/1 vector")
    weights = selection.astype(float) / len(selection)
    cash = 1.0 - float(weights.sum())
    assert cash >= -1e-14 and np.isclose(weights.sum() + cash, 1.0)
    return weights, max(0.0, cash)


def write_rolling_inputs(estimate: RollingInputs, destination: Path) -> tuple[Path, Path, Path]:
    destination.mkdir(parents=True, exist_ok=True)
    npz = destination / f"{estimate.universe}_rolling_inputs.npz"
    csv = destination / f"{estimate.universe}_monthly_mu.csv"
    forward_csv = destination / f"{estimate.universe}_forward_returns_EVAL_ONLY.csv"
    np.savez_compressed(
        npz,
        universe=estimate.universe, tickers=np.asarray(estimate.tickers),
        dates=np.asarray(estimate.dates.strftime("%Y-%m-%d")),
        mu=estimate.mu, sigma=estimate.sigma, rf=estimate.rf,
    )
    pd.DataFrame(estimate.mu, index=estimate.dates, columns=estimate.tickers).to_csv(csv)
    pd.DataFrame(estimate.next_month_returns, index=estimate.dates,
                 columns=estimate.tickers).to_csv(forward_csv)
    return npz, csv, forward_csv


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(buf)
    return digest.hexdigest()


def write_manifest(out_file: Path, config: dict, outputs: list[Path],
                   estimates: dict[str, RollingInputs], acquisition_mode: str) -> None:
    """Basic research provenance with raw-input SHA256 and analysis conventions."""
    source_versions = {"python": platform.python_version(),
                       "pandas": pd.__version__, "numpy": np.__version__}
    try:
        import yfinance as yf
        source_versions["yfinance"] = yf.__version__
    except ImportError:
        source_versions["yfinance"] = "not installed (cache-only possible)"
    doc = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study": "QPO S1 v1.4 — 12 ETF archival, 8 ETF core", "mode": acquisition_mode,
        "config": config, "source_versions": source_versions,
        "estimates": {
            name: {"tickers": list(estimate.tickers),
                   "first_valid_decision": estimate.dates[0].date().isoformat(),
                   "last_valid_decision": estimate.dates[-1].date().isoformat(),
                   "valid_months": len(estimate.dates)}
            for name, estimate in estimates.items()
        },
        "sha256_files": {str(p): sha256_file(p) for p in outputs if p.is_file()},
        "warnings": [
            "Adjusted Yahoo closes are distribution-adjusted return proxies, not licensed institutional price data.",
            "GS3M is a 3-month annualized Treasury yield; the 1-month cash return is a model approximation.",
            "Monthly FRED GS3M is lagged one month for conservative information availability.",
            "Monthly expected returns and covariance are estimated only using data through the decision date.",
            "Future realized ETF returns in NPZ are separate evaluation labels and not inputs to optimizer.",
            "ETF data cannot be backfilled before actual trading history.",
            "Vendor history may be revised; archived CSV files and their hashes define this data vintage.",
        ],
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(doc, indent=2), encoding="utf-8")
