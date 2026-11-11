#!/usr/bin/env python3
"""Load every QPO S1 financial dataset into one SQLite database.

Run S1 first to generate the CSV/NPZ files:
    python scripts/run_s1.py --download

Then, from the repository root:
    python scripts/load_s1_sqlite.py
    python scripts/load_s1_sqlite.py --db data/my_financial_data.sqlite

Only dependency beyond Python's standard library: numpy (already required by S1).
Rerunning this script replaces the imported snapshot, preventing stale records.
The forward_returns_eval_only table is *never* an optimizer input.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3

import numpy as np


def project_root(script: Path) -> Path:
    """Support a script in scripts/ or placed directly at the project root."""
    for path in (script.parent, *script.parents):
        if (path / 'config' / 's1.json').is_file():
            return path
    raise FileNotFoundError('Cannot locate config/s1.json. Use --root PATH.')


def numeric(value):
    """Convert CSV/numpy numeric values to REAL or NULL, never string 'nan'."""
    if value is None or str(value).strip() == '':
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def read_csv(path: Path):
    with path.open('r', encoding='utf-8-sig', newline='') as source:
        yield from csv.DictReader(source)


def wide_csv_rows(path: Path):
    """Convert index-date + ticker columns into normalized (date,ticker,value)."""
    for record in read_csv(path):
        date_column = next(iter(record))
        date = record[date_column]
        for ticker, value in record.items():
            if ticker == date_column:
                continue
            n = numeric(value)
            if n is not None:
                yield (date[:10], ticker, n)


def load_wide(conn, table: str, file: Path):
    conn.executemany(
        f'INSERT INTO {table} (date, ticker, value) VALUES (?, ?, ?)',
        wide_csv_rows(file),
    )


def load_rates(conn, path: Path):
    rows = []
    for r in read_csv(path):
        date = r[next(iter(r))][:10]
        rows.append((date, numeric(r.get('GS3M'))))
    conn.executemany('INSERT INTO treasury_gs3m (date, annual_yield_pct) VALUES (?,?)', rows)


def load_decision_rates(conn, path: Path):
    rows = []
    for r in read_csv(path):
        date = r[next(iter(r))][:10]
        rows.append((date, numeric(r['GS3M_prior_month_percent']), numeric(r['rf_monthly_at_decision'])))
    conn.executemany(
        'INSERT INTO risk_free_at_decision (date, prior_month_gs3m_pct, monthly_return) VALUES (?,?,?)', rows
    )


def load_availability(conn, path: Path):
    conn.executemany(
        '''INSERT INTO etf_availability
           (ticker, first_price_month, first_return_month, last_price_month,
            price_months, return_months, interior_price_gaps)
           VALUES (?,?,?,?,?,?,?)''',
        (
            (r['ticker'], r['first_price_month'], r['first_return_month'] or None,
             r['last_price_month'], int(r['price_months']), int(r['return_months']),
             int(r['interior_price_gaps']))
            for r in read_csv(path)
        ),
    )


def load_rolling(conn, name: str, path: Path):
    with np.load(path, allow_pickle=True) as pack:
        dates = [str(x)[:10] for x in pack['dates']]
        tickers = [str(x) for x in pack['tickers']]
        mu, sigma, rf = pack['mu'], pack['sigma'], pack['rf']
        t, n = len(dates), len(tickers)
        if mu.shape != (t, n) or sigma.shape != (t, n, n) or rf.shape != (t,):
            raise ValueError(f'Invalid NPZ dimensions in {path}')
        conn.executemany('INSERT INTO rolling_risk_free VALUES (?,?,?)',
                         ((name, d, numeric(rf[i])) for i, d in enumerate(dates)))
        conn.executemany('INSERT INTO rolling_expected_returns VALUES (?,?,?,?)',
                         ((name, d, ticker, numeric(mu[i, j]))
                          for i, d in enumerate(dates) for j, ticker in enumerate(tickers)))
        conn.executemany('INSERT INTO rolling_covariance VALUES (?,?,?,?,?)',
                         ((name, d, a, b, numeric(sigma[i, j, k]))
                          for i, d in enumerate(dates)
                          for j, a in enumerate(tickers)
                          for k, b in enumerate(tickers)))
    return tickers


def load_forward(conn, name: str, path: Path):
    for date, ticker, value in wide_csv_rows(path):
        conn.execute('INSERT INTO forward_returns_eval_only VALUES (?,?,?,?)',
                     (name, date, ticker, value))


DDL = '''
CREATE TABLE daily_prices (date TEXT NOT NULL, ticker TEXT NOT NULL,
    value REAL NOT NULL, PRIMARY KEY(date,ticker));
CREATE TABLE monthly_prices (date TEXT NOT NULL, ticker TEXT NOT NULL,
    value REAL NOT NULL, PRIMARY KEY(date,ticker));
CREATE TABLE monthly_returns (date TEXT NOT NULL, ticker TEXT NOT NULL,
    value REAL NOT NULL, PRIMARY KEY(date,ticker));
CREATE TABLE treasury_gs3m (date TEXT PRIMARY KEY, annual_yield_pct REAL);
CREATE TABLE risk_free_at_decision (date TEXT PRIMARY KEY,
    prior_month_gs3m_pct REAL, monthly_return REAL);
CREATE TABLE etf_availability (ticker TEXT PRIMARY KEY,
    first_price_month TEXT, first_return_month TEXT, last_price_month TEXT,
    price_months INTEGER, return_months INTEGER, interior_price_gaps INTEGER);
CREATE TABLE universe_assets (universe TEXT NOT NULL, ticker TEXT NOT NULL,
    asset_order INTEGER NOT NULL, PRIMARY KEY(universe,ticker));
CREATE TABLE rolling_expected_returns (universe TEXT NOT NULL,
    date TEXT NOT NULL, ticker TEXT NOT NULL, expected_monthly_return REAL,
    PRIMARY KEY(universe,date,ticker));
CREATE TABLE rolling_covariance (universe TEXT NOT NULL, date TEXT NOT NULL,
    ticker_i TEXT NOT NULL, ticker_j TEXT NOT NULL, covariance REAL,
    PRIMARY KEY(universe,date,ticker_i,ticker_j));
CREATE TABLE rolling_risk_free (universe TEXT NOT NULL,
    date TEXT NOT NULL, monthly_return REAL,
    PRIMARY KEY(universe,date));
-- Future realized returns are evaluation labels ONLY; never use for estimation.
CREATE TABLE forward_returns_eval_only (universe TEXT NOT NULL,
    date TEXT NOT NULL, ticker TEXT NOT NULL, next_month_return REAL,
    PRIMARY KEY(universe,date,ticker));
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE INDEX ix_monthly_returns_ticker_date ON monthly_returns(ticker,date);
CREATE INDEX ix_daily_prices_ticker_date ON daily_prices(ticker,date);
CREATE INDEX ix_rolling_mu_ticker_date ON rolling_expected_returns(ticker,date);
CREATE INDEX ix_rolling_cov_tickers ON rolling_covariance(universe,ticker_i,ticker_j,date);
'''
TABLES = ['daily_prices', 'monthly_prices', 'monthly_returns',
          'treasury_gs3m', 'risk_free_at_decision', 'etf_availability',
          'universe_assets', 'rolling_expected_returns', 'rolling_covariance',
          'rolling_risk_free', 'forward_returns_eval_only', 'metadata']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=None, help='QPO project root (auto-detected by default)')
    parser.add_argument('--db', type=Path, default=None, help='SQLite output file (default: data/qpo_financial.sqlite)')
    args = parser.parse_args()

    root = (args.root or project_root(Path(__file__).resolve())).resolve()
    db = (args.db or (root / 'data' / 'qpo_financial.sqlite')).resolve()
    raw, processed = root / 'data' / 'raw', root / 'data' / 'processed'
    config_file = root / 'config' / 's1.json'
    required = [
        raw / 'etf_daily_adjusted_close_12.csv',
        raw / 'fred_gs3m_annual_yield_pct.csv',
        processed / 'etf_monthly_adjusted_close.csv',
        processed / 'etf_monthly_simple_returns.csv',
        processed / 'etf_availability.csv',
        processed / 'riskfree_gs3m_decision.csv',
        config_file,
    ] + [processed / f'{u}_rolling_inputs.npz' for u in ('U8', 'U10', 'U12')] + [
        processed / f'{u}_forward_returns_EVAL_ONLY.csv' for u in ('U8', 'U10', 'U12')
    ]
    missing = [p.relative_to(root) for p in required if not p.is_file()]
    if missing:
        raise SystemExit('Missing S1 outputs. Run python scripts/run_s1.py --download first.\n' +
                         '\n'.join(f'  - {p}' for p in missing))

    config = json.loads(config_file.read_text(encoding='utf-8'))
    u8 = list(config['core_u8'])
    u10 = u8 + list(config['extra_u10'])
    u12 = u10 + list(config['extra_u12'])
    universes = {'U8': u8, 'U10': u10, 'U12': u12}
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as conn:
        conn.execute('PRAGMA busy_timeout = 10000')
        conn.execute('PRAGMA foreign_keys = ON')
        # Reload transactionally so reruns do not leave old rows in the database.
        with conn:
            for name in TABLES:
                conn.execute(f'DROP TABLE IF EXISTS {name}')
            conn.executescript(DDL)
            load_wide(conn, 'daily_prices', raw / 'etf_daily_adjusted_close_12.csv')
            load_wide(conn, 'monthly_prices', processed / 'etf_monthly_adjusted_close.csv')
            load_wide(conn, 'monthly_returns', processed / 'etf_monthly_simple_returns.csv')
            load_rates(conn, raw / 'fred_gs3m_annual_yield_pct.csv')
            load_decision_rates(conn, processed / 'riskfree_gs3m_decision.csv')
            load_availability(conn, processed / 'etf_availability.csv')
            for name, tickers in universes.items():
                conn.executemany('INSERT INTO universe_assets VALUES (?,?,?)',
                                 ((name, t, j) for j, t in enumerate(tickers)))
                from_npz = load_rolling(conn, name, processed / f'{name}_rolling_inputs.npz')
                if from_npz != tickers:
                    raise ValueError(f'{name}: ticker order differs between config and NPZ')
                load_forward(conn, name, processed / f'{name}_forward_returns_EVAL_ONLY.csv')
            meta = {'imported_utc': datetime.now(timezone.utc).isoformat(),
                    'config_json': json.dumps(config, sort_keys=True)}
            manifest = processed / 's1_manifest.json'
            if manifest.is_file():
                meta['s1_manifest_json'] = manifest.read_text(encoding='utf-8')
            conn.executemany('INSERT INTO metadata VALUES (?,?)', meta.items())
        print(f'\nSQLite database created: {db}')
        for name in TABLES:
            count = conn.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0]
            print(f'  {name:<30} {count:>9,} rows')
        print('\nExample: SELECT * FROM monthly_returns WHERE ticker="SPY" ORDER BY date DESC LIMIT 5;')
        print('Note: forward_returns_eval_only is for out-of-sample evaluation, not S2/S3 inputs.')


if __name__ == '__main__':
    main()
