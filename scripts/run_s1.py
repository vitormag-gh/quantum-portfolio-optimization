"""CLI: build real S1 financial inputs and a vintage manifest.

From project root:
    python scripts/run_s1.py --download
    python scripts/run_s1.py --from-cache
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from qpo.financial_data import (  # noqa: E402
    all_universes, availability_report, download_daily_adjusted_closes,
    download_gs3m, monthly_prices_and_returns, risk_free_at_decision,
    rolling_inputs, write_manifest, write_rolling_inputs,
)


def run_s1(mode: str = "download", root: Path = PROJECT) -> dict:
    config = json.loads((root / "config" / "s1.json").read_text(encoding="utf-8"))
    universes = all_universes(config)
    raw = root / "data" / "raw"
    processed = root / "data" / "processed"
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    daily_path = raw / "etf_daily_adjusted_close_12.csv"
    rate_path = raw / "fred_gs3m_annual_yield_pct.csv"

    if mode == "download":
        print("Downloading dividend/split-adjusted daily ETF closes (Yahoo/yfinance)...", flush=True)
        daily = download_daily_adjusted_closes(
            universes["U12"], config["download_start"],
            config["download_end_exclusive"],
        )
        print("Downloading monthly GS3M yield (FRED)...", flush=True)
        gs3m = download_gs3m().loc["2004-11-01":config["archive_end_inclusive"]]
        daily.to_csv(daily_path, float_format="%.16g")
        gs3m.to_frame().to_csv(rate_path, float_format="%.16g")
    elif mode == "from-cache":
        if not daily_path.exists() or not rate_path.exists():
            raise FileNotFoundError(
                "Cached sources not present. Run --download on a machine with internet, "
                "or place the *genuine* vendor-export CSVs at data/raw/."
            )
        daily = pd.read_csv(daily_path, index_col=0, parse_dates=True)
        gs3m = pd.read_csv(rate_path, index_col=0, parse_dates=True)["GS3M"]
    else:
        raise ValueError("Choose download or from-cache")

    prices, returns = monthly_prices_and_returns(
        daily, start=config["archive_start"],
        end_inclusive=config["archive_end_inclusive"],
    )
    report = availability_report(prices, returns)
    rates = risk_free_at_decision(gs3m, prices.index)
    # A conservative integrity assertion: final full month should have real prices.
    missing_end = report.index[report["last_price_month"] != "2025-12-31"].tolist()
    if missing_end:
        raise ValueError(f"Selected ETFs lack Dec 2025 month-end prices: {missing_end}")
    if rates.loc["2012-01":"2025-12", "rf_monthly_at_decision"].isna().any():
        raise ValueError("Missing GS3M decision-time risk-free rates in evaluation period")

    out_files = [daily_path, rate_path]
    for filename, frame in [
        ("etf_monthly_adjusted_close.csv", prices),
        ("etf_monthly_simple_returns.csv", returns),
        ("etf_availability.csv", report),
        ("riskfree_gs3m_decision.csv", rates),
    ]:
        p = processed / filename
        frame.to_csv(p, float_format="%.16g")
        out_files.append(p)

    estimates = {}
    for name, tickers in universes.items():
        estimate = rolling_inputs(
            returns, rates, tickers=tickers, universe=name,
            window=config["rolling_months"],
            eval_start=config["evaluation_start"],
            eval_end=config["evaluation_end_inclusive"],
        )
        estimates[name] = estimate
        files = write_rolling_inputs(estimate, processed)
        out_files.extend(files)
        print(f"{name}: {len(tickers)} ETFs, {len(estimate.dates)} valid decisions, "
              f"from {estimate.dates[0].date()} through {estimate.dates[-1].date()}")
    manifest = processed / "s1_manifest.json"
    write_manifest(manifest, config, out_files, estimates, mode)
    print(f"\nCompleted S1 data derivation. Manifest: {manifest}")
    return {"report": report, "estimates": estimates, "manifest": manifest}


def main():
    parser = argparse.ArgumentParser(description="QPO S1: download and validate ETF market data")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="Fetch live Yahoo/FRED data")
    group.add_argument("--from-cache", action="store_true", help="Rebuild only from archived raw CSVs")
    args = parser.parse_args()
    run_s1(mode="download" if args.download else "from-cache")


if __name__ == "__main__":
    main()
