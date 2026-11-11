"""QPO S2: evaluate cash-aware ETF portfolio objective across binary states.

Run from repository root after S1:
    python scripts/run_s2.py --universe U8
    python scripts/run_s2.py --universe U8 --date 2020-02-29 --previous 10101010
    python scripts/run_s2.py --universe U10 --previous 1010101010

No web connection required; reads your real local S1 rolling-input NPZ.
Does not use the evaluation-only forward-return series.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from qpo.portfolio_model import (  # noqa: E402
    enumerate_states, parse_holdings, portfolio_statistics, read_s1_snapshot,
)


def float_list(text: str) -> list[float]:
    try:
        values = [float(z.strip()) for z in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated numeric values") from exc
    if not values or any(not np.isfinite(v) or v < 0 for v in values):
        raise argparse.ArgumentTypeError("Values must be finite and nonnegative")
    return values


def run_s2(*, root: Path = PROJECT, universe: str = "U8", decision_date: str | None = None,
           previous_bits: str | None = None, risk_aversions: tuple[float, ...] = (0.0, 3.0, 10.0),
           cost_rates: tuple[float, ...] = (0.0, 0.001, 0.005)) -> dict:
    source = root / "data" / "processed" / f"{universe}_rolling_inputs.npz"
    snapshot = read_s1_snapshot(source, decision_date=decision_date, expected_universe=universe)
    # A DECLARED ILLUSTRATIVE starting allocation (alternating ETF positions),
    # not inferred from the actual investor's historical holdings.
    previous_bits = previous_bits or "".join(str(int(i % 2 == 0)) for i in range(snapshot.n))
    previous = parse_holdings(previous_bits, snapshot.n)
    states = enumerate_states(snapshot.n)
    out_frames = []
    scenarios = []
    for lam in risk_aversions:
        for tau in cost_rates:
            key = f"L{lam:g}_T{tau:g}"
            evaluated = portfolio_statistics(snapshot, states, previous,
                                             risk_aversion=lam, trading_cost_rate=tau)
            evaluated.insert(0, "scenario", key)
            evaluated.insert(0, "decision_date", snapshot.decision_date)
            evaluated.insert(0, "universe", snapshot.universe)
            out_frames.append(evaluated)
            scenarios.append({"id": key, "lambda": lam, "tau": tau})
    out = pd.concat(out_frames, ignore_index=True)
    results_dir = root / "results" / "S2"
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{universe}_{snapshot.decision_date}"
    csv_path = results_dir / f"{stem}_portfolio_costs.csv"
    out.to_csv(csv_path, index=False, float_format="%.15g")
    raw_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = {
        "stage": "S2", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "universe": universe, "decision_date": snapshot.decision_date,
        "source_s1_rolling_npz": str(source.relative_to(root)), "source_s1_sha256": raw_hash,
        "tickers_in_bitstring_order": list(snapshot.tickers),
        "previous_holdings_binary": previous_bits,
        "previous_holdings_are_illustrative": True,
        "scenarios": scenarios,
        "return_units": "monthly arithmetic returns as fractions",
        "risk_units": "monthly variance (fraction squared)",
        "tau_units": "fraction of ETF notional traded, buy and sell charged separately",
        "allocation": "x_i/N fixed blocks, residual cash 1-sum(x)/N",
        "risk_free_assumption": "deterministic decision-time cash-rate proxy from S1",
        "all_states": int(2**snapshot.n),
        "assumptions": [
            "No leverage, shorting, cash transaction costs or dynamic weight drift within S2.",
            "Previous holdings lie on identical 1/N discrete ETF blocks.",
            "No future realized returns from evaluation-only files are used.",
            "Lambda and tau values are illustrative pre-selected analysis scenarios, not calibrated real investor preferences or bid-ask spreads.",
            "S2 evaluates all states but does not claim quantum/classical optimization performance; S4 supplies those comparisons.",
        ],
    }
    json_path = results_dir / f"{stem}_scenario_manifest.json"
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"S2: {snapshot.universe} | decision month {snapshot.decision_date} | "
          f"{snapshot.n} ETFs, {len(states)} portfolio states, {len(scenarios)} scenarios")
    print(f"Previous binary holdings (tickers in S1 order): {previous_bits}")
    print(f"S1 monthly rf proxy: {snapshot.rf:.6%}")
    print(f"Saved {len(out):,} rows: {csv_path}")
    print(f"Scenario manifest: {json_path}")
    display_states = ["0" * snapshot.n, previous_bits, "1" * snapshot.n]
    example = out[(out["scenario"] == scenarios[0]["id"]) & (out["bitstring"].isin(display_states))]
    print("\nPortfolio illustrations (not optimization results):")
    print(example[["bitstring", "etf_count", "cash_weight", "expected_return_monthly",
                   "traded_notional", "objective"]].to_string(index=False))
    return {"snapshot": snapshot, "table": out, "manifest": manifest,
            "csv": csv_path, "manifest_path": json_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", choices=("U8", "U10", "U12"), default="U8")
    parser.add_argument("--date", help="S1 month-end decision YYYY-MM-DD (default latest valid)")
    parser.add_argument("--previous", help="Binary previous holdings in ETF ticker order (default alternating)")
    parser.add_argument("--lambdas", type=float_list, default=[0, 3, 10],
                        help="Risk aversion scenarios, comma separated: 0,3,10")
    parser.add_argument("--taus", type=float_list, default=[0, 0.001, 0.005],
                        help="One-way ETF trade-cost rates, comma separated: 0,0.001,0.005")
    parser.add_argument("--root", type=Path, default=PROJECT, help="Repository root")
    args = parser.parse_args()
    run_s2(root=args.root.resolve(), universe=args.universe,
           decision_date=args.date, previous_bits=args.previous,
           risk_aversions=tuple(args.lambdas), cost_rates=tuple(args.taus))


if __name__ == "__main__":
    main()
