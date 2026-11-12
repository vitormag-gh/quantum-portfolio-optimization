"""QPO S3: verify cash-aware portfolio QUBO -> Ising on all binary states.

Run after S1 and S2, from the repository root:
    python scripts/run_s3.py --universe U8
    python scripts/run_s3.py --universe U8 --date 2020-02-29 --previous 10101010
    python scripts/run_s3.py --universe U8 --lambdas 0,3,10 --taus 0,0.001,0.005

Offline; reads only the S1 rolling inputs file (never forward returns).
Artifacts written to results/S3/. Does not run QAOA or claim quantum advantage.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from qpo.portfolio_model import (  # noqa: E402
    enumerate_states, parse_holdings, portfolio_statistics, read_s1_snapshot,
)
from qpo.qubo_ising import (  # noqa: E402
    build_qubo, qubo_energies, qubo_to_ising, ising_energies,
    validate_all_basis_energies,
)


def nonnegative_csv(text: str) -> list[float]:
    try:
        values = [float(v.strip()) for v in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Provide comma-separated numeric values") from exc
    if not values or not all(np.isfinite(v) and v >= 0 for v in values):
        raise argparse.ArgumentTypeError("All values must be finite and nonnegative")
    return values


def run_s3(*, root: Path = PROJECT, universe: str = "U8", decision_date: str | None = None,
           previous_bits: str | None = None,
           risk_aversions: tuple[float, ...] = (0.0, 3.0, 10.0),
           cost_rates: tuple[float, ...] = (0.0, 0.001, 0.005),
           tolerance: float = 1e-11) -> dict:
    root = Path(root).resolve()
    source = root / "data" / "processed" / f"{universe}_rolling_inputs.npz"
    snapshot = read_s1_snapshot(source, decision_date=decision_date, expected_universe=universe)
    previous_bits = previous_bits or "".join(str(int(i % 2 == 0)) for i in range(snapshot.n))
    previous = parse_holdings(previous_bits, snapshot.n)
    states = enumerate_states(snapshot.n)
    state_labels = np.array(["".join(map(str, s)) for s in states], dtype=f"U{snapshot.n}")
    results_dir = root / "results" / "S3"
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{universe}_{snapshot.decision_date}"
    frames, scenarios = [], []
    q_list, q_constants, h_list, j_list, offsets, scenario_ids = [], [], [], [], [], []

    for lam in risk_aversions:
        for tau in cost_rates:
            key = f"L{lam:g}_T{tau:g}"
            report = validate_all_basis_energies(
                snapshot, previous, risk_aversion=lam,
                trading_cost_rate=tau, tolerance=tolerance,
            )
            qubo = build_qubo(snapshot, previous, risk_aversion=lam, trading_cost_rate=tau)
            ising = qubo_to_ising(qubo)
            s2 = portfolio_statistics(snapshot, states, previous,
                                      risk_aversion=lam, trading_cost_rate=tau)
            s2 = s2[["bitstring", "etf_count", "cash_weight", "traded_notional", "objective"]]
            s2 = s2.rename(columns={"objective": "s2_objective"})
            s2.insert(0, "scenario", key)
            s2["qubo_energy"] = qubo_energies(qubo, states)
            s2["ising_energy"] = ising_energies(ising, states)
            frames.append(s2)
            scenarios.append({"id": key, "lambda": lam, "tau": tau, **report})
            q_list.append(qubo.matrix)
            q_constants.append(qubo.constant)
            h_list.append(ising.fields)
            j_list.append(ising.couplings)
            offsets.append(ising.offset)
            scenario_ids.append(key)
            print(f"PASS {key:14s} | states={report['num_states_checked']:>4}"
                  f" | max |S2-Ising|={report['max_abs_s2_ising']:.3e}"
                  f" | ZZ={report['num_logical_zz_pairs']:>2}"
                  f" | ties={report['num_tied_optima']}")

    csv_path = results_dir / f"{prefix}_basis_energies.csv"
    pd.concat(frames, ignore_index=True).to_csv(csv_path, index=False, float_format="%.17g")
    npz_path = results_dir / f"{prefix}_hamiltonians.npz"
    # Use Unicode strings and numeric arrays; no object arrays / pickle needed.
    np.savez_compressed(
        npz_path, scenario_ids=np.asarray(scenario_ids, dtype="U64"),
        tickers=np.asarray(snapshot.tickers, dtype="U32"),
        previous_bits=np.asarray(previous_bits, dtype=f"U{snapshot.n}"),
        decision_date=np.asarray(snapshot.decision_date, dtype="U10"),
        qubo_matrices=np.stack(q_list), qubo_constants=np.asarray(q_constants),
        ising_fields=np.stack(h_list), ising_couplings=np.stack(j_list),
        ising_offsets=np.asarray(offsets),
    )
    manifest = {
        "stage": "S3", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "universe": snapshot.universe, "decision_date": snapshot.decision_date,
        "tickers_in_human_bitstring_order": list(snapshot.tickers),
        "qiskit_qubit_mapping": "ticker[i] -> qubit[i]; printed Qiskit bitstrings reverse ticker order",
        "previous_holdings_ticker_order": previous_bits,
        "previous_holdings_are_illustrative": True,
        "source_s1_rolling_npz": str(source.relative_to(root)),
        "source_s1_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "num_states": int(len(states)),
        "scenario_results": scenarios,
        "units": "Monthly arithmetic return and monthly covariance; trading rate per dollar bought/sold",
        "model": "x_i in {0,1}; w_i=x_i/N; w_cash=1-sum_i x_i/N; all portfolios feasible",
        "objective": "C(x)=x^T Q x + q_constant = H_Ising(z), z=1-2x",
        "objective_constant_convention": "Transaction cost constant retained; full finance objective also has -rf constant omitted consistently with S2",
        "ising": "H=offset I + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j",
        "limitations": [
            "Exhaustive validation covers basis-state energies, not the continuous QAOA angle landscape.",
            "Logical ZZ pair count is NOT transpiled/native two-qubit gate count.",
            "Minimum-energy states are exact *S2 model* optima, not proof of quantum advantage.",
            "No future realized return is used; S3 reads only decision-time S1 estimates.",
        ],
        "exports": [str(csv_path.relative_to(root)), str(npz_path.relative_to(root))],
    }
    manifest_path = results_dir / f"{prefix}_s3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved basis energies: {csv_path}")
    print(f"Saved QUBO / Ising coefficients: {npz_path}")
    print(f"Saved reproducibility manifest: {manifest_path}")
    return {"snapshot": snapshot, "manifest": manifest,
            "energies_csv": csv_path, "hamiltonians_npz": npz_path,
            "manifest_path": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", choices=("U8", "U10", "U12"), default="U8")
    parser.add_argument("--date", help="Exact S1 decision date (YYYY-MM-DD); default latest")
    parser.add_argument("--previous", help="Previous holdings in S1 ETF ticker order")
    parser.add_argument("--lambdas", type=nonnegative_csv, default=[0, 3, 10])
    parser.add_argument("--taus", type=nonnegative_csv, default=[0, 0.001, 0.005])
    parser.add_argument("--tolerance", type=float, default=1e-11)
    parser.add_argument("--root", type=Path, default=PROJECT)
    args = parser.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--tolerance must be finite and strictly positive")
    run_s3(root=args.root, universe=args.universe, decision_date=args.date,
           previous_bits=args.previous, risk_aversions=tuple(args.lambdas),
           cost_rates=tuple(args.taus), tolerance=args.tolerance)


if __name__ == "__main__":
    main()
