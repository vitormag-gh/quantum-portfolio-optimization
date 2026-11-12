"""S6 — Qiskit validation, ISA transpilation, and opt-in real IBM QPU sampling.

DEFAULT: local (uses a synthetic sparse backend; NO cloud connection or QPU jobs).

    python scripts/run_s6.py --mode local --universe U8
    python scripts/run_s6.py --mode backend-check --universe U8 --account-name Vitor-free-ibm
    python scripts/run_s6.py --mode hardware --universe U8 --backend YOUR_QPU \\
        --account-name Vitor-free-ibm --confirm-hardware-run --shots 1024

The real QPU step incurs provider usage and may incur charges; inspect your IBM
instance and the transpilation report first. NEVER paste tokens into the code.
S6 uses the exact frozen S5 angles; it does NOT train angles on a QPU.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))

from qpo.portfolio_model import read_s1_snapshot  # noqa: E402
from qpo.qubo_ising import qubo_to_ising  # noqa: E402
from qpo.qaoa_simulation import make_problem, ideal_probabilities, to_qiskit_circuit  # noqa: E402
from qpo.qaoa_hardware import (  # noqa: E402
    qiskit_statevector_crosscheck, clean_counts, count_summary,
    native_circuit_metrics, mock_sparse_backend, scrambled_cost_problem,
)
from qpo.classical_optimizers import exact_enumeration  # noqa: E402
from scripts.run_s4 import _load_validated_s3  # noqa: E402
from scripts.run_s5 import _read_s4, _sha256  # noqa: E402


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'not installed'


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def _parse_list(value):
    parts = [s.strip() for s in value.split(',') if s.strip()]
    if not parts or len(parts) != len(set(parts)):
        raise argparse.ArgumentTypeError('Expected unique comma-separated names')
    return tuple(parts)


def _parse_depths(value):
    try:
        values = tuple(int(s) for s in _parse_list(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected depths 1,2') from exc
    if any(x < 1 or x > 5 for x in values):
        raise argparse.ArgumentTypeError('Depths must be 1..5')
    return values


def load_locked_cases(root: Path, universe: str, decision_date=None,
                      scenarios=('L3_T0.001',), depths=(1,2), s5_tag=None):
    """Read S1/S3/S4/S5 from the *same immutable financial snapshot*.

    No online financial data is downloaded. Refuse altered or mismatched inputs.
    """
    source = root / 'data' / 'processed' / f'{universe}_rolling_inputs.npz'
    snapshot = read_s1_snapshot(source, decision_date=decision_date, expected_universe=universe)
    stem = f'{universe}_{snapshot.decision_date}'
    source_hash = _sha256(source)
    s3_cases, previous, s3_manifest, s3_hash = _load_validated_s3(
        root, universe, snapshot.decision_date, expected_sha256=source_hash,
        tickers=snapshot.tickers, previous_bits=None
    )
    _, _, s4_manifest, s4_hashes = _read_s4(
        root, stem, universe, snapshot.decision_date, source_hash, s3_hash
    )
    if s4_manifest.get('previous_portfolio_bits') != previous:
        raise ValueError('S4 previous holdings differ from S3')
    s5stem = stem + (f'_{s5_tag}' if s5_tag else '')
    s5manifest_path = root / 'results' / 'S5' / f'{s5stem}_s5_manifest.json'
    angles_path = root / 'results' / 'S5' / f'{s5stem}_s5_best_angles.npz'
    for path in (s5manifest_path, angles_path):
        if not path.is_file():
            raise FileNotFoundError(f'Missing S5 output {path}. Run S5 first.')
    s5 = json.loads(s5manifest_path.read_text(encoding='utf-8'))
    if (s5.get('stage') != 'S5'
        or s5.get('universe') != universe
        or s5.get('decision_date') != snapshot.decision_date
        or s5.get('ticker_order') != list(snapshot.tickers)
        or s5.get('previous_bits') != previous
        or s5.get('source_s1_sha256') != source_hash
        or s5.get('source_s3_coefficients_sha256') != s3_hash
        or s5.get('source_s4_file_sha256') != s4_hashes):
        raise ValueError('S5 source fingerprints do not match validated S1/S3/S4; do not submit')
    with np.load(angles_path, allow_pickle=False) as a:
        saved_tickers = tuple(map(str, a['tickers']))
        saved_prev = str(a['previous_bits'].item())
        ids = list(map(str, a['scenario_ids']))
        dp = np.asarray(a['depths'], dtype=int)
        gammas = np.asarray(a['gamma'], dtype=float)
        betas = np.asarray(a['beta'], dtype=float)
        scales = np.asarray(a['hamiltonian_energy_scale'], dtype=float)
    if saved_tickers != snapshot.tickers or saved_prev != previous:
        raise ValueError('S5 angle archive ticker order / previous portfolio mismatch')
    if len(ids) != len(dp) or gammas.shape != betas.shape or gammas.shape[0] != len(ids) or scales.shape != (len(ids),):
        raise ValueError('Malformed S5 angle archive')
    if len(set(zip(ids, map(int, dp)))) != len(ids):
        raise ValueError('Duplicate S5 scenario/depth pairs')
    case_map = {id_: (lam, tau, qubo) for id_, lam, tau, qubo in s3_cases}
    wanted = [(sid, p) for sid in scenarios for p in depths]
    available = {(id_, int(depth)): index for index, (id_, depth) in enumerate(zip(ids, dp))}
    missing = [key for key in wanted if key not in available]
    if missing:
        raise ValueError(f'Missing S5 trained angles for {missing}. Rerun S5 with those scenarios and depths.')
    prepared = []
    for sid, depth in wanted:
        if sid not in case_map:
            raise ValueError(f'Scenario {sid} missing from S3 archive')
        index = available[(sid, depth)]
        _, _, qubo = case_map[sid]
        problem = make_problem(qubo_to_ising(qubo))
        expected = exact_enumeration(qubo)
        optimum_indices = tuple(
            i for i in range(1 << problem.n)
            if ''.join(str((i >> k) & 1) for k in range(problem.n)) in set(expected.optimum_bitstrings)
        )
        angles = np.r_[gammas[index, :depth], betas[index, :depth]]
        if not np.isfinite(angles).all() or not np.isclose(problem.scale, scales[index], rtol=1e-10, atol=1e-14):
            raise ValueError(f'Nonfinite angles or normalization mismatch: {sid} p={depth}')
        prepared.append({'scenario': sid, 'depth': int(depth), 'problem': problem,
                         'angles': angles, 'optimum_indices': optimum_indices})
    provenance = {
        'universe': universe,
        'decision_date': snapshot.decision_date,
        'tickers': list(snapshot.tickers),
        'previous_bits': previous,
        's1_sha256': source_hash,
        's3_coefficients_sha256': s3_hash,
        's4_file_sha256': s4_hashes,
        's5_manifest_sha256': _sha256(s5manifest_path),
        's5_angles_sha256': _sha256(angles_path),
        's5_tag': s5_tag,
    }
    return prepared, provenance


def _runtime_service(args):
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError as exc:
        raise RuntimeError('IBM Runtime is not installed: pip install -r requirements-s6.txt') from exc
    if args.account_name:
        return QiskitRuntimeService(name=args.account_name)
    # Respect user's previously saved Qiskit credentials. Explicit environment
    # variables are supported without ever saving or printing the token.
    token = os.getenv('IBM_QUANTUM_TOKEN') or os.getenv('IBM_CLOUD_API_KEY')
    instance = os.getenv('IBM_QUANTUM_INSTANCE') or os.getenv('IBM_CLOUD_INSTANCE')
    if token:
        options = {'token': token}
        if instance:
            options['instance'] = instance
        return QiskitRuntimeService(**options)
    return QiskitRuntimeService()


def _select_backend(service, args, n):
    if args.backend:
        backend = service.backend(args.backend)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=n)
    if getattr(backend, 'num_qubits', 0) < n:
        raise ValueError(f'Selected backend has fewer than {n} qubits')
    config_method = getattr(backend, 'configuration', None)
    config = None
    if callable(config_method):
        try:
            config = config_method()
        except (AttributeError, NotImplementedError):
            pass  # BackendV2 does not require the older configuration() API.
    if bool(getattr(config, 'simulator', False)) or bool(getattr(backend, 'simulator', False)):
        raise ValueError('Refusing to label a simulator as real hardware')
    return backend


def _sampler_class():
    # IBM switched to the client-side Runtime Sampler at package version 0.50.
    try:
        from qiskit_ibm_runtime.executor_sampler import Sampler
        return Sampler
    except ImportError:
        from qiskit_ibm_runtime import SamplerV2
        return SamplerV2


def _record_id(provenance, mode, args):
    if args.run_id:
        return args.run_id
    digest = hashlib.sha256(json.dumps({
        'inputs': provenance, 'scenarios': args.scenarios, 'depths': args.depths,
        'controls': args.control, 'shots': args.shots,
    }, sort_keys=True, default=str).encode()).hexdigest()[:7]
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + digest


def run_s6(args):
    root = Path(args.root).resolve()
    if args.mode == 'hardware' and not args.confirm_hardware_run:
        raise ValueError('QPU submission blocked: rerun with --confirm-hardware-run only after reviewing costs')
    cases, provenance = load_locked_cases(root, args.universe, args.date, args.scenarios, args.depths, args.s5_tag)
    out_dir = root / 'results' / 'S6'
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = _record_id(provenance, args.mode, args)
    path = out_dir / f'{args.universe}_{provenance["decision_date"]}_s6_{args.mode}_{run_id}.json'
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite recorded run: {path}')
    manifest = {
        'stage': 'S6', 'generated_utc': _utc(), 'status': 'preparing',
        'mode': args.mode, 'run_id': run_id, 'input_provenance': provenance,
        'backend_kind': 'synthetic sparse local topology' if args.mode == 'local' else 'IBM backend',
        'backend_name': None, 'job_id': None,
        'shots_per_circuit': int(args.shots) if args.mode == 'hardware' else None,
        'control': args.control,
        'seed_transpiler': int(args.seed_transpiler),
        'optimization_level': int(args.optimization_level),
        'qiskit_version': _version('qiskit'),
        'qiskit_ibm_runtime_version': _version('qiskit-ibm-runtime'),
        'no_real_hardware_execution': args.mode != 'hardware',
        'cases': [],
        'notes': [
            'Frozen S5 noiseless-COBYLA angles only; no on-device optimization.',
            'The local generic backend is NOT an actual IBM backend or a real noise model.',
            'Finite-shot Wilson intervals do not quantify across-run calibration drift.',
            'Any scrambled-cost control may differ in post-transpilation depth; compare resource rows.',
            'No result here establishes quantum advantage or realized investment returns.',
        ],
    }
    _write_json(path, manifest)
    try:
        if args.mode == 'local':
            backend = mock_sparse_backend(cases[0]['problem'].n)
        else:
            service = _runtime_service(args)
            backend = _select_backend(service, args, cases[0]['problem'].n)
        manifest['backend_name'] = str(getattr(backend, 'name', 'unknown'))
        manifest['backend_num_qubits'] = int(getattr(backend, 'num_qubits', 0))
        manifest['backend_status_utc'] = _utc()
        # Capture actual calibration data when the IBM backend exposes it.
        # A local GenericBackendV2 has synthetic properties, not live calibrations.
        if args.mode != 'local':
            try:
                properties_method = getattr(backend, 'properties', None)
                properties = properties_method() if callable(properties_method) else None
                if properties is not None:
                    snapshot_path = out_dir / f'{path.stem}_backend_properties.json'
                    _write_json(snapshot_path, properties.to_dict())
                    manifest['backend_properties_file'] = str(snapshot_path.relative_to(root))
                    manifest['backend_properties_sha256'] = _sha256(snapshot_path)
            except (AttributeError, ValueError, TypeError, OSError) as exc:
                manifest['backend_properties_note'] = f'Backend calibration snapshot unavailable: {type(exc).__name__}'
        _write_json(path, manifest)
        isa_circuits = []
        for case in cases:
            problem, angles, depth = case['problem'], case['angles'], case['depth']
            independent = qiskit_statevector_crosscheck(problem, angles, depth=depth,
                                                         tolerance=args.tolerance)
            logical = to_qiskit_circuit(problem, angles, depth=depth, measure=True)
            isa, metrics = native_circuit_metrics(
                logical, backend, seed_transpiler=args.seed_transpiler,
                optimization_level=args.optimization_level
            )
            meta = {
                'scenario': case['scenario'], 'depth': depth, 'arm': 'main',
                'angles': [float(x) for x in angles],
                'hamiltonian_scale': float(problem.scale),
                'optimum_indices': list(case['optimum_indices']),
                'qiskit_crosscheck': independent, 'transpilation': metrics,
                'ideal_probability_exact_optimum': float(ideal_probabilities(problem, angles, depth=depth)[list(case['optimum_indices'])].sum()),
            }
            manifest['cases'].append(meta)
            isa_circuits.append(isa)
            print(f'{case["scenario"]:12} p={depth} MAIN | '
                  f'cross-check max err={independent["max_probability_error"]:.2e} | '
                  f'ISA depth={metrics["transpiled_depth"]} | 2q={metrics["native_two_qubit_gates"]}')
            if args.control == 'scrambled':
                control = scrambled_cost_problem(problem, seed=args.control_seed)
                cross = qiskit_statevector_crosscheck(control, angles, depth=depth, tolerance=args.tolerance)
                qc = to_qiskit_circuit(control, angles, depth=depth, measure=True)
                isa_control, control_metrics = native_circuit_metrics(
                    qc, backend, seed_transpiler=args.seed_transpiler,
                    optimization_level=args.optimization_level
                )
                manifest['cases'].append({
                    'scenario': case['scenario'], 'depth': depth, 'arm': 'scrambled_cost_control',
                    'ideal_probability_exact_optimum': float(ideal_probabilities(control, angles, depth=depth)[list(case['optimum_indices'])].sum()),
                    'angles': [float(x) for x in angles],
                    'qiskit_crosscheck': cross, 'transpilation': control_metrics,
                    'control_seed': int(args.control_seed),
                    'note': 'Control retains interaction support and magnitudes, but randomizes Ising coefficient signs. Evaluated against ORIGINAL portfolio cost.',
                })
                isa_circuits.append(isa_control)
                print(f'{case["scenario"]:12} p={depth} CTRL | ISA depth={control_metrics["transpiled_depth"]} | 2q={control_metrics["native_two_qubit_gates"]}')
            _write_json(path, manifest)
        manifest['compiled_utc'] = _utc()
        manifest['status'] = 'preflight_passed' if args.mode != 'hardware' else 'ready_to_submit'
        manifest['circuit_count'] = len(isa_circuits)
        _write_json(path, manifest)
        if args.mode != 'hardware':
            print(f'\nNo QPU jobs submitted ({args.mode}). Preflight manifest: {path}')
            return path
        if len(isa_circuits) > args.max_hardware_circuits:
            raise ValueError(f'Hardware run has {len(isa_circuits)} circuits; cap is {args.max_hardware_circuits}. Reduce scenarios/depths/controls.')
        sampler = _sampler_class()(mode=backend)
        # All circuits are already ISA-transpiled and contain a single "meas"
        # register created by QuantumCircuit.measure_all().
        job = sampler.run(isa_circuits, shots=args.shots)
        manifest['job_id'] = str(job.job_id())
        manifest['submitted_utc'] = _utc()
        manifest['status'] = 'submitted'
        _write_json(path, manifest)  # persisted before waiting on job.result()
        print(f'\nIBM QPU job submitted: {manifest["job_id"]}. Job record: {path}')
        result = job.result()
        if len(result) != len(isa_circuits):
            raise RuntimeError('Runtime returned different PUB count from submitted circuits')
        # Preserve pristine provider counts BEFORE evaluating any financial
        # metrics; an analysis failure must not lose successfully read data.
        raw_counts_by_pub = []
        for index, pub in enumerate(result):
            n = cases[0]['problem'].n
            raw_counts_by_pub.append(clean_counts(pub.data.meas.get_counts(), n))
        raw_json_path = out_dir / f'{path.stem}_raw_counts_by_pub.json'
        _write_json(raw_json_path, {
            'job_id': manifest['job_id'],
            'backend_name': manifest['backend_name'],
            'received_utc': _utc(),
            'pub_counts': [
                {'pub_index': i, 'scenario': e['scenario'], 'depth': e['depth'],
                 'arm': e['arm'], 'qiskit_counts': raw_counts_by_pub[i]}
                for i, e in enumerate(manifest['cases'])
            ]
        })
        manifest['raw_counts_by_pub_json'] = str(raw_json_path.relative_to(root))
        manifest['raw_counts_by_pub_sha256'] = _sha256(raw_json_path)
        manifest['status'] = 'measurements_saved'
        _write_json(path, manifest)
        rows, raw_rows = [], []
        originals = {(c['scenario'],c['depth']):c for c in cases}
        for index, entry in enumerate(manifest['cases']):
            sample = raw_counts_by_pub[index]
            case = originals[(entry['scenario'],entry['depth'])]
            circuit_problem = (scrambled_cost_problem(case['problem'], seed=args.control_seed)
                               if entry['arm'] == 'scrambled_cost_control' else case['problem'])
            values = count_summary(case['problem'], sample, case['optimum_indices'],
                                   provenance['previous_bits'], case['angles'], case['depth'],
                                   circuit_problem=circuit_problem)
            rows.append({'pub_index': index, 'job_id': manifest['job_id'],
                         'scenario': entry['scenario'], 'depth': entry['depth'],
                         'arm': entry['arm'], **values})
            for bitstring, ct in sample.items():
                raw_rows.append({'pub_index': index, 'job_id': manifest['job_id'],
                                 'scenario':entry['scenario'], 'depth':entry['depth'],
                                 'arm':entry['arm'], 'qiskit_bitstring':bitstring,
                                 'ticker_order_bits':bitstring[::-1], 'counts':ct})
        stem = path.stem
        files = {
            'measured_summary': out_dir / f'{stem}_measured_summary.csv',
            'raw_counts': out_dir / f'{stem}_raw_counts.csv',
        }
        pd.DataFrame(rows).to_csv(files['measured_summary'], index=False, float_format='%.17g')
        pd.DataFrame(raw_rows).to_csv(files['raw_counts'], index=False)
        manifest['outputs'] = {k:str(p.relative_to(root)) for k,p in files.items()}
        manifest['status'] = 'complete'
        manifest['completed_utc'] = _utc()
        _write_json(path, manifest)
        print(f'\nMeasured results: {files["measured_summary"]}\nRaw bitstring counts: {files["raw_counts"]}')
        return path
    except Exception as exc:
        manifest['status'] = 'failed_after_submission' if manifest.get('job_id') else 'preflight_failed'
        manifest['error_type'] = type(exc).__name__
        manifest['error'] = str(exc)
        manifest['failed_utc'] = _utc()
        _write_json(path, manifest)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=PROJECT)
    ap.add_argument('--mode', choices=['local','backend-check','hardware'], default='local')
    ap.add_argument('--universe', choices=['U8','U10','U12'], default='U8')
    ap.add_argument('--date', help='Decision date; default latest in S1')
    ap.add_argument('--scenarios', type=_parse_list, default=('L3_T0.001',))
    ap.add_argument('--depths', type=_parse_depths, default=(1,2))
    ap.add_argument('--s5-tag', help='Suffix used for the S5 output file names, if any')
    ap.add_argument('--control', choices=['none','scrambled'], default='scrambled')
    ap.add_argument('--control-seed', type=int, default=20261111)
    ap.add_argument('--seed-transpiler', type=int, default=42)
    ap.add_argument('--optimization-level', type=int, choices=range(4), default=1)
    ap.add_argument('--tolerance', type=float, default=1e-10)
    ap.add_argument('--backend', help='IBM QPU name; if absent, select least-busy physical QPU')
    ap.add_argument('--account-name', help='Optional name of an IBM Qiskit saved account')
    ap.add_argument('--shots', type=int, default=1024, help='Measurements per submitted circuit/PUB')
    ap.add_argument('--max-hardware-circuits', type=int, default=6)
    ap.add_argument('--confirm-hardware-run', action='store_true', help='Explicit opt-in: submit real IBM QPU jobs')
    ap.add_argument('--run-id', help='Optional unique identifier for saving output (never overwrites)')
    args = ap.parse_args()
    if args.shots < 1 or args.max_hardware_circuits < 1 or args.control_seed < 0 or args.seed_transpiler < 0:
        ap.error('Shots and circuit cap must be positive, seeds nonnegative')
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        ap.error('Tolerance must be finite and positive')
    run_s6(args)


if __name__ == '__main__':
    main()
