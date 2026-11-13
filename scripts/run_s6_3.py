"""S6.3: resumable multi-scenario IBM QPU hardware batch runner.

From your existing quantum-portfolio-optimization repository:

  # PREVIEW (no cloud connection; creates the locked local plan):
  python scripts/run_s6_3.py --dry-run
  python scripts/run_s6_3.py --status

  # Run ALL remaining 23 jobs, one at a time (real QPU usage):
  python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run

  # Or run at most 3 jobs in the current invocation; repeat command on another day:
  python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run --max-jobs 3

  # Or select one scenario or one exact slot:
  python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run --only L10_T0.005 --max-jobs 2
  python scripts/run_s6_3.py --account-name Vitor-free-ibm --confirm-hardware-run --slot L0_T0:01

Jobs are sequential (NOT submitted in parallel). Every slot is reserved on disk
BEFORE run_s6.py can contact the QPU. A partial/uncertain submission will never
be automatically retried. Completed slots are skipped when a batch is resumed.

The plan preserves all five S6/S6.2 L3_T0.001 results as PREEXISTING jobs.
No original S6/S6.2 files are modified. Frozen S5 angles and S1/S3/S4 inputs.
It uses the exact original S6 hardware runner and IBM backend/compilation settings.

No cloud request is made for --dry-run or --status.
An account can consume quota or incur fees ONLY with --confirm-hardware-run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PLAN_REL = Path('results/S6_3/U8_s63_plan.json')
S62_REL = Path('results/S6_2/U8_L3_T0.001_s62_plan.json')
SCENARIO_TARGETS = {'L3_T0.001': 7, 'L10_T0.005': 8, 'L0_T0': 8}
SCENARIOS = tuple(SCENARIO_TARGETS)
STAGE = 'S6.3'


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    hash_ = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            hash_.update(chunk)
    return hash_.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.pending')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding='utf-8')
    tmp.replace(path)


def relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def validate_s62(root: Path) -> tuple[Path, dict, list[dict]]:
    """Check baseline + four completed repetition receipts, with immutable S6 records."""
    path = root / S62_REL
    if not path.is_file():
        raise FileNotFoundError(f'S6.2 plan not found: {path}. Copy S6.3 into your existing repository.')
    p = read_json(path)
    if p.get('stage') != 'S6.2' or p.get('status') != 'locked':
        raise ValueError('Expected the locked S6.2 plan, not a new/unregistered experiment.')
    if p.get('total_jobs_target') != 5 or p.get('scenarios') != ['L3_T0.001'] or p.get('depths') != [1, 2]:
        raise ValueError('Expected the completed original 5-job S6.2 plan; refusing to infer jobs.')
    bp = root / p['baseline_manifest']
    if not bp.is_file() or digest(bp) != p['baseline_manifest_sha256']:
        raise ValueError('Original S6 baseline manifest was changed or is missing.')
    baseline = read_json(bp)
    if baseline.get('status') != 'complete' or baseline.get('job_id') != p['baseline_job_id']:
        raise ValueError('Original S6 baseline is not complete or has mismatched job ID.')
    jobs = [{'kind': 'baseline', 'job_id': baseline['job_id'],
             'manifest_path': relative(root, bp), 'manifest_sha256': digest(bp)}]
    for i in range(1, 5):
        rp = root / 'results/S6_2' / f's62_replicate_{i:02d}.json'
        if not rp.is_file():
            raise FileNotFoundError(f'Missing S6.2 completed receipt {rp}; run all 4 repetitions first.')
        r = read_json(rp)
        if r.get('status') != 'complete' or r.get('replicate') != i or r.get('provider_status') != 'complete':
            raise ValueError(f'S6.2 repeat {i} is not confirmed complete.')
        mp = root / r['manifest_path']
        if not mp.is_file() or digest(mp) != r['manifest_sha256']:
            raise ValueError(f'S6.2 repeat {i} manifest hash mismatch or missing.')
        m = read_json(mp)
        if (m.get('status') != 'complete' or m.get('job_id') != r['job_id'] or
            m.get('input_provenance') != p['input_provenance'] or
            m.get('backend_name') != p['backend_name'] or
            m.get('shots_per_circuit') != p['shots_per_circuit']):
            raise ValueError(f'S6.2 repeat {i} changed backend, input, shots, or job ID.')
        for output in ('measured_summary', 'raw_counts'):
            if not (root / m.get('outputs', {}).get(output, '__missing__')).is_file():
                raise FileNotFoundError(f'Missing S6.2 repeat {i} {output}.')
        jobs.append({'kind': f'rep{i:02d}', 'job_id': r['job_id'],
                     'manifest_path': relative(root, mp), 'manifest_sha256': digest(mp),
                     'receipt_path': relative(root, rp), 'receipt_sha256': digest(rp)})
    if len({j['job_id'] for j in jobs}) != 5:
        raise ValueError('Original five experiment jobs do not have distinct IBM job IDs.')
    return path, p, jobs


def interleaved_schedule() -> list[dict]:
    result = []
    for index in range(1, max(SCENARIO_TARGETS.values()) + 1):
        for scenario in SCENARIOS:
            if index <= SCENARIO_TARGETS[scenario]:
                result.append({'scenario': scenario, 'replicate': index,
                               'slot': f'{scenario}:{index:02d}'})
    assert len(result) == 23
    return result


def load_or_init_plan(root: Path) -> dict:
    s62_path, s62, existing = validate_s62(root)
    plan_path = root / PLAN_REL
    if plan_path.exists():
        plan = read_json(plan_path)
        if (plan.get('stage') != STAGE or plan.get('status') != 'locked' or
            plan.get('source_s62_plan_sha256') != digest(s62_path) or
            plan.get('existing_s62_jobs') != existing or
            plan.get('schedule') != interleaved_schedule()):
            raise ValueError('Locked S6.3 plan differs from the source S6.2 experiment or script. Do not overwrite it.')
        return plan
    h = hashlib.sha256((digest(s62_path) + '|S6.3-28-jobs-v1').encode()).hexdigest()[:12]
    plan = {
        'stage': STAGE, 'status': 'locked', 'plan_id': h, 'created_utc': utc(),
        'source_s62_plan_path': relative(root, s62_path),
        'source_s62_plan_sha256': digest(s62_path),
        'existing_s62_jobs': existing,
        'existing_jobs_count': len(existing),
        'backend_name': s62['backend_name'],
        'universe': s62['universe'], 'decision_date': s62['decision_date'],
        'input_provenance': s62['input_provenance'],
        'depths': [1, 2], 'control': s62['control'],
        'control_seed': s62['control_seed'],
        'shots_per_circuit': s62['shots_per_circuit'],
        'seed_transpiler': s62['seed_transpiler'],
        'optimization_level': s62['optimization_level'],
        'additional_jobs_by_scenario': SCENARIO_TARGETS,
        'additional_jobs_count': 23, 'overall_total_target': 28,
        'schedule_type': 'interleaved_fixed_preregistered',
        'schedule': interleaved_schedule(),
        'design_notes': [
            'The 5 completed S6/S6.2 jobs count toward the L3_T0.001 target of 12 total.',
            'L10_T0.005 and L0_T0 use frozen S5 angles and unchanged S1/S3/S4 data.',
            'Each S6.3 job runs exactly four circuits (p1 main/control and p2 main/control).',
            'Each slot has an immutable receipt; uncertain jobs must be inspected manually.',
            'The order interleaves scenarios to mitigate time/scenario confounding.',
            'Multiple jobs executed rapidly cannot establish cross-day calibration robustness.',
            'Never claim quantum advantage from this eight-ETF demonstration.',
        ],
    }
    save_json(plan_path, plan)
    print(f'Created immutable S6.3 plan: {plan_path}')
    return plan


def receipt_path(root: Path, slot: str) -> Path:
    scenario, number = slot.split(':', 1)
    if scenario not in SCENARIOS or not re.fullmatch(r'\d{2}', number):
        raise ValueError(f'Invalid S6.3 slot ID: {slot}')
    return root / 'results/S6_3/receipts' / f's63_{scenario}_rep{number}.json'


def locate_manifest(root: Path, run_id: str) -> Path | None:
    matches = list((root / 'results/S6').glob(f'*_s6_hardware_{run_id}.json'))
    if len(matches) > 1:
        raise RuntimeError(f'More than one S6 manifest for run_id={run_id}.')
    return matches[0] if matches else None


def check_finished_manifest(root: Path, plan: dict, slot: dict, mpath: Path, *, job_ids: set[str]) -> dict:
    m = read_json(mpath)
    if m.get('status') != 'complete':
        raise RuntimeError(f'Underlying S6 manifest not complete: {mpath} status={m.get("status")}')
    expected_cases = {(slot['scenario'], depth, arm)
                      for depth in (1, 2) for arm in ('main', 'scrambled_cost_control')}
    cases = {(c.get('scenario'), c.get('depth'), c.get('arm')) for c in m.get('cases', [])}
    if (m.get('mode') != 'hardware' or m.get('backend_name') != plan['backend_name'] or
        m.get('input_provenance') != plan['input_provenance'] or
        m.get('shots_per_circuit') != plan['shots_per_circuit'] or
        m.get('seed_transpiler') != plan['seed_transpiler'] or
        m.get('optimization_level') != plan['optimization_level'] or
        m.get('control') != plan['control'] or cases != expected_cases):
        raise RuntimeError(f'S6 output violates locked S6.3 protocol: {mpath}')
    jid = m.get('job_id')
    if not jid or jid in job_ids:
        raise RuntimeError('Missing or reused IBM job ID.')
    for key in ('measured_summary', 'raw_counts'):
        if not (root / m.get('outputs', {}).get(key, '__missing__')).is_file():
            raise FileNotFoundError(f'Job {jid} missing {key}.')
    return m


def reconcile(root: Path, plan: dict) -> tuple[dict[str, str], set[str]]:
    """Recover known-complete manifests; do NOT retry unknown provider submissions."""
    statuses = {}
    ids = {j['job_id'] for j in plan['existing_s62_jobs']}
    for slot in plan['schedule']:
        name = slot['slot']
        rp = receipt_path(root, name)
        if not rp.exists():
            statuses[name] = 'pending'
            continue
        r = read_json(rp)
        if r.get('slot') != name or r.get('plan_id') != plan['plan_id']:
            raise ValueError(f'Receipt not from the current locked plan: {rp}')
        mp = locate_manifest(root, r['run_id'])
        if r.get('status') == 'complete':
            if mp is None or relative(root, mp) != r.get('manifest_path') or digest(mp) != r.get('manifest_sha256'):
                raise RuntimeError(f'Completed receipt has missing/changed manifest: {rp}')
            m = check_finished_manifest(root, plan, slot, mp, job_ids=ids)
            if m['job_id'] != r.get('job_id'):
                raise ValueError(f'Completed receipt job ID mismatch: {rp}')
            ids.add(m['job_id'])
            statuses[name] = 'complete'
            continue
        if mp is not None:
            m = read_json(mp)
            if m.get('status') == 'complete':
                complete = check_finished_manifest(root, plan, slot, mp, job_ids=ids)
                r.update({'status': 'complete', 'recovered_from_manifest': True,
                          'manifest_path': relative(root, mp), 'manifest_sha256': digest(mp),
                          'job_id': complete['job_id'], 'finished_utc': utc()})
                save_json(rp, r)
                ids.add(complete['job_id'])
                statuses[name] = 'complete'
                print(f'Recovered already completed job: {name} / {complete["job_id"]}')
                continue
        # Never make a second provider submission when the first may have submitted.
        raise RuntimeError(f'UNRESOLVED slot {name}: {rp}. No automatic retry. '
                           f'Inspect IBM Platform, job status and S6 manifest before any manual action.')
    return statuses, ids


def command_for(root: Path, plan: dict, slot: dict, run_id: str, account: str | None) -> list[str]:
    cmd = [sys.executable, str(root / 'scripts/run_s6.py'),
           '--root', str(root), '--mode', 'hardware', '--universe', plan['universe'],
           '--date', plan['decision_date'], '--scenarios', slot['scenario'],
           '--depths', '1,2', '--control', plan['control'],
           '--control-seed', str(plan['control_seed']),
           '--seed-transpiler', str(plan['seed_transpiler']),
           '--optimization-level', str(plan['optimization_level']),
           '--shots', str(plan['shots_per_circuit']),
           '--max-hardware-circuits', '4', '--backend', plan['backend_name'],
           '--run-id', run_id, '--confirm-hardware-run']
    if plan['input_provenance'].get('s5_tag'):
        cmd.extend(['--s5-tag', plan['input_provenance']['s5_tag']])
    if account:
        cmd.extend(['--account-name', account])
    return cmd


def validate_locked_inputs(root: Path, plan: dict) -> None:
    if not (root / 'scripts/run_s6.py').is_file():
        raise FileNotFoundError('Existing scripts/run_s6.py missing.')
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'src'))
    from scripts.run_s6 import load_locked_cases
    _, provenance = load_locked_cases(root, plan['universe'], plan['decision_date'],
                                       SCENARIOS, (1, 2),
                                       plan['input_provenance'].get('s5_tag'))
    if provenance != plan['input_provenance']:
        raise RuntimeError('Frozen S1/S3/S4/S5 source fingerprints changed since S6.2. No QPU submission.')


def progress(root: Path, plan: dict, statuses: dict[str, str]) -> None:
    completed = sum(x == 'complete' for x in statuses.values())
    print(f'S6.3: {completed}/23 new jobs completed, {5 + completed}/28 overall. '
          f'Backend={plan["backend_name"]}, 4 circuits/job, {plan["shots_per_circuit"]} shots/circuit.')
    for sid in SCENARIOS:
        n = sum(statuses[j['slot']] == 'complete' for j in plan['schedule'] if j['scenario'] == sid)
        print(f'  {sid:12} {n}/{SCENARIO_TARGETS[sid]} new jobs')
    print('Remaining slots (interleaved): ' + ', '.join(
        j['slot'] for j in plan['schedule'] if statuses[j['slot']] == 'pending'))


def lock_file(root: Path) -> Path:
    return root / 'results/S6_3/s63_runner.lock'


def acquire_lock(root: Path) -> Path:
    path = lock_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f'Another S6.3 runner may be active ({path}). Never run two batches simultaneously. '
                           'If a process crashed, first verify it is not running and then inspect this file.') from exc
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(json.dumps({'started_utc': utc(), 'pid': os.getpid()}))
    return path


def current_completed_time(root: Path, plan: dict) -> datetime | None:
    dates = []
    for slot in plan['schedule']:
        rp = receipt_path(root, slot['slot'])
        if rp.exists():
            r = read_json(rp)
            if r.get('status') == 'complete' and r.get('finished_utc'):
                dates.append(datetime.fromisoformat(r['finished_utc']))
    return max(dates) if dates else None


def wait_if_needed(root: Path, plan: dict, minutes: float) -> None:
    if not minutes:
        return
    last = current_completed_time(root, plan)
    if last is None:
        return
    remaining = minutes * 60 - (datetime.now(timezone.utc) - last).total_seconds()
    if remaining > 0:
        print(f'Inter-job pause: {remaining/60:.1f} minutes until next submission. Ctrl+C safely stops before the next reservation.', flush=True)
        time.sleep(remaining)


def execute(root: Path, plan: dict, candidates: list[dict], args: argparse.Namespace,
            statuses: dict[str, str], ids: set[str]) -> None:
    lock = acquire_lock(root)
    try:
        # Validate all relevant financial input hashes BEFORE any submission.
        validate_locked_inputs(root, plan)
        for step, slot in enumerate(candidates, start=1):
            # Re-check at each job in case user edits S1/S5 while a long batch is running.
            wait_if_needed(root, plan, args.min_gap_minutes)
            validate_locked_inputs(root, plan)
            name = slot['slot']
            rp = receipt_path(root, name)
            if rp.exists():
                raise RuntimeError(f'Receipt already exists: {rp}. Aborting before QPU submission.')
            run_id = (f's63_{plan["plan_id"]}_{slot["scenario"]}_r{slot["replicate"]:02d}_'
                      f'{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}')
            cmd = command_for(root, plan, slot, run_id, args.account_name)
            receipt = {'stage': STAGE, 'plan_id': plan['plan_id'], 'slot': name,
                       'scenario': slot['scenario'], 'replicate': slot['replicate'],
                       'run_id': run_id, 'status': 'attempt_started', 'started_utc': utc(),
                       'backend_name': plan['backend_name'], 'shots_per_circuit': plan['shots_per_circuit'],
                       'estimated_ru_for_job': args.estimated_ru_per_job,
                       'note': 'Write-ahead receipt. An unresolved attempt is NEVER retried automatically.'}
            save_json(rp, receipt)
            print(f'\n[{step}/{len(candidates)}] SUBMITTING real IBM QPU job {name} '
                  f'(estimated {args.estimated_ru_per_job:.3f} RU)', flush=True)
            try:
                completed = subprocess.run(cmd, cwd=root, check=False)
                mp = locate_manifest(root, run_id)
                if completed.returncode != 0:
                    receipt['status'] = 'needs_manual_review'
                    receipt['returncode'] = completed.returncode
                    receipt['manifest_path'] = relative(root, mp) if mp else None
                    if mp:
                        receipt['job_id'] = read_json(mp).get('job_id')
                    receipt['finished_utc'] = utc()
                    save_json(rp, receipt)
                    raise RuntimeError(f'S6 hardware runner returned {completed.returncode} for {name}. '
                                       f'Check IBM job/receipt and do not resubmit automatically.')
                if not mp:
                    raise RuntimeError('Underlying S6 returned success without an S6 manifest. Review manually.')
                m = check_finished_manifest(root, plan, slot, mp, job_ids=ids)
                receipt.update({'status': 'complete', 'returncode': 0,
                                'job_id': m['job_id'], 'finished_utc': utc(),
                                'manifest_path': relative(root, mp),
                                'manifest_sha256': digest(mp),
                                'outputs': m['outputs'],
                                'backend_properties_file': m.get('backend_properties_file')})
                save_json(rp, receipt)
                ids.add(m['job_id'])
                statuses[name] = 'complete'
                print(f'COMPLETED {name}, IBM job {m["job_id"]}. Progress {sum(v == "complete" for v in statuses.values())}/23 new jobs.', flush=True)
            except BaseException:
                # Never delete the write-ahead receipt, even on Ctrl+C.
                raise
        print('\nBatch finished. You can also run python scripts/plot_s6_3_results.py --show to inspect charts.')
        if not args.no_analysis:
            plot_script = root / 'scripts/plot_s6_3_results.py'
            if plot_script.is_file():
                print('Regenerating S6.3 PNG charts and analysis CSVs (offline)...', flush=True)
                rc = subprocess.run([sys.executable, str(plot_script), '--root', str(root), '--no-show'],
                                    cwd=root, check=False).returncode
                if rc != 0:
                    print(f'[PLOT WARNING] Analysis returned {rc}; QPU jobs remain saved. '
                          'Rerun the plotting command separately.', file=sys.stderr)
            else:
                print('[PLOT NOTE] plot_s6_3_results.py not found; charts can be generated later.')
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=ROOT, help='Repository directory')
    p.add_argument('--account-name', default=None, help='Saved IBM Qiskit account name (not an API key)')
    p.add_argument('--confirm-hardware-run', action='store_true', help='Explicitly authorize real provider submissions')
    p.add_argument('--dry-run', action='store_true', help='Preview planned jobs, never contact IBM')
    p.add_argument('--status', action='store_true', help='Show progress, never contact IBM')
    p.add_argument('--no-analysis', action='store_true', help='Skip automatic offline PNG/CSV analysis after completing this batch')
    p.add_argument('--max-jobs', type=int, default=None, help='Submit at most this many jobs in this invocation (default: all remaining)')
    p.add_argument('--only', default=None, help='Comma-separated scenario subset, e.g. L10_T0.005,L0_T0')
    p.add_argument('--slot', default=None, help='Exactly one slot, e.g. L3_T0.001:02')
    p.add_argument('--min-gap-minutes', type=float, default=0.0,
                   help='Wait at least this many minutes between S6.3 completions and next submissions (default: 0)')
    p.add_argument('--estimated-ru-per-job', type=float, default=0.05,
                   help='Estimated, not actual, RU cost per job (default: 0.05 from your previous jobs)')
    p.add_argument('--max-estimated-ru', type=float, default=1.50,
                   help='Estimated cumulative S6.3 RU budget cap (default: 1.5 RU); NOT an IBM quota enforcement')
    args = p.parse_args(argv)
    root = args.root.resolve()
    if args.max_jobs is not None and args.max_jobs < 1:
        p.error('--max-jobs must be >= 1')
    if args.min_gap_minutes < 0 or not 0 < args.estimated_ru_per_job <= args.max_estimated_ru:
        p.error('Invalid gap or RU budget arguments')
    if args.dry_run and args.confirm_hardware_run:
        p.error('Use either --dry-run or --confirm-hardware-run, not both')
    plan = load_or_init_plan(root)
    statuses, ids = reconcile(root, plan)
    progress(root, plan, statuses)
    if args.status:
        return 0
    only = [s.strip() for s in args.only.split(',') if s.strip()] if args.only else list(SCENARIOS)
    if any(s not in SCENARIOS for s in only):
        p.error(f'Unknown --only scenario; choose {",".join(SCENARIOS)}')
    if args.slot and args.slot not in {j['slot'] for j in plan['schedule']}:
        p.error('Unknown slot: use --status to see valid slots')
    candidates = [j for j in plan['schedule']
                  if statuses[j['slot']] == 'pending' and j['scenario'] in only
                  and (args.slot is None or j['slot'] == args.slot)]
    if args.max_jobs is not None:
        candidates = candidates[:args.max_jobs]
    if not candidates:
        print('\nNo pending jobs match the selection. Nothing submitted.')
        return 0
    complete = sum(s == 'complete' for s in statuses.values())
    cumulative_est = (complete + len(candidates)) * args.estimated_ru_per_job
    if cumulative_est > args.max_estimated_ru + 1e-12:
        raise RuntimeError(f'Estimated S6.3 cumulative usage {cumulative_est:.3f} RU exceeds '
                           f'--max-estimated-ru {args.max_estimated_ru:.3f}. No submission.')
    print('\nNEXT SELECTED JOBS (fixed interleaved plan):')
    for i, job in enumerate(candidates, 1):
        print(f'  {i:2}. {job["slot"]} | 4 circuits | 1,024 shots/circuit')
    print(f'Estimated incremental usage: {len(candidates)*args.estimated_ru_per_job:.2f} RU; '
          f'estimated cumulative S6.3 usage after batch: {cumulative_est:.2f} RU.')
    print('This is a local estimate, NOT an IBM quota check or guaranteed charge.')
    if not args.confirm_hardware_run:
        print('\nDRY RUN ONLY. To submit, explicitly add --confirm-hardware-run. No IBM access occurred.')
        return 0
    if args.dry_run:
        return 0
    execute(root, plan, candidates, args, statuses, ids)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f'\n[S6.3 STOPPED] {exc}', file=sys.stderr)
        sys.exit(2)
