"""S6.2 -- run preregistered, independent real-hardware QAOA repetitions.

Run from the repository root:

  python scripts/run_s6_2.py init --repetitions 4
  python scripts/run_s6_2.py status
  python scripts/run_s6_2.py repeat --replicate 1 --account-name Vitor-free-ibm --dry-run
  python scripts/run_s6_2.py repeat --replicate 1 --account-name Vitor-free-ibm --confirm-hardware-run

`init` NEVER connects to IBM. `repeat` without --confirm-hardware-run does NOT
submit a job, and --dry-run displays the command without executing it.
Separate repeats across distinct time windows; each repeat is a separate IBM job.
Use the plotting script in another terminal to monitor and compare experiments.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, content: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.pending')
    temp.write_text(json.dumps(content, indent=2, sort_keys=True, default=str), encoding='utf-8')
    temp.replace(path)


def rel(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def pick_baseline(root: Path, requested: str | None) -> tuple[Path, dict]:
    if requested:
        p = Path(requested)
        if not p.is_absolute():
            p = root / p
        candidates = [p]
    else:
        candidates = sorted((root / 'results' / 'S6').glob('*_s6_hardware_*.json'),
                            key=lambda p: p.stat().st_mtime, reverse=True)
    for p in candidates:
        if not p.is_file():
            continue
        m = json.loads(p.read_text(encoding='utf-8'))
        if m.get('status') != 'complete' or m.get('mode') != 'hardware' or m.get('backend_kind') == 'synthetic sparse local topology':
            continue
        if m.get('input_provenance', {}).get('universe') != 'U8':
            continue
        if not (m.get('backend_name') and m.get('job_id') and m.get('shots_per_circuit')):
            continue
        pair = {(x.get('scenario'), int(x.get('depth', 0)), x.get('arm')) for x in m.get('cases', [])}
        expected = {(sid, p, arm) for sid in ['L3_T0.001'] for p in [1,2]
                    for arm in ['main','scrambled_cost_control']}
        if pair == expected:
            if not all((root / x).is_file() for x in m.get('outputs', {}).values()):
                raise FileNotFoundError(f'Baseline summary or counts missing: {p}')
            return p, m
    raise FileNotFoundError('No complete baseline S6 hardware manifest found for U8/L3_T0.001/p=1,2. '
                            'Use --baseline results/S6/<original>.json')


def plan_file(root: Path) -> Path:
    return root / 'results' / 'S6_2' / 'U8_L3_T0.001_s62_plan.json'


def init_plan(root: Path, baseline: str | None, repetitions: int) -> Path:
    if repetitions < 2 or repetitions > 12:
        raise ValueError('Use 2 to 12 additional independent jobs (four recommended).')
    bp, bm = pick_baseline(root, baseline)
    pp = plan_file(root)
    if pp.exists():
        raise FileExistsError(f'S6.2 plan already exists, refusing to replace: {pp}')
    prov = bm['input_provenance']
    tag = hashlib.sha256((sha256(bp) + bm['job_id']).encode()).hexdigest()[:10]
    plan = {
        'stage': 'S6.2', 'status': 'locked', 'created_utc': now(), 'plan_id': tag,
        'baseline_manifest': rel(root, bp), 'baseline_manifest_sha256': sha256(bp),
        'baseline_job_id': bm['job_id'], 'backend_name': bm['backend_name'],
        'universe': 'U8', 'decision_date': prov['decision_date'],
        'scenarios': ['L3_T0.001'], 'depths': [1, 2],
        'arms': ['main','scrambled_cost_control'],
        'shots_per_circuit': int(bm['shots_per_circuit']),
        'control': bm.get('control', 'scrambled'),
        'control_seed': int(next((e['control_seed'] for e in bm['cases'] if 'control_seed' in e), 20261111)),
        'seed_transpiler': int(bm.get('seed_transpiler',42)),
        'optimization_level': int(bm.get('optimization_level', 1)),
        'input_provenance': prov,
        'repetitions_after_baseline': repetitions,
        'total_jobs_target': 1 + repetitions,
        'same_backend_required': True,
        'separate_jobs': True,
        'no_parameter_retraining': True,
        'notes': [
            'All original S5 angles and financial inputs must remain unchanged.',
            'Run repetitions at different times; each submission forms a separate job-level observation.',
            'Check IBM quota/cost before confirming a job; this script never stores an API token.',
            'Compile with same seed/level/backend, but inspect layout and gate-count changes; identical native ISA is not guaranteed.',
            'Run analysis per job; pooled shots do not substitute for independent between-job replication.',
            'A scrambled-cost control is NOT a uniform noise-floor control.',
        ],
    }
    if plan['control'] != 'scrambled':
        raise ValueError('Baseline must have a scrambled-cost control.')
    write_json(pp, plan)
    return pp


def load_plan(root: Path) -> dict:
    pp=plan_file(root)
    if not pp.is_file():
        raise FileNotFoundError(f'Missing plan: {pp}. Run init first.')
    plan=json.loads(pp.read_text(encoding='utf-8'))
    baseline=root / plan['baseline_manifest']
    if not baseline.is_file() or sha256(baseline) != plan['baseline_manifest_sha256']:
        raise ValueError('Original S6 manifest was modified or removed after plan lock.')
    m=json.loads(baseline.read_text(encoding='utf-8'))
    for k,v in [('backend_name',plan['backend_name']),('job_id',plan['baseline_job_id'])]:
        if m.get(k)!=v:
            raise ValueError(f'Baseline {k} changed after plan lock.')
    return plan


def receipt_path(root: Path, number: int) -> Path:
    return root / 'results' / 'S6_2' / f's62_replicate_{number:02d}.json'


def summarize_completed(root: Path, plan: dict):
    print(f"Baseline IBM job: {plan['baseline_job_id']} | {plan['backend_name']}")
    print(f"Date: {plan['decision_date']} | scenario: {','.join(plan['scenarios'])} | "
          f"p={','.join(map(str,plan['depths']))} | shots/circuit: {plan['shots_per_circuit']}")
    for i in range(1,plan['repetitions_after_baseline']+1):
        rp=receipt_path(root,i)
        if rp.exists():
            r=json.loads(rp.read_text(encoding='utf-8'))
            print(f"  Repeat {i}: {r.get('status','unknown')} | IBM job: {r.get('job_id','not recorded')} | "
                  f"{r.get('started_utc','')}")
        else:
            print(f'  Repeat {i}: not started')


def inspect_output(root: Path, run_id: str) -> tuple[Path | None, dict | None]:
    matches = list((root / 'results' / 'S6').glob(f'*_s6_hardware_{run_id}.json'))
    if len(matches) != 1:
        return None, None
    return matches[0], json.loads(matches[0].read_text(encoding='utf-8'))


def repeat(root: Path, plan: dict, num: int, account_name: str | None,
           confirm: bool, dry_run: bool):
    if num < 1 or num > plan['repetitions_after_baseline']:
        raise ValueError('Replicate index outside locked plan.')
    rp=receipt_path(root, num)
    if rp.exists():
        raise FileExistsError(f'Replicate {num} already has an attempt receipt ({rp}). '
                              'Inspect it and the provider before considering any retry.')
    run_id = f"s62_{plan['plan_id']}_rep{num:02d}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    cmd = [sys.executable, str(root / 'scripts' / 'run_s6.py'),
           '--root', str(root), '--mode','hardware','--universe',plan['universe'],
           '--date',plan['decision_date'],
           '--scenarios',','.join(plan['scenarios']),
           '--depths',','.join(map(str,plan['depths'])),
           '--control',plan['control'], '--control-seed',str(plan['control_seed']),
           '--seed-transpiler',str(plan['seed_transpiler']),
           '--optimization-level',str(plan['optimization_level']),
           '--shots',str(plan['shots_per_circuit']),
           '--backend',plan['backend_name'],
           '--run-id',run_id]
    if plan['input_provenance'].get('s5_tag'):
        cmd += ['--s5-tag',plan['input_provenance']['s5_tag']]
    if account_name:
        cmd += ['--account-name',account_name]
    if confirm:
        cmd += ['--confirm-hardware-run']
    if dry_run or not confirm:
        print('DRY RUN: no IBM jobs will be submitted.\n')
        print(' '.join(f'"{v}"' if ' ' in v else v for v in cmd))
        if not confirm:
            print('\nTo submit a real QPU job, explicitly add --confirm-hardware-run.')
        return
    # Lock current inputs before allowing run_s6 to connect to the QPU.
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'src'))
    from scripts.run_s6 import load_locked_cases
    _, prov = load_locked_cases(root,plan['universe'],plan['decision_date'],
                                tuple(plan['scenarios']),tuple(plan['depths']),
                                plan['input_provenance'].get('s5_tag'))
    if prov != plan['input_provenance']:
        raise ValueError('Financial inputs or S5 angles changed since the baseline run; refusing to submit.')
    receipt = {'stage':'S6.2','plan_id':plan['plan_id'],'replicate':num,
               'status':'attempt_started','started_utc':now(),
               'run_id':run_id,'backend_name':plan['backend_name'],
               'baseline_job_id':plan['baseline_job_id'],
               'note':'Receipt is written BEFORE any possible provider submission to prevent accidental duplicates.'}
    write_json(rp,receipt)
    try:
        proc=subprocess.run(cmd, cwd=root, check=False)
        mp,m = inspect_output(root,run_id)
        receipt['returncode']=int(proc.returncode)
        if mp is not None:
            receipt['manifest_path']=rel(root,mp)
            receipt['manifest_sha256']=sha256(mp)
            receipt['job_id']=m.get('job_id')
            receipt['provider_status']=m.get('status')
            receipt['outputs']=m.get('outputs',{})
        receipt['status']='complete' if proc.returncode==0 and m and m.get('status')=='complete' else 'needs_reconciliation'
        receipt['finished_utc']=now()
        write_json(rp,receipt)
        if receipt['status']!='complete':
            raise RuntimeError('S6 repetition did not complete cleanly; inspect receipt and IBM job ID. Do NOT rerun blindly.')
        print(f"S6.2 replicate {num} complete: IBM job {receipt['job_id']}")
    except BaseException as exc:
        if receipt.get('status')=='attempt_started':
            mp,m=inspect_output(root,run_id)
            receipt.update({'status':'needs_reconciliation','finished_utc':now(),
                            'manifest_path':rel(root,mp) if mp else None,
                            'job_id':m.get('job_id') if m else None})
            write_json(rp,receipt)
        raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action',choices=['init','repeat','status'])
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--baseline',help='Original complete S6 hardware manifest path (init only)')
    p.add_argument('--repetitions',type=int,default=4,help='Number of NEW jobs, in addition to baseline (default 4)')
    p.add_argument('--replicate',type=int,help='Repeat number: 1, 2, ..., repetitions')
    p.add_argument('--account-name',help='Saved IBM account name, never token')
    p.add_argument('--confirm-hardware-run',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args(argv)
    root=args.root.resolve()
    if args.action=='init':
        pp=init_plan(root,args.baseline,args.repetitions)
        print(f'Locked protocol created: {pp}\nThis command did not access IBM Quantum.')
        summarize_completed(root,load_plan(root))
    elif args.action=='status':
        summarize_completed(root,load_plan(root))
    else:
        if args.replicate is None:
            p.error('--replicate N is required for repeat')
        repeat(root,load_plan(root),args.replicate,args.account_name,args.confirm_hardware_run,args.dry_run)

if __name__=='__main__':
    main()
