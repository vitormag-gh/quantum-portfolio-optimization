"""S7.2 post-hoc portfolio-objective ablation: resumable, auditable IBM QPU batch.

Works with the existing QPO S1--S6 code, WITHOUT replacing those files.
No QPU access until --confirm-hardware-run; --dry-run trains S5 angles on
LOCAL CPU (if needed) and prints a locked plan.  --max-jobs selects batch size.

Examples:
    python scripts/run_s7_2.py --dry-run
    python scripts/run_s7_2.py --status
    python scripts/run_s7_2.py --account-name Vitor-free-ibm --max-jobs 1 --confirm-hardware-run
    python scripts/run_s7_2.py --account-name Vitor-free-ibm --max-jobs 4 --confirm-hardware-run

IMPORTANT: A 4,096-shot, 9-PUB job is NOT priced as a prior 1,024-shot,
4-PUB job. Estimate from actual returned usage, not the old 0.05 RU assumption.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))

import numpy as np
import pandas as pd
from scripts import run_s5, run_s6
from qpo.qaoa_simulation import to_qiskit_circuit, ideal_probabilities
from qpo.qaoa_hardware import (
    qiskit_statevector_crosscheck, clean_counts, count_summary,
    scrambled_cost_problem,
)
from qpo.qubo_ising import IsingModel
from qpo.qaoa_simulation import make_problem

STAGE='S7.2'
TAG='s72_ablation_v1'
SCENARIOS=('L3_T0.001','L3_T0','L10_T0.001','L0_T0.001')
DEPTHS=(1,2,3,4)
REPS=4
PINS=(7,6,8,5,17,4,3,2)  # S6 baseline p1 logical-q0..q7 initial physical map
BACKEND='ibm_marrakesh'
UNIVERSE='U8'
DATE='2025-12-31'
PLAN_REL=Path('results/S7_2/s72_plan.json')


def now():return datetime.now(timezone.utc).isoformat()
def digest(path:Path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write_json(path:Path, val):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.pending')
    tmp.write_text(json.dumps(val,indent=2,sort_keys=True,default=str),encoding='utf8')
    tmp.replace(path)
def read_json(path):return json.loads(path.read_text(encoding='utf8'))
def rel(root,path):return path.resolve().relative_to(root.resolve()).as_posix()
def schedule():
    return [{'slot':f'{sid}:{k:02d}', 'scenario':sid,'repetition':k}
            for k in range(1,REPS+1) for sid in SCENARIOS]

def s5_paths(root):
    stem=f'{UNIVERSE}_{DATE}_{TAG}'
    return (root/'results/S5'/f'{stem}_s5_manifest.json',
            root/'results/S5'/f'{stem}_s5_best_angles.npz')

def prepare_s5(root, *, restarts=4, budget=128, seed=20261116):
    mf, af=s5_paths(root)
    if mf.exists()!=af.exists():raise RuntimeError('Partial S7.2 S5 training files. Inspect before retrying.')
    if not mf.exists():
        print('[LOCAL CPU] Training S7.2 QAOA p=1..4 on the four financial scenarios.',flush=True)
        print('[LOCAL CPU] This consumes no IBM Quantum resource units.',flush=True)
        run_s5.run_s5(root=root,universe=UNIVERSE,decision_date=DATE,
                      depths=DEPTHS,scenarios=SCENARIOS,restarts=restarts,
                      budget=budget,shots=4096,seed=seed,run_tag=TAG)
    cases,provenance=run_s6.load_locked_cases(root,UNIVERSE,DATE,SCENARIOS,DEPTHS,TAG)
    if len(cases)!=len(SCENARIOS)*len(DEPTHS):raise ValueError('Incomplete locked S5 experiment')
    return mf,af,provenance

def init_plan(root,shots=4096, *, restarts=4, budget=128, seed=20261116):
    path=root/PLAN_REL
    if path.is_file():
        plan=read_json(path)
        if plan.get('stage')!=STAGE or plan.get('status')!='locked' or plan.get('schedule')!=schedule():
            raise RuntimeError('Invalid/different locked S7.2 plan; no execution.')
        if int(shots)!=int(plan['shots_per_circuit']):
            raise RuntimeError(f'Experiment is locked to {plan["shots_per_circuit"]} shots. Do not change a preregistered plan.')
        validate(root,plan)
        return plan
    mf,af,provenance=prepare_s5(root,restarts=restarts,budget=budget,seed=seed)
    if shots<1024 or shots>8192:raise ValueError('S7.2 shots must be between 1024 and 8192.')
    plan={
        'stage':STAGE,'status':'locked','created_utc':now(),
        'project':'QAOA portfolio optimization','role':'POST-HOC ROBUSTNESS; separate from original 28 jobs',
        'universe':UNIVERSE,'date':DATE,'backend_name':BACKEND,
        'scenario_order':list(SCENARIOS),'scenario_guide':{
            'L3_T0.001':'matched reference, lambda=3 tau=0.001',
            'L3_T0':'tau ablation versus matched reference',
            'L10_T0.001':'lambda change versus matched reference',
            'L0_T0.001':'remove covariance/ZZ versus matched reference',
        },
        'depths':list(DEPTHS), 'repeats_per_scenario':REPS,
        'shots_per_circuit':shots,
        'arms':['main','scrambled_cost_control','uniform_reference_at_p1'],
        'pubs_per_job':2*len(DEPTHS)+1,
        'initial_physical_qubits_q0_to_q7':list(PINS),
        'source_pin':'Original 2026-11-12 ibm_marrakesh S6 baseline p1 initial layout',
        'transpiler_seed':42,'optimization_level':1,'control_seed':20261111,
        's5_tag':TAG,'source_provenance':provenance,
        's5_manifest_path':rel(root,mf),'s5_manifest_sha256':digest(mf),
        's5_angles_path':rel(root,af),'s5_angles_sha256':digest(af),
        'training_restarts':restarts,'training_budget':budget,'training_seed':seed,
        'schedule':schedule(),
        'notes':['Original 28-job primary experiment is never modified.',
                 'All 9 PUBs use fixed initial logical->physical qubit assignment.',
                 'Routing may still change intermediate and final physical wires; save ISA QPY.',
                 'Uniform reference has zero Ising cost and may compile to shallow/no-2q gates; NOT noise matched.',
                 'S5 parameters are optimized on noiseless local statevector and then frozen on hardware.',
                 'Shots, depth and PUB count differ from S6/S6.3, so do NOT pool these jobs with the 28-job primary sample.',
                 'Repeated jobs across days are preferred. Do not interpret consecutive jobs as independent calibrations.',
                 'QPU use is NOT predicted reliably by old 0.05 RU/job estimate.'],
    }
    plan['plan_id']=hashlib.sha256(json.dumps({k:v for k,v in plan.items() if k not in ('created_utc','notes')},sort_keys=True).encode()).hexdigest()[:12]
    write_json(path,plan)
    print(f'Locked S7.2 plan: {path}')
    return plan

def validate(root,plan):
    if plan.get('stage')!=STAGE or plan.get('scenario_order')!=list(SCENARIOS) or plan.get('depths')!=list(DEPTHS):
        raise RuntimeError('S7.2 configuration changed since plan locking')
    mf,af=s5_paths(root)
    for file,expected in [(mf,plan['s5_manifest_sha256']),(af,plan['s5_angles_sha256'])]:
        if not file.is_file() or digest(file)!=expected:
            raise RuntimeError(f'Locked S5 file missing or modified: {file}')
    _,provenance=run_s6.load_locked_cases(root,UNIVERSE,DATE,SCENARIOS,DEPTHS,TAG)
    if provenance!=plan['source_provenance']:
        raise RuntimeError('Financial or optimization source files changed since locking')

def path_for(root,slot):
    name,ind=slot.split(':')
    if name not in SCENARIOS or not (ind.isdigit() and 1<=int(ind)<=REPS):
        raise ValueError('Unknown slot '+slot)
    return root/'results/S7_2/receipts'/f'{name}_repeat_{int(ind):02d}.json'

def verify_complete(root,plan,receipt,all_ids):
    if receipt.get('status')!='complete':raise RuntimeError('Job not complete')
    mp=root/receipt['manifest_path']
    if digest(mp)!=receipt['manifest_sha256']:raise RuntimeError('Completed job manifest changed')
    m=read_json(mp)
    if m.get('status')!='complete' or m.get('job_id')!=receipt['job_id']:
        raise RuntimeError('Job receipt and manifest disagree')
    if m.get('shots_per_circuit')!=plan['shots_per_circuit'] or m.get('backend_name')!=plan['backend_name']:
        raise RuntimeError('Locked backend or shots changed')
    jid=m['job_id']
    if jid in all_ids:raise RuntimeError(f'Duplicate IBM job ID {jid}')
    for key in ('summary','counts','raw_by_pub'):
        p=root/m['outputs'][key]
        if not p.is_file():raise FileNotFoundError(p)
    if len(m['cases'])!=plan['pubs_per_job']:
        raise RuntimeError('Unexpected circuit count')
    return jid

def reconcile(root,plan):
    ids=set();statuses={};unknown=[]
    for entry in plan['schedule']:
        slot=entry['slot'];rp=path_for(root,slot)
        if not rp.is_file():statuses[slot]='pending';continue
        r=read_json(rp)
        if r.get('slot')!=slot or r.get('plan_id')!=plan['plan_id']:
            raise RuntimeError(f'Receipt does not belong to locked experiment: {rp}')
        if r.get('status')=='complete':
            ids.add(verify_complete(root,plan,r,ids));statuses[slot]='complete';continue
        mp=root/'results/S7_2/jobs'/f'{r["run_id"]}.json'
        if mp.exists() and read_json(mp).get('status')=='complete':
            m=read_json(mp);r.update({'status':'complete','job_id':m['job_id'],
                                     'manifest_path':rel(root,mp),'manifest_sha256':digest(mp),
                                     'recovered_utc':now()})
            write_json(rp,r)
            ids.add(verify_complete(root,plan,r,ids));statuses[slot]='complete';continue
        statuses[slot]='unresolved';unknown.append(slot)
    return statuses,unknown

def uniform_problem(problem):
    original=problem.ising
    return make_problem(IsingModel(0.,np.zeros_like(original.fields),np.zeros_like(original.couplings),original.tickers))

def train_uniform_check(problem,angles):
    # With an all-zero cost operator, any QAOA depth represents a uniform basis-state distribution.
    p=ideal_probabilities(uniform_problem(problem),angles,depth=1)
    if np.max(np.abs(p-1/len(p)))>1e-12:raise AssertionError('Uniform control fails ideal check')

def compile_cases(root,plan,backend,scenario,out_stem):
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit import qpy
    cases,prov=run_s6.load_locked_cases(root,UNIVERSE,DATE,(scenario,),DEPTHS,TAG)
    raw_circuits=[];entries=[];refs={}
    for case in cases:
        problem,angles,depth=case['problem'],case['angles'],case['depth']
        check=qiskit_statevector_crosscheck(problem,angles,depth,tolerance=1e-10)
        refs[depth]=case
        for arm in ('main','scrambled_cost_control'):
            program=problem if arm=='main' else scrambled_cost_problem(problem,seed=plan['control_seed'])
            if arm=='scrambled_cost_control':qiskit_statevector_crosscheck(program,angles,depth,tolerance=1e-10)
            q=to_qiskit_circuit(program,angles,depth=depth,measure=True)
            raw_circuits.append(q)
            entries.append({'depth':depth,'scenario':scenario,'arm':arm,'angles':list(map(float,angles)),
                            'ideal_probability_exact_optimum':float(ideal_probabilities(program,angles,depth=depth)[list(case['optimum_indices'])].sum()),
                            'qiskit_crosscheck':check if arm=='main' else None})
    # An additional diagnostic readout/uniform control at the p1 angles (NOT same-shape/noise matched).
    case=refs[1]
    train_uniform_check(case['problem'],case['angles'])
    uni=uniform_problem(case['problem'])
    qiskit_statevector_crosscheck(uni,case['angles'],1,tolerance=1e-10)
    raw_circuits.append(to_qiskit_circuit(uni,case['angles'],depth=1,measure=True))
    entries.append({'depth':1,'scenario':scenario,'arm':'uniform_reference_at_p1',
                    'angles':list(map(float,case['angles'])),
                    'ideal_probability_exact_optimum':len(case['optimum_indices'])/(2**case['problem'].n),
                    'note':'Intended uniform-state readout control; not gate/depth matched.'})
    pm=generate_preset_pass_manager(backend=backend,optimization_level=plan['optimization_level'],
                                    seed_transpiler=plan['transpiler_seed'],initial_layout=plan['initial_physical_qubits_q0_to_q7'])
    compiled=pm.run(raw_circuits)
    if not isinstance(compiled,list): compiled=[compiled]
    if len(compiled)!=len(raw_circuits):raise RuntimeError('Transpiler circuit count mismatch')
    qpy_dir=root/'results/S7_2/isa_circuits';qpy_dir.mkdir(parents=True,exist_ok=True)
    for i,(logical,isa,meta) in enumerate(zip(raw_circuits,compiled,entries)):
        # Explicitly verify the intended initial layout survived every compilation.
        vmap=isa.layout.initial_layout.get_virtual_bits()
        observed=[int(vmap[logical.qubits[j]]) for j in range(problem.n)]
        if observed != plan['initial_physical_qubits_q0_to_q7']:
            raise RuntimeError(f'Unexpected initial logical/physical map: {observed}')
        qfile=qpy_dir/f'{out_stem}_pub{i:02d}.qpy'
        with qfile.open('wb') as f:qpy.dump(isa,f)
        meta['isa_qpy_path']=rel(root,qfile)
        meta['isa_qpy_sha256']=digest(qfile)
        meta['transpiled_depth']=int(isa.depth())
        meta['transpiled_size']=int(isa.size())
        meta['native_2q_gates']=sum(len(x.qubits)==2 for x in isa.data)
        meta['initial_layout_q0_to_q7']=observed
        meta['final_index_layout']=isa.layout.final_index_layout(filter_ancillas=True)
        print(f'  {scenario:<13} p={meta["depth"]} {meta["arm"]:<24} '
              f'depth={meta["transpiled_depth"]:4d} 2q={meta["native_2q_gates"]:4d}',flush=True)
    main2q={x['depth']:x['native_2q_gates'] for x in entries if x['arm']=='main'}
    if scenario not in ('L0_T0.001',) and main2q[4]<=main2q[2]:
        raise RuntimeError(f'Deep QAOA p=4 circuit did not increase two-qubit gate count vs p=2: {main2q}')
    return compiled,entries,refs,prov

def submit_one(root,plan,entry,account):
    slot=entry['slot'];rp=path_for(root,slot)
    if rp.exists():raise RuntimeError(f'Refusing second submission for {slot}')
    run_id='s72_'+plan['plan_id']+'_'+slot.replace(':','_')+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    mp=root/'results/S7_2/jobs'/f'{run_id}.json'
    receipt={'stage':STAGE,'plan_id':plan['plan_id'],'slot':slot,'scenario':entry['scenario'],
             'run_id':run_id,'status':'attempt_started','started_utc':now(),
             'note':'Write-ahead receipt; NEVER delete this to retry without provider audit.'}
    write_json(rp,receipt)
    manifest={'stage':STAGE,'status':'preparing','run_id':run_id,'slot':slot,
              'backend_name':plan['backend_name'],'shots_per_circuit':plan['shots_per_circuit'],
              'plan_id':plan['plan_id'],'created_utc':now(),'cases':[]}
    write_json(mp,manifest)
    try:
        # Avoid new account creation: use already saved local Qiskit account.
        from qiskit_ibm_runtime import QiskitRuntimeService
        service=QiskitRuntimeService(name=account) if account else QiskitRuntimeService()
        backend=service.backend(plan['backend_name'])
        if backend.num_qubits < 8:raise RuntimeError('Backend has insufficient qubits')
        print(f'IBM backend: {backend.name}, physical pins {plan["initial_physical_qubits_q0_to_q7"]}')
        compiled,entries,cases,provenance=compile_cases(root,plan,backend,entry['scenario'],run_id)
        if len(compiled)!=plan['pubs_per_job']:raise RuntimeError('Unexpected circuit count')
        manifest.update({'cases':entries,'input_provenance':provenance,'compiled_utc':now(),
                         'status':'compiled','circuit_count':len(compiled)})
        # Capture immutable backend properties as-of compilation when offered by SDK.
        try:
            props=backend.properties()
            if props is not None:
                p=root/'results/S7_2/backend_snapshots'/f'{run_id}.json'
                write_json(p,props.to_dict())
                manifest.update({'backend_properties_file':rel(root,p),'backend_properties_sha256':digest(p)})
        except (AttributeError,ValueError,TypeError,OSError) as ex:
            manifest['backend_properties_note']=f'Unavailable: {type(ex).__name__}'
        write_json(mp,manifest)
        sampler=run_s6._sampler_class()(mode=backend)
        print(f'SUBMITTING {slot}: {len(compiled)} circuits × {plan["shots_per_circuit"]} shots to IBM QPU',flush=True)
        # Never call provider with dry_run=False until the caller explicitly confirmed submission.
        job=sampler.run(compiled,shots=plan['shots_per_circuit'])
        manifest.update({'job_id':str(job.job_id()),'submitted_utc':now(),'status':'submitted'})
        write_json(mp,manifest)
        receipt.update({'job_id':manifest['job_id'],'status':'submitted','submitted_utc':now()})
        write_json(rp,receipt)
        result=job.result()
        if len(result)!=len(compiled):raise RuntimeError('IBM result PUB count mismatch')
        pubs=[clean_counts(x.data.meas.get_counts(),8) for x in result]
        rawfile=root/'results/S7_2/raw_by_pub'/f'{run_id}.json'
        write_json(rawfile,{'job_id':manifest['job_id'],'pubs':[
            {'pub_index':i,'scenario':meta['scenario'],'depth':meta['depth'],
             'arm':meta['arm'],'qiskit_counts':ct}
            for i,(meta,ct) in enumerate(zip(entries,pubs))]})
        manifest['raw_by_pub_sha256']=digest(rawfile)
        manifest['status']='raw_saved';write_json(mp,manifest)
        records=[];bitrecords=[]
        for i,(meta,ct) in enumerate(zip(entries,pubs)):
            ref=cases[meta['depth']]
            cost=(scrambled_cost_problem(ref['problem'],seed=plan['control_seed'])
                  if meta['arm']=='scrambled_cost_control' else
                  uniform_problem(ref['problem']) if meta['arm']=='uniform_reference_at_p1'
                  else ref['problem'])
            statistics=count_summary(ref['problem'],ct,ref['optimum_indices'],
                                     provenance['previous_bits'],ref['angles'],ref['depth'],
                                     circuit_problem=cost)
            records.append({'pub_index':i,'job_id':manifest['job_id'],
                            'scenario':meta['scenario'],'depth':meta['depth'],'arm':meta['arm'],
                            **statistics})
            for bits,n in ct.items():
                bitrecords.append({'pub_index':i,'job_id':manifest['job_id'],
                                   'scenario':meta['scenario'],'depth':meta['depth'],'arm':meta['arm'],
                                   'qiskit_bitstring':bits,'ticker_order_bits':bits[::-1],'counts':n})
        sd=root/'results/S7_2/results';sd.mkdir(parents=True,exist_ok=True)
        sp=sd/f'{run_id}_measured_summary.csv';cp=sd/f'{run_id}_raw_counts.csv'
        pd.DataFrame(records).to_csv(sp,index=False,float_format='%.17g')
        pd.DataFrame(bitrecords).to_csv(cp,index=False)
        ru=None
        try:
            ru=job.usage(resource_units=True)
            if isinstance(ru,dict): ru=ru.get('resource_units') or ru.get('usage')
            if ru is not None:ru=float(ru)
        except (AttributeError,TypeError,ValueError):pass
        manifest.update({'status':'complete','completed_utc':now(),
                         'actual_resource_units':ru,
                         'outputs':{'summary':rel(root,sp),'counts':rel(root,cp),'raw_by_pub':rel(root,rawfile)}})
        write_json(mp,manifest)
        receipt.update({'status':'complete','job_id':manifest['job_id'],
                        'manifest_path':rel(root,mp),'manifest_sha256':digest(mp),
                        'completed_utc':now(),'actual_resource_units':ru})
        write_json(rp,receipt)
        print(f'COMPLETED {slot}; job={manifest["job_id"]}; actual RU={ru if ru is not None else "not reported"}')
        return ru
    except BaseException as exc:
        try:
            manifest.update({'status':'failed_after_submission' if manifest.get('job_id') else 'preflight_failed',
                             'error':repr(exc),'error_traceback':traceback.format_exc()[-3000:],
                             'failed_utc':now()})
            write_json(mp,manifest)
            receipt.update({'status':'needs_manual_review','job_id':manifest.get('job_id'),
                            'error':repr(exc),'failed_utc':now()})
            write_json(rp,receipt)
        except Exception:pass
        raise

def summary(root,plan,statuses,unresolved):
    counts=Counter(statuses.values());print(f'S7.2: {counts["complete"]}/16 completed, {counts["pending"]} pending, {len(unresolved)} unresolved')
    for s in SCENARIOS:
        print(f'  {s:<13}: {sum(statuses[f"{s}:{k:02d}"]=="complete" for k in range(1,REPS+1))}/{REPS}')
    if unresolved:print('UNRESOLVED:',', '.join(unresolved))

def estimates(pubs,shots):
    # IBM's simplified public formula (not an invoice or a bound).
    return (2+0.00035*pubs*shots)/60

def run(argv=None):
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root',type=Path,default=PROJECT)
    ap.add_argument('--dry-run',action='store_true',help='Prepare frozen local S5 and preview batch; never access IBM')
    ap.add_argument('--status',action='store_true',help='Report plan/job status; no hardware')
    ap.add_argument('--account-name',help='Previously saved IBM Quantum account (no tokens stored)')
    ap.add_argument('--confirm-hardware-run',action='store_true',help='Explicitly authorize one or more billable QPU jobs')
    ap.add_argument('--max-jobs',type=int,default=None,help='At most this many new IBM jobs in this invocation')
    ap.add_argument('--only',help='Run only these scenario IDs, comma-separated')
    ap.add_argument('--slot',help='Run only a specific slot, e.g. L3_T0.001:01')
    ap.add_argument('--shots',type=int,default=4096,help='Locked from initial --dry-run; 4096 default, max 8192')
    ap.add_argument('--min-gap-minutes',type=float,default=0.,help='Minimum between completed QPU jobs (no claimed calibration guarantee)')
    ap.add_argument('--max-estimated-ru',type=float,default=5.5,help='Total S7.2 projected RU cap; estimate only')
    ap.add_argument('--restarts',type=int,default=4,help='S5 local COBYLA restarts per scenario/depth')
    ap.add_argument('--budget',type=int,default=128,help='S5 local COBYLA evaluations per restart')
    args=ap.parse_args(argv);root=args.root.resolve()
    if args.max_jobs is not None and args.max_jobs<1:ap.error('--max-jobs must be >=1')
    if args.min_gap_minutes<0 or args.max_estimated_ru<=0:ap.error('Invalid gap/RU values')
    if args.shots<1024 or args.shots>8192:ap.error('--shots must be 1024..8192')
    if args.confirm_hardware_run and args.dry_run:ap.error('Cannot use --dry-run and --confirm-hardware-run together')
    if args.status:
        path=root/PLAN_REL
        if not path.exists():print('S7.2 plan not initialized. Run --dry-run first.');return 0
        plan=read_json(path);status,unresolved=reconcile(root,plan);summary(root,plan,status,unresolved);return 0
    plan=init_plan(root,args.shots,restarts=args.restarts,budget=args.budget)
    statuses,unresolved=reconcile(root,plan)
    summary(root,plan,statuses,unresolved)
    if unresolved:
        raise RuntimeError('Unresolved QPU receipt(s) block automatic continuation. Inspect IBM job and local manifest.')
    only=tuple(s.strip() for s in args.only.split(',') if s.strip()) if args.only else SCENARIOS
    if any(s not in SCENARIOS for s in only):ap.error('Unknown scenario in --only')
    if args.slot and args.slot not in {x['slot'] for x in plan['schedule']}:ap.error('Unknown --slot')
    selected=[x for x in plan['schedule'] if statuses[x['slot']]=='pending' and x['scenario'] in only and
              (args.slot is None or args.slot==x['slot'])]
    if args.max_jobs is not None:selected=selected[:args.max_jobs]
    print('\nUPCOMING JOBS:')
    for e in selected:print(f'   {e["slot"]}: {plan["pubs_per_job"]} PUBs × {plan["shots_per_circuit"]} shots')
    est_each=estimates(plan['pubs_per_job'],plan['shots_per_circuit'])
    expected_total=(sum(v=='complete' for v in statuses.values())+len(selected))*est_each
    print(f'Approx. IBM public timing formula: {est_each:.3f} RU/job, {expected_total:.2f} RU for completed+selected; not a guaranteed bound.')
    print('Actual usage may be higher, especially for deep circuits; check IBM instance quota.')
    if expected_total > args.max_estimated_ru:
        raise RuntimeError(f'Estimated budget {expected_total:.2f} RU exceeds --max-estimated-ru {args.max_estimated_ru:.2f}.')
    if not args.confirm_hardware_run:
        print('DRY RUN/PLAN ONLY — no IBM submission. Add --confirm-hardware-run explicitly.');return 0
    if not selected:print('No pending matching jobs.');return 0
    lock=root/'results/S7_2/s72_runner.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError as ex:raise RuntimeError('Runner lock exists; never start simultaneous executions. Verify no active process before cleanup.') from ex
    with os.fdopen(fd,'w') as f:f.write(f'{now()} PID={os.getpid()}')
    try:
        for i,entry in enumerate(selected,1):
            validate(root,plan)
            last_times=[]
            for s in plan['schedule']:
                rp=path_for(root,s['slot'])
                if rp.exists():
                    r=read_json(rp)
                    if r.get('status')=='complete' and r.get('completed_utc'):
                        last_times.append(datetime.fromisoformat(r['completed_utc']))
            if last_times and args.min_gap_minutes:
                elapsed=(datetime.now(timezone.utc)-max(last_times)).total_seconds()
                remaining=60*args.min_gap_minutes-elapsed
                if remaining>0:
                    print(f'Pausing {remaining/60:.1f} min before {entry["slot"]}; Ctrl+C stops before submission.',flush=True)
                    time.sleep(remaining)
            print(f'\n[{i}/{len(selected)}] {entry["slot"]}',flush=True)
            actual_ru=submit_one(root,plan,entry,args.account_name)
            if actual_ru is not None:
                completed_actual=[]
                for r in (root/'results/S7_2/receipts').glob('*.json'):
                    record=read_json(r)
                    if record.get('status')=='complete' and record.get('actual_resource_units') is not None:
                        completed_actual.append(float(record['actual_resource_units']))
                used=sum(completed_actual)
                pending_count=sum(1 for x in plan['schedule'] if not path_for(root,x['slot']).exists())
                projected=used+pending_count*actual_ru
                print(f'RU monitor: observed consumed={used:.3f}, projected if future jobs similar={projected:.3f} RU')
                if projected>args.max_estimated_ru:
                    print('STOP: projected usage exceeds local cap; inspect IBM quota. No next job submitted.')
                    break
    finally: lock.unlink(missing_ok=True)
    print('\nRun python scripts/plot_s7_2.py to generate figures without blocking windows.')
    return 0

if __name__=='__main__':
    try:sys.exit(run())
    except (RuntimeError,ValueError,FileNotFoundError) as e:
        print(f'[S7.2 STOPPED] {e}',file=sys.stderr);sys.exit(2)
