"""S7.3: IBM hardware noise amplification on frozen S7.2 ISA QAOA circuits.

NO external action unless --confirm-hardware-run is supplied. Uses saved QPY circuits;
folds native two-qubit gates *after* compilation, with NO subsequent transpilation.

Examples (from repository root):
  python scripts/run_s7_3.py --prepare
  python scripts/run_s7_3.py --status
  python scripts/run_s7_3.py --account-name Vitor-free-ibm --available-ru 6 --confirm-hardware-run
  python scripts/run_s7_3.py --account-name Vitor-free-ibm --available-ru 6 --confirm-hardware-run --max-jobs 3

IMPORTANT: ~5 minutes is QPU usage across hundreds of thousands of executions,
not a single five-minute coherent circuit. Real usage may exceed estimates.
Never delete an unresolved receipt; inspect IBM job first.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib, json, math, os, random, sys, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('results/S7_3')
SCENARIO = 'L3_T0.001'
BACKEND = 'ibm_marrakesh'
DEPTHS = (1,4)
FACTORS = (1,3,5)
BLOCKS = 3
REPEATS = 12
SHOTS = 4096
OPT_BITS = '10100000'  # locked S4 exact optimum, ETF/ticker order
MAX_LOCAL_ESTIMATE_RU = 5.7  # not a provider limit


def stamp(): return datetime.now(timezone.utc).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.pending')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str),encoding='utf-8')
    tmp.replace(path)
def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def rel(root,path): return str(Path(path).resolve().relative_to(root.resolve())).replace('\\','/')
def estimate_ru(blocks=BLOCKS,repeats=REPEATS,shots=SHOTS):
    # Public quick estimate: 2s/job + 0.00035s per execution; deep circuit timing can exceed it.
    pubs=len(DEPTHS)*len(FACTORS)*repeats
    return blocks*(2+0.00035*pubs*shots)/60

def original_manifest(root):
    rp=root/'results/S7_2/receipts'/f'{SCENARIO}_repeat_01.json'
    if not rp.is_file(): raise FileNotFoundError(f'Expected completed S7.2 reference receipt: {rp}')
    r=read_json(rp)
    if r.get('status')!='complete': raise RuntimeError('S7.2 reference receipt is not complete')
    mp=root/r['manifest_path']
    if sha(mp)!=r['manifest_sha256']: raise RuntimeError('S7.2 manifest SHA mismatch')
    m=read_json(mp)
    if m.get('backend_name') != BACKEND or m.get('status')!='complete':
        raise RuntimeError('Reference backend/status changed')
    cases={int(c['depth']):c for c in m['cases'] if c['arm']=='main' and int(c['depth']) in DEPTHS}
    if set(cases)!=set(DEPTHS):raise RuntimeError('Missing p=1/p=4 main circuits in S7.2')
    for d,c in cases.items():
        p=root/c['isa_qpy_path']
        if sha(p)!=c['isa_qpy_sha256']:raise RuntimeError(f'S7.2 QPY SHA mismatch at p={d}')
    return mp,m,cases

def native_count(qc):
    return sum(len(ci.qubits)==2 for ci in qc.data)

def fold_qpy(source, factor):
    """Repeat G, G^-1, G after ISA compilation; no optimization pass afterward.
    Only accepts native self-inverse 2q gates to keep the ISA gate alphabet identical.
    """
    if factor not in FACTORS:raise ValueError('Only odd fold factors 1/3/5 allowed')
    from qiskit import QuantumCircuit
    # All register objects are shared, retaining exact physical qubit indices and measurement wiring.
    target=QuantumCircuit(*source.qregs, *source.cregs, name=f's73_fold{factor}')
    target.global_phase=source.global_phase
    target.metadata=dict(source.metadata or {})
    n2=0
    for ci in source.data:
        op=ci.operation
        if len(ci.qubits)!=2:
            target.append(op, ci.qubits,ci.clbits)
            continue
        # Native ECR, CX and CZ are self inverse. Unsupported 2q gates STOP rather than
        # accidentally introducing non-native inverse gates or changing the target unitary.
        if op.name not in {'ecr','cx','cz'}:
            raise RuntimeError(f'Unsupported native 2q gate {op.name!r}; folding refused')
        inv=op.inverse()
        if inv.name!=op.name:
            raise RuntimeError(f'Inverted gate would be nonnative: {op.name} -> {inv.name}')
        for k in range(factor):
            target.append(op if k%2==0 else inv, ci.qubits, ci.clbits)
        n2+=1
    if native_count(target)!=factor*n2 or n2==0:
        raise AssertionError('Folded gate count check failed')
    if source.num_qubits!=target.num_qubits or source.num_clbits!=target.num_clbits:
        raise AssertionError('Changed physical/classical register size')
    # Measurement and non-2q operations remain in original order.
    orig=[(ci.operation.name,tuple(source.find_bit(b).index for b in ci.qubits),
           tuple(source.find_bit(b).index for b in ci.clbits)) for ci in source.data if len(ci.qubits)!=2]
    folded=[(ci.operation.name,tuple(target.find_bit(b).index for b in ci.qubits),
             tuple(target.find_bit(b).index for b in ci.clbits)) for ci in target.data if len(ci.qubits)!=2]
    if orig!=folded:raise AssertionError('Changed non-2q operations or readout wiring')
    # Base circuit layout belongs to the manifest; QPU receives already-physical instructions.
    return target

def prepare(root):
    from qiskit import qpy
    pfile=root/DATA/'s73_plan.json'
    if pfile.exists():
        plan=read_json(pfile); validate(root,plan)
        return plan
    mp,m,cases=original_manifest(root)
    variants=[]
    for d in DEPTHS:
        c=cases[d]
        with (root/c['isa_qpy_path']).open('rb') as f:base=qpy.load(f)[0]
        if native_count(base)!=int(c['native_2q_gates']):raise RuntimeError('Source ISA 2q mismatch')
        for scale in FACTORS:
            folded=fold_qpy(base,scale)
            path=root/DATA/'qpy'/f'L3_T0.001_p{d}_fold{scale}.qpy'
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('wb') as f:qpy.dump(folded,f)
            variants.append({'depth':d,'fold_factor':scale,'qpy':rel(root,path),'sha256':sha(path),
                             'isa_two_qubit_gates':native_count(folded),
                             'isa_depth':folded.depth(),
                             'ideal_popt':float(c['ideal_probability_exact_optimum']),
                             'source_initial_layout':c.get('initial_layout_q0_to_q7'),
                             'source_final_index_layout':c.get('final_index_layout')})
    plan={'stage':'S7.3','designation':'SUPPLEMENTARY noise amplification; do not pool with S6/S7.2',
          'created_utc':stamp(),'backend':BACKEND,'scenario':SCENARIO,
          'source_s7_2_manifest':rel(root,mp),'source_s7_2_manifest_sha256':sha(mp),
          'source_job_id':m['job_id'],'depths':list(DEPTHS),'noise_factors':list(FACTORS),
          'blocks':BLOCKS,'repetitions_per_variant_per_block':REPEATS,'shots':SHOTS,
          'optimum_ticker_bits':OPT_BITS, 'variants':variants,
          'expected_total_executions':BLOCKS*len(variants)*REPEATS*SHOTS,
          'simple_estimate_ru':estimate_ru(),
          'cautions':['Noise factor is a relative two-qubit gate count, NOT proven physical noise scaling.',
                      'Fold AFTER ISA compilation. Never retranspile folded circuits; optimization cancels folding.',
                      'Initial and final mapping held within each depth, not necessarily matched across p=1/p=4.',
                      '5 minutes refers to QPU resource usage, not a coherent five-minute circuit.',
                      'Pilot first. Actual RU usage may exceed estimates. Same-day blocks share calibration.']}
    write_json(pfile,plan)
    validate(root,plan)
    return plan

def validate(root,plan):
    mp=root/plan['source_s7_2_manifest']
    if sha(mp)!=plan['source_s7_2_manifest_sha256']:
        raise RuntimeError('Source S7.2 manifest changed')
    if plan['stage']!='S7.3' or plan['backend']!=BACKEND or len(plan['variants'])!=6:
        raise RuntimeError('S7.3 plan not compatible')
    if plan['shots']!=SHOTS or plan['blocks']!=BLOCKS or plan['repetitions_per_variant_per_block']!=REPEATS:
        raise RuntimeError('Experiment plan changed')
    for v in plan['variants']:
        if sha(root/v['qpy'])!=v['sha256']:
            raise RuntimeError('Frozen folded QPY circuit changed: '+v['qpy'])


def receipts(root):
    return [(i,root/DATA/'receipts'/f'block_{i:02d}.json') for i in range(1,BLOCKS+1)]

def status(root,plan):
    completed=[];unresolved=[];pending=[]
    for i,p in receipts(root):
        if not p.exists():pending.append(i);continue
        r=read_json(p)
        if r.get('status')=='complete':
            for path in r.get('outputs',[]):
                if not (root/path).is_file(): raise RuntimeError(f'Completed block missing output {path}')
            completed.append((i,r))
        else:unresolved.append((i,r))
    print(f'S7.3: {len(completed)}/{BLOCKS} blocks complete; pending={pending}; unresolved={[i for i,_ in unresolved]}')
    if completed:print('Recorded IBM jobs:', ', '.join(str(r.get('job_id')) for _,r in completed))
    return completed,unresolved,pending

def execution_list(plan,block):
    seq=[v for v in plan['variants'] for _ in range(REPEATS)]
    random.Random(20261116+block).shuffle(seq)
    return seq

def hardware_one(root,plan,block,account):
    from qiskit import qpy
    from qiskit_ibm_runtime import QiskitRuntimeService
    import pandas as pd
    rpath=root/DATA/'receipts'/f'block_{block:02d}.json'
    if rpath.exists():raise RuntimeError(f'Receipt exists for block {block}; no resubmission')
    service=QiskitRuntimeService(name=account) if account else QiskitRuntimeService()
    backend=service.backend(plan['backend'])
    if backend.name != plan['backend']: raise RuntimeError('Unexpected backend')
    seq=execution_list(plan,block)
    circuits=[]
    for v in seq:
        with (root/v['qpy']).open('rb') as f:circuits.append(qpy.load(f)[0])
    # Native gate support test. No transpilation or optimization of folded QPY.
    allowed=set(backend.target.operation_names)
    for v,qc in zip(seq,circuits):
        bad={ci.operation.name for ci in qc.data if ci.operation.name not in allowed and ci.operation.name not in {'barrier'}}
        if bad:raise RuntimeError(f'ISA has nonnative operations in {v}: {bad}')
    snapshot=None
    try:
        props=backend.properties()
        if props is not None:
            snapshot=root/DATA/'calibrations'/f'block_{block:02d}.json'
            write_json(snapshot,props.to_dict())
    except (AttributeError,TypeError,ValueError,OSError) as ex:
        print(f'[CAUTION] Cannot retrieve backend calibration: {ex}')
    # Use the same version-adaptive Sampler class already validated in S6/S7.2.
    import run_s6
    sampler=run_s6._sampler_class()(mode=backend)
    # The receipt is created immediately before submission. An interrupted operation is NOT retried.
    receipt={'stage':'S7.3','block':block,'status':'attempt_started','created_utc':stamp(),
             'source_job_id':plan['source_job_id'],'count_circuits':len(circuits),
             'shots_per_circuit':SHOTS,'input_plan_sha256':sha(root/DATA/'s73_plan.json'),
             'calibration':rel(root,snapshot) if snapshot else None}
    write_json(rpath,receipt)
    try:
        job=sampler.run(circuits,shots=SHOTS)
        jid=str(job.job_id());receipt.update({'status':'submitted','job_id':jid,'submitted_utc':stamp()})
        write_json(rpath,receipt)
        results=job.result()
        if len(results)!=len(circuits):raise RuntimeError('Unexpected number of results')
        records=[];raw=[]
        for i,(meta,pub) in enumerate(zip(seq,results)):
            counts=pub.data.meas.get_counts()
            if not counts or any(len(str(k))!=8 for k in counts):
                raise RuntimeError(f'Unexpected bitstrings at PUB {i} (expected 8 bits)')
            total=sum(int(n) for n in counts.values())
            if total!=SHOTS:raise RuntimeError(f'Shot mismatch at PUB {i}: {total} != {SHOTS}')
            hits=sum(int(n) for bit,n in counts.items() if str(bit)[::-1]==OPT_BITS)
            records.append({'pub':i,'block':block,'depth':meta['depth'],'fold_factor':meta['fold_factor'],
                            'shots':total,'optimal_hits':hits,'p_opt':hits/total,
                            'isa_two_qubit_gates':meta['isa_two_qubit_gates'],
                            'isa_depth':meta['isa_depth'],'ideal_popt':meta['ideal_popt']})
            raw.append({'pub':i,'depth':meta['depth'],'fold_factor':meta['fold_factor'],
                        'qiskit_counts':{str(k):int(n) for k,n in counts.items()}})
        out=root/DATA/'results';out.mkdir(parents=True,exist_ok=True)
        rawpath=out/f'block_{block:02d}_raw.json'
        csvpath=out/f'block_{block:02d}_metrics.csv'
        write_json(rawpath,raw)
        pd.DataFrame(records).to_csv(csvpath,index=False)
        ru=None
        try:
            ru=job.usage(resource_units=True)
            if isinstance(ru,dict):ru=ru.get('resource_units',ru.get('usage'))
            ru=float(ru) if ru is not None else None
        except (AttributeError,TypeError,ValueError) as ex:print('[CAUTION] Cannot retrieve IBM RU:',ex)
        receipt.update({'status':'complete','finished_utc':stamp(),'actual_ru':ru,
                        'outputs':[rel(root,rawpath),rel(root,csvpath)]})
        write_json(rpath,receipt)
        print(f'Completed block {block}, IBM job {jid}, actual reported RU={ru}')
        return ru
    except BaseException as exc:
        receipt.update({'status':'UNRESOLVED','error':repr(exc),'traceback':traceback.format_exc()[-3000:]})
        write_json(rpath,receipt)
        raise

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--prepare',action='store_true',help='Create frozen QPY variants without IBM access')
    parser.add_argument('--status',action='store_true',help='Offline job status')
    parser.add_argument('--account-name',default='Vitor-free-ibm')
    parser.add_argument('--available-ru',type=float,help='Current available RU according to your IBM account; required for hardware')
    parser.add_argument('--max-total-ru',type=float,default=MAX_LOCAL_ESTIMATE_RU,help='Local upper budget for estimated campaign usage, NOT an IBM enforced cap')
    parser.add_argument('--max-jobs',type=int,default=1,choices=(1,2,3),help='Number of new blocks in this invocation, default 1 pilot')
    parser.add_argument('--confirm-hardware-run',action='store_true')
    args=parser.parse_args(argv)
    root=args.root.resolve()
    if args.status:
        pfile=root/DATA/'s73_plan.json'
        if not pfile.exists():print('No S7.3 plan. Run --prepare first.');return 0
        plan=read_json(pfile);validate(root,plan);status(root,plan);return 0
    plan=prepare(root)
    completed,unresolved,pending=status(root,plan)
    print(f'Frozen reference: {plan["source_job_id"]} on {plan["backend"]}; depths {DEPTHS}; 2q folds {FACTORS}')
    for v in plan['variants']:
        print(f'  p={v["depth"]} fold={v["fold_factor"]}: {v["isa_two_qubit_gates"]} two-qubit gates; depth {v["isa_depth"]}')
    print(f'Full campaign: {BLOCKS} jobs × {REPEATS*len(plan["variants"])} circuits/job × {SHOTS:,} shots = {plan["expected_total_executions"]:,} executions')
    print(f'Indicative ~{plan["simple_estimate_ru"]:.2f} RU based on IBM quick formula; deep circuits may use MORE.')
    if args.prepare or not args.confirm_hardware_run:
        print('LOCAL PLAN ONLY — no IBM access or hardware submission.');return 0
    if unresolved:
        raise RuntimeError('UNRESOLVED receipt: inspect IBM provider/job before retry. Never delete receipt blindly.')
    if args.available_ru is None or args.available_ru<=0:
        raise RuntimeError('Hardware requires explicit --available-ru based on current IBM balance')
    if args.max_total_ru <=0:
        raise RuntimeError('--max-total-ru must be positive')
    estimate_per=estimate_ru(blocks=1)
    selected=pending[:args.max_jobs]
    if not selected:print('Nothing pending.');return 0
    effective_budget=min(args.max_total_ru,args.available_ru)
    if (len(completed)+len(selected))*estimate_per > effective_budget:
        raise RuntimeError(f'Selected workload quick estimate exceeds your entered RU budget {effective_budget:.2f}; reduce --max-jobs or revise after checking your balance')
    lock=root/DATA/'s73_runner.lock'
    try: fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    except FileExistsError:raise RuntimeError('Another runner/stale lock found; check process before cleanup')
    with os.fdopen(fd,'w') as f:f.write(stamp())
    try:
        for b in selected:
            complete,unresolved,_=status(root,plan)
            consumed=sum(float(r['actual_ru']) for _,r in complete if r.get('actual_ru') is not None)
            missing=sum(r.get('actual_ru') is None for _,r in complete)
            if missing:
                raise RuntimeError(f'{missing} previous job(s) lack RU readings. Check IBM quota manually before continuing.')
            if consumed+estimate_per > effective_budget:
                raise RuntimeError('Projected RU exceeds local available budget. Stop before next job.')
            print(f'[{b}/{BLOCKS}] submitting 72 circuit executions × {SHOTS} shots; local projection {estimate_per:.2f} RU, actual may be greater')
            ru=hardware_one(root,plan,b,args.account_name)
            if ru is None:
                print('STOP: no actual RU returned. Inspect IBM account quota before submitting another block.')
                break
            if ru>estimate_per*1.25:
                print('STOP: actual RU >1.25× simple estimate. Reconsider remaining budget before more jobs.')
                break
    finally:
        lock.unlink(missing_ok=True)
    print('S7.3 hardware batch concluded; run scripts/plot_s7_3.py to inspect.')
    return 0

if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,RuntimeError,FileNotFoundError) as exc:
        print(f'[S7.3 STOPPED] {exc}',file=sys.stderr);sys.exit(2)
