#!/usr/bin/env python3
"""S7.1 independent audit of S6/S6.2/S6.3 hardware measurements.

No QPU/API calls. Requires numpy, pandas, matplotlib.

From repository root, after merging this update:
  python scripts/audit_s7_1.py --project-root .

If S6 and S6_3 are not in the repo, use a data ZIP:
  python scripts/audit_s7_1.py --archive S6_S6_3_complete_results.zip --project-root .

When a trusted local S1 archive is present at data/processed/U8_rolling_inputs.npz,
this independently recomputes 256 portfolio financial objective energies, optimal
bitstrings, ideal QAOA distributions, objective gaps, and distribution distances.
When absent it marks financial recomputation as NOT VERIFIED; it never guesses.
"""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import zipfile

import numpy as np
import pandas as pd

# Suppress GUI display; all images are saved to PNG. No plot window can block process.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCENARIOS = ('L3_T0.001', 'L10_T0.005', 'L0_T0')
TOL = 2e-10


def path_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def in_root(root: Path, relative: str) -> Path:
    p = Path(str(relative).replace('\\', '/'))
    if p.is_absolute() or '..' in p.parts:
        raise ValueError(f'Unsafe artifact relative path: {relative}')
    path = (root / p).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Artifact path escapes root: {relative}')
    return path


@contextmanager
def source_root(archive: Path | None, project_root: Path):
    if archive:
        with tempfile.TemporaryDirectory(prefix='qpo_s71_') as td:
            root = Path(td)
            with zipfile.ZipFile(archive) as z:
                for item in z.infolist():
                    dest = root / item.filename
                    if not dest.resolve().is_relative_to(root.resolve()):
                        raise ValueError('ZIP contains unsafe path')
                z.extractall(root)
            yield root
    else:
        yield project_root


def ensure(condition, message):
    if not condition:
        raise AssertionError(message)


def close_num(got, expected, what, tol=TOL):
    if not (np.isfinite(float(got)) and abs(float(got) - float(expected)) <= tol):
        raise AssertionError(f'{what}: observed {got}, expected {expected}')


def wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    x = k / n
    d = 1.0 + z*z/n
    mid = (x + z*z/(2*n))/d
    radius = z*math.sqrt(x*(1-x)/n + z*z/(4*n*n))/d
    return mid-radius, mid+radius


def is_s6_manifest(path: Path) -> bool:
    name = path.name
    return '_s6_hardware_' in name and not name.endswith(('_backend_properties.json', '_raw_counts_by_pub.json'))


def root_manifests(root: Path):
    base = root / 'S6' if (root / 'S6').exists() else root / 'results' / 'S6'
    if not base.exists():
        raise FileNotFoundError(f'Missing S6 results under {root}')
    items = []
    for p in base.glob('*.json'):
        if not is_s6_manifest(p):
            continue
        d = json.loads(p.read_text(encoding='utf-8'))
        if d.get('mode') != 'hardware':
            continue
        if d.get('status') != 'complete':
            raise AssertionError(f'Hardware manifest not complete: {p.name} status={d.get("status")}')
        items.append((p,d))
    return sorted(items, key=lambda x: x[1].get('submitted_utc',x[0].name))


def locate_file(root: Path, rel: str):
    p = in_root(root,rel)
    if p.is_file():
        return p
    # Archived paths are relative to repository, where S6/ is top-level;
    # a normal local checkout puts the files under results/S6/.
    p2 = in_root(root, 'results/' + str(rel).replace('\\','/'))
    if p2.is_file():
        return p2
    p3 = in_root(root, str(rel).replace('\\','/').replace('results/', '', 1))
    if p3.is_file():
        return p3
    raise FileNotFoundError(f'Missing {rel} (searched under {root})')


def read_measured_summary(path: Path) -> pd.DataFrame:
    """Read portfolio bitstrings as strings: leading zeros are significant.

    pandas otherwise infers best_observed_ticker_bits as int64, which makes an
    eight-bit portfolio like '10100000' fail string comparisons and drops
    leading zeros from '01010101'.
    """
    frame = pd.read_csv(path, dtype={'best_observed_ticker_bits': str})
    ensure('best_observed_ticker_bits' in frame.columns,
           f'Missing best_observed_ticker_bits in {path}')
    for bits in frame['best_observed_ticker_bits']:
        ensure(isinstance(bits, str) and len(bits) == 8 and set(bits) <= {'0', '1'},
               f'Invalid 8-bit portfolio selection in {path}: {bits!r}')
    return frame


def finite_number(value, field):
    try: v = float(value)
    except (ValueError,TypeError): raise AssertionError(f'Non-numeric {field}: {value}')
    ensure(np.isfinite(v), f'Non-finite {field}: {value}')
    return v


def scenario_params(s: str):
    m = re.fullmatch(r'L(\d+)_T(0(?:\.\d+)?)',s)
    if not m: raise ValueError('Unknown scenario: '+s)
    return float(m.group(1)),float(m.group(2))


def read_trusted_financial(npz: Path, provenance: dict):
    """Standalone S2 implementation. Only use trusted user's local S1 NPZ."""
    ensure(path_sha256(npz) == provenance['s1_sha256'], 'S1 NPZ hash differs from frozen S6 provenance')
    with np.load(npz,allow_pickle=True) as data:
        rawdates=pd.to_datetime(data['dates'])
        dates=pd.DatetimeIndex(rawdates).normalize()
        target=pd.Timestamp(provenance['decision_date'])
        matched=np.flatnonzero(dates == target)
        ensure(len(matched)==1, 'S1 has no unique locked decision date')
        t=int(matched[0]); tickers=tuple(map(str,data['tickers']))
        ensure(tickers==tuple(provenance['tickers']), 'S1 tickers/order differ from frozen run')
        mu=np.asarray(data['mu'][t],float); sigma=np.asarray(data['sigma'][t],float)
        rf=float(data['rf'][t]); n=len(tickers)
    ensure(n==8, 'Expected 8 tickers')
    prev=np.array(list(map(int,provenance['previous_bits'])),int)
    ids=np.arange(256,dtype=np.uint16)
    x=((ids[:,None] >> np.arange(8,dtype=np.uint16))&1).astype(float)
    cash=1.0-x.sum(axis=1)/n
    turnover=np.abs(x-prev).sum(axis=1)/n
    result={}
    for scenario in SCENARIOS:
        lam,tau=scenario_params(scenario)
        w=x/n
        excess=(w @ (mu-rf))
        risk=np.einsum('bi,ij,bj->b',w,sigma,w,optimize=True)
        energies=-excess+lam*risk+tau*turnover
        ensure(np.all(np.isfinite(energies)), 'Financial objective not finite')
        opt_idx=np.flatnonzero(np.abs(energies-energies.min()) < 1e-11)
        Q=lam*sigma/(n*n)+np.diag(-(mu-rf)/n+tau*(1-2*prev)/n)
        offset=tau*sum(prev)/n+(np.trace(Q)+np.sum(Q))/4
        h=-Q.sum(axis=1)/2
        J=Q.copy()/2; np.fill_diagonal(J,0)
        z=1-2*x
        independent_ising=offset+z@h+0.5*np.einsum('bi,ij,bj->b',z,J,z,optimize=True)
        close_num(max(abs(energies-independent_ising)),0,'S2-Ising max error')
        scale=np.sum(abs(h))+np.sum(abs(np.triu(J,1)))
        if scale<=1e-30: scale=1
        result[scenario]={
          'energies':energies,'cash':cash,'turnover':turnover,
          'optimum_indices':list(map(int,opt_idx)), 'minimum':float(energies.min()),
          'fields':h,'couplings':J,'offset':offset,'scale':float(scale),
          'tickers':tickers,'previous':prev,'mu':mu,'sigma':sigma,'rf':rf,
        }
    return result


def synthetic_control(h,j,seed=20261111):
    rng=np.random.default_rng(seed)
    n=len(h)
    hs=np.asarray(h)*rng.choice([-1,1],size=n)
    js=np.zeros_like(j)
    for a in range(n):
        for b in range(a+1,n):
            js[a,b]=js[b,a]=j[a,b]*rng.choice([-1,1])
    return hs,js


def calc_ideal(scenario_fin: dict, angles:list, depth:int, arm:str, control_seed=20261111):
    a=np.array(angles,float)
    n=len(scenario_fin['fields']); ensure(a.shape==(2*depth,), 'Invalid angle count')
    h=np.asarray(scenario_fin['fields']); j=np.asarray(scenario_fin['couplings'])
    if arm!='main':h,j=synthetic_control(h,j,control_seed)
    ids=np.arange(1<<n,dtype=int)
    bits=((ids[:,None] >> np.arange(n))&1).astype(float)
    z=1-2*bits
    norm_energy=(z@h+0.5*np.einsum('bi,ij,bj->b',z,j,z,optimize=True))/scenario_fin['scale']
    vector=np.ones(1<<n,complex)/math.sqrt(1<<n)
    for layer in range(depth):
        vector*=np.exp(-1j*a[layer]*norm_energy)
        cs=math.cos(float(a[depth+layer])); sn=math.sin(float(a[depth+layer]))
        for q in range(n):
            stride=1<<q
            block=vector.reshape(-1,2,stride)
            zero=block[:,0,:].copy(); one=block[:,1,:].copy()
            block[:,0,:]=cs*zero-1j*sn*one
            block[:,1,:]=cs*one-1j*sn*zero
    out=np.abs(vector)**2
    return out/out.sum()


def logical_phys(tr: dict):
    mapping = {}
    for descriptor,p in tr.get('initial_layout',{}).items():
        m=re.search(r'register=\(\s*8,\s*"q"\s*\), index=(\d+)',descriptor)
        if m: mapping[int(m.group(1))]=int(p)
    if len(mapping)!=8: return ''
    return '-'.join(map(str,(mapping[q] for q in range(8))))


def iso_dt(txt: str):
    if not txt:return None
    try: return datetime.fromisoformat(txt)
    except Exception:return None


def audit(data_root: Path, project_root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    manifest_pairs=root_manifests(data_root)
    ensure(len(manifest_pairs)==28, f'Expected 28 complete hardware manifests; got {len(manifest_pairs)}')
    job_ids=[m['job_id'] for _,m in manifest_pairs]
    ensure(len(set(job_ids))==len(job_ids),'Duplicate IBM job ID in manifest set')
    baseline_prov=manifest_pairs[0][1]['input_provenance']
    financial_npz=project_root/'data'/'processed'/'U8_rolling_inputs.npz'
    financial=None
    if financial_npz.is_file():
        financial=read_trusted_financial(financial_npz,baseline_prov)
    print(f'[INFO] S1 independent financial recomputation: {"ENABLED" if financial is not None else "NOT AVAILABLE (S1 NPZ missing)"}')

    all_rows=[]; source_rows=[]; notes=[]; sha_checks=0; count_rows_total=0
    qiskit_examples=[]; calibration=[]
    for path,m in manifest_pairs:
        jid=str(m['job_id']); scenario_set=set()
        ensure(m['backend_name']=='ibm_marrakesh','Unexpected backend '+str(m['backend_name']))
        ensure(m['shots_per_circuit']==1024, 'Unexpected shot number')
        ensure(m['input_provenance']==baseline_prov,'Input provenance altered across hardware runs')
        ensure(len(m['cases'])==4, 'Expected exactly 4 circuits/job')
        for fld,hfld in [('raw_counts_by_pub_json','raw_counts_by_pub_sha256'),('backend_properties_file','backend_properties_sha256')]:
            if m.get(fld):
                p=locate_file(data_root,m[fld])
                ensure(path_sha256(p)==m[hfld], f'SHA mismatch: {p.name}')
                sha_checks+=1
        provider=json.loads(locate_file(data_root,m['raw_counts_by_pub_json']).read_text(encoding='utf-8'))
        ensure(provider['job_id']==jid,'Raw provider job ID mismatch')
        sumdf=read_measured_summary(locate_file(data_root,m['outputs']['measured_summary']))
        rawdf=pd.read_csv(locate_file(data_root,m['outputs']['raw_counts']), dtype={'qiskit_bitstring':str,'ticker_order_bits':str})
        ensure(len(sumdf)==4 and len(provider['pub_counts'])==4,'Unexpected number of circuit summaries')
        ensure(set(rawdf.pub_index)==set(range(4)),'Missing PUB(s) in counts')
        ensure((rawdf.job_id==jid).all(),'Raw counts job ID mismatch')
        ensure((sumdf.job_id==jid).all(),'Summary job ID mismatch')
        ensure(len(rawdf)==len(rawdf[['pub_index','qiskit_bitstring']].drop_duplicates()),'Duplicate bitstrings in single PUB')
        ensure((rawdf['counts']>0).all(),'Nonpositive counts')
        scenario_rows=[]
        optimum_sets={}
        for c in m['cases']:
            scenario_set.add(c['scenario'])
            if c['arm']=='main': optimum_sets[c['scenario']]=list(map(int,c['optimum_indices']))
        ensure(len(scenario_set)==1,'Mixed scenario per IBM job')
        scenario=next(iter(scenario_set))
        ensure(scenario in SCENARIOS,'Unexpected financial scenario '+scenario)
        for idx,entry in enumerate(m['cases']):
            summ=sumdf.loc[sumdf.pub_index==idx]
            ensure(len(summ)==1, f'PUB {idx} missing summary')
            row=summ.iloc[0]
            ensure((row.scenario,row.depth,row.arm)==(entry['scenario'],entry['depth'],entry['arm']), 'Summary/circuit order mismatch')
            p_entry=provider['pub_counts'][idx]
            ensure((p_entry['pub_index'],p_entry['scenario'],p_entry['depth'],p_entry['arm']) == (idx,entry['scenario'],entry['depth'],entry['arm']), 'Provider/PUB mismatch')
            sub=rawdf.loc[rawdf.pub_index==idx]
            got={str(r.qiskit_bitstring):int(r.counts) for r in sub.itertuples()}
            ensure(got==p_entry['qiskit_counts'],f'Provider raw counts not equal CSV for {jid} pub {idx}')
            ensure(all(len(k)==8 and not(set(k)-{'0','1'}) for k in got),'Invalid binary count string')
            ensure(all(r.ticker_order_bits==r.qiskit_bitstring[::-1] for r in sub.itertuples()), 'Ticker bit reversal mismatch')
            ensure(str(row.best_observed_ticker_bits)[::-1] in got,
                   f'Best observed portfolio not found in actual hardware counts: {jid} pub {idx}')
            ensure(sum(got.values())==1024,'Raw counts != 1024')
            ensure(int(row.shots)==1024, 'Summary shots != 1024')
            count_rows_total+=len(got)
            optimal=optimum_sets[scenario]
            ensure(len(optimal)>0,'No optimum indices')
            hits=sum(ct for key,ct in got.items() if int(key,2) in optimal)
            p_opt=hits/1024
            ensure(hits==int(row.optimal_hits),'Optimal hits mismatch')
            close_num(row.measured_probability_exact_optimum,p_opt,'Measured P(opt)',tol=1e-14)
            lo,hi=wilson(hits,1024)
            close_num(row.measured_probability_wilson95_low,lo,'Wilson lower',tol=1e-12)
            close_num(row.measured_probability_wilson95_high,hi,'Wilson upper',tol=1e-12)
            keys=np.array([int(key,2) for key in got],dtype=int)
            weights=np.array(list(got.values()),float)/1024
            bits=((keys[:,None]>>np.arange(8))&1)
            cash=1-bits.sum(axis=1)/8
            prev=np.array(list(map(int,baseline_prov['previous_bits'])),int)
            traded=(bits!=prev).sum(axis=1)/8
            close_num(row.measured_mean_cash_weight,weights@cash,'Mean cash')
            close_num(row.measured_mean_traded_notional,weights@traded,'Mean turnover')
            close_num(row.measured_expected_objective_gap, max(0,float(row.measured_expected_objective_monthly)-float(row.exact_optimum_monthly)),'Recorded gap consistency')
            if len(qiskit_examples)<4 and p_opt>0 and scenario=='L3_T0.001' and entry['arm']=='main':
                opt=optimal[0]; key=f'{opt:08b}'
                qiskit_examples.append({'job_id':jid,'depth':entry['depth'],'index':opt,'qiskit_key':key,'ticker_bits':key[::-1],'hits':int(got[key]),'cash_weight':1-bin(opt).count('1')/8})
            empirical=np.zeros(256,float)
            for k,v in got.items():empirical[int(k,2)]=v/1024
            mode_key=max(sorted(got),key=lambda k:got[k])
            mode_idx=int(mode_key,2)
            modal_bits=mode_key[::-1]
            fin_rechecked=False
            if financial is not None:
                f=financial[scenario]
                energies=f['energies']; recorded_opt=optimal
                ensure(recorded_opt==f['optimum_indices'],f'Financial optimum index mismatch for {scenario}')
                close_num(row.exact_optimum_monthly,f['minimum'],'Exact optimum monthly')
                mean=float(empirical@energies)
                close_num(row.measured_expected_objective_monthly,mean,'Independent financial expected objective')
                close_num(row.measured_expected_objective_gap,max(0,mean-f['minimum']),'Independent expected objective gap')
                close_num(entry.get('hamiltonian_scale',f['scale']),f['scale'],'Hamiltonian scale')
                ideal=calc_ideal(f,entry['angles'],int(entry['depth']),entry['arm'],int(entry.get('control_seed',20261111)))
                close_num(row.ideal_probability_exact_optimum,ideal[optimal].sum(),'Ideal Popt',tol=1e-11)
                close_num(row.ideal_expected_objective_monthly,ideal@energies,'Ideal expected objective',tol=1e-11)
                close_num(row.total_variation_from_ideal,0.5*sum(abs(ideal-empirical)),'TVD',tol=1e-11)
                # Verify the reported portfolio is actually observed and independently
                # achieves the minimum objective among observed portfolios.  A different
                # equally optimal state can be selected by a harmless float tie-break.
                best_id=int(keys[np.argmin(energies[keys])])
                reported_bits=str(row.best_observed_ticker_bits)
                reported_id=int(reported_bits[::-1],2)
                ensure(reported_id in set(map(int,keys)),
                       f'Best observed portfolio missing from counts: {jid} pub {idx}')
                close_num(energies[reported_id],energies[best_id],
                          f'Best observed state is not energy-minimal: {jid} pub {idx}',tol=1e-12)
                close_num(row.best_observed_gap_monthly,
                          max(0,float(energies[reported_id]-f['minimum'])),
                          f'Best observed gap: {jid} pub {idx}')
                fin_rechecked=True
            tr=entry.get('transpilation',{})
            initial_key=logical_phys(tr)
            layout_final='-'.join(map(str,tr.get('final_index_layout') or []))
            all_rows.append({
              'job_id':jid,'scenario':scenario,'depth':int(row.depth),'arm':str(row.arm),
              'submitted_utc':m.get('submitted_utc',''),'backend_name':m['backend_name'],
              'shots':1024,'hits':hits,'p_opt':p_opt,'wilson_low':lo,'wilson_high':hi,
              'ideal_p_opt':float(row.ideal_probability_exact_optimum),
              'mean_cash':float(weights@cash),'mean_turnover':float(weights@traded),
              'recorded_objective_gap':float(row.measured_expected_objective_gap),
              'recorded_tvd':float(row.total_variation_from_ideal),
              'best_observed_success':int(hits>0),'modal_bits':modal_bits,
              'modal_count':int(got[mode_key]),'modal_is_exact':int(mode_idx in optimal),
              'best_of_1024_estimated_probability':float(1-(1-p_opt)**1024),
              'native_two_qubit_gates':int(tr.get('native_two_qubit_gates',-1)),
              'isa_depth':int(tr.get('transpiled_depth',-1)),
              'initial_layout_logical_to_physical':initial_key,
              'final_index_layout':layout_final,
              'qasm_hash':tr.get('isa_qasm_sha256',''),
              'independent_financial_audit':fin_rechecked,
            })
        if m.get('backend_properties_file'):
            props=json.loads(locate_file(data_root,m['backend_properties_file']).read_text(encoding='utf-8'))
            # Restrict calibration metrics to physical qubits actually used by main circuits.
            physical=[]
            for c in m['cases']:
                if c['arm']=='main':
                    key=logical_phys(c['transpilation'])
                    if key: physical.extend(int(x) for x in key.split('-'))
            physical=sorted(set(physical))
            readouts=[]
            for q in physical:
                for p in props.get('qubits',[])[q]:
                    if p['name']=='readout_error':readouts.append(float(p['value']))
            calibration.append({'job_id':jid,'scenario':scenario,'submitted_utc':m.get('submitted_utc',''),
               'calibration_last_update':props.get('last_update_date',''),
               'snapshot_sha':str(m.get('backend_properties_sha256','')),
               'used_physical_qubits':','.join(map(str,physical)),
               'mean_qubit_readout_error':np.mean(readouts) if readouts else np.nan,
               'max_qubit_readout_error':max(readouts) if readouts else np.nan})

    ensure(len(all_rows)==28*4,'Expected 112 complete circuit records')
    jobs_df=pd.DataFrame(all_rows)
    ensure(jobs_df[['job_id','depth','arm']].drop_duplicates().shape[0]==len(jobs_df),'Job/circuit duplicate')
    ensure(jobs_df.groupby('scenario').job_id.nunique().to_dict()=={'L3_T0.001':12,'L10_T0.005':8,'L0_T0':8},'Unexpected scenario job totals')
    # Cross-check 23 new S6.3 receipts if available.
    receipts_base=data_root/'S6_3'/'receipts'
    if not receipts_base.exists():receipts_base=data_root/'results'/'S6_3'/'receipts'
    receipts=list(receipts_base.glob('*.json')) if receipts_base.exists() else []
    ensure(len(receipts)==23, f'Expected 23 S6.3 receipts, found {len(receipts)}')
    for p in receipts:
        r=json.loads(p.read_text(encoding='utf-8'))
        ensure(r.get('status')=='complete' and r.get('job_id') in job_ids,'Receipt mismatch '+p.name)
    cal=pd.DataFrame(calibration)
    jobs_df.to_csv(output/'S7_1_verified_circuits.csv',index=False)
    cal.to_csv(output/'S7_1_calibration_and_layout.csv',index=False)

    # Across-job paired main comparisons (do not pool counts as 28 calibration observations).
    paired=[]; aggregates=[]
    for s in SCENARIOS:
        scenario_data=jobs_df[jobs_df.scenario==s]
        main=scenario_data[scenario_data.arm=='main']
        for jid,g in main.groupby('job_id'):
            p1=g[g.depth==1].iloc[0];p2=g[g.depth==2].iloc[0]
            paired.append({'scenario':s,'job_id':jid,'submitted_utc':p1.submitted_utc,
              'p1':p1.p_opt,'p2':p2.p_opt,'p1_minus_p2':p1.p_opt-p2.p_opt,
              'p1_layout':p1.initial_layout_logical_to_physical,
              'p2_layout':p2.initial_layout_logical_to_physical,
              'identical_logical_physical_mapping':p1.initial_layout_logical_to_physical==p2.initial_layout_logical_to_physical,
              'p1_objective_gap':p1.recorded_objective_gap,'p2_objective_gap':p2.recorded_objective_gap,
            })
        for (depth,arm),g in scenario_data.groupby(['depth','arm']):
            shots=int(g.shots.sum());hits=int(g.hits.sum());lo,hi=wilson(hits,shots)
            aggregates.append({'scenario':s,'depth':depth,'arm':arm,'jobs':len(g),
              'shots':shots,'optimal_hits':hits,'p_opt':hits/shots,
              'shot_only_wilson_low':lo,'shot_only_wilson_high':hi,
              'p_opt_job_sd':g.p_opt.std(ddof=1),'mean_objective_gap':g.recorded_objective_gap.mean(),
              'mean_cash':g.mean_cash.mean(),'mean_turnover':g.mean_turnover.mean(),
              'mean_tvd':g.recorded_tvd.mean(),'ideal_p_opt':g.ideal_p_opt.iloc[0],
              'total_jobs_best_of_1024_exact_found':int(g.best_observed_success.sum()),
              'total_jobs_modal_exact':int(g.modal_is_exact.sum()),
              'unique_layouts':g.initial_layout_logical_to_physical.nunique(),
              'unique_isa_hashes':g.qasm_hash.nunique(),
              'two_qubit_gates_min':int(g.native_two_qubit_gates.min()),
              'two_qubit_gates_max':int(g.native_two_qubit_gates.max()),
              'isa_depth_min':int(g.isa_depth.min()),'isa_depth_max':int(g.isa_depth.max()),
            })
    paired=pd.DataFrame(paired).sort_values(['scenario','submitted_utc'])
    agg=pd.DataFrame(aggregates)
    paired.to_csv(output/'S7_1_paired_jobs.csv',index=False)
    agg.to_csv(output/'S7_1_aggregate_metrics.csv',index=False)

    boot=[];rng=np.random.default_rng(20261112)
    for s,g in paired.groupby('scenario'):
        diff=g.p1_minus_p2.to_numpy(float)
        sample=rng.choice(diff,size=(20000,len(diff)),replace=True).mean(axis=1)
        low,high=np.quantile(sample,[.025,.975])
        boot.append({'scenario':s,'jobs':len(diff),'mean_difference':diff.mean(),
           'bootstrap95_lower':low,'bootstrap95_upper':high,
           'positive_p1_jobs':int((diff>0).sum()),'negative_p1_jobs':int((diff<0).sum()),
           'identical_layout_depth_pairs':int(g.identical_logical_physical_mapping.sum()),
           'caution':'job-bootstrap exploratory; runs clustered in one calendar day'})
    boot=pd.DataFrame(boot).sort_values('scenario')
    boot.to_csv(output/'S7_1_paired_uncertainty.csv',index=False)

    # Visualization 1: depth performance with independent job pairs.
    fig,axs=plt.subplots(1,3,figsize=(14,4.5),sharey=True)
    for ax,s in zip(axs,SCENARIOS):
        sub=paired[paired.scenario==s]
        for i,row in enumerate(sub.itertuples()):
            ax.plot([1,2],[100*row.p1,100*row.p2],marker='o',alpha=.45)
        mean=sub[['p1','p2']].mean()*100
        ax.plot([1,2],mean.to_numpy(),color='black',linewidth=2.5,marker='s',markersize=8,label='Mean')
        ax.set_xticks([1,2],['p=1','p=2']);ax.set_title(f'{s}  |  n={len(sub)} jobs')
        ax.grid(alpha=.2);ax.legend()
    axs[0].set_ylabel('P(exact optimum) (%)')
    fig.suptitle('S7.1: paired IBM QPU depth comparisons (one line per job)')
    fig.tight_layout();fig.savefig(output/'01_paired_depth.png',dpi=175);plt.close(fig)
    # Visualization 2: paired differences by scenario, highlight uncertainty.
    fig,ax=plt.subplots(figsize=(9.5,5.2))
    x=np.arange(len(SCENARIOS))
    for i,s in enumerate(SCENARIOS):
        sub=paired[paired.scenario==s]; yy=100*sub.p1_minus_p2.to_numpy(float)
        positions=i + np.linspace(-.12,.12,len(yy))
        ax.scatter(positions,yy,alpha=.8,s=38)
        b=boot[boot.scenario==s].iloc[0]
        ax.errorbar(i,100*b.mean_difference, yerr=[[100*(b.mean_difference-b.bootstrap95_lower)],[100*(b.bootstrap95_upper-b.mean_difference)]],
           marker='D',color='black',markersize=7,capsize=6,linewidth=2)
    ax.axhline(0,color='black',linestyle='--',alpha=.4)
    ax.set_xticks(x,SCENARIOS);ax.set_ylabel('Hardware p=1 − p=2 (percentage points)')
    ax.set_title('Each point is a job; diamond and whiskers = exploratory job bootstrap')
    ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(output/'02_paired_difference_uncertainty.png',dpi=175);plt.close(fig)
    # Visualization 3: ideal versus hardware, with scrambled control and uniform reference.
    fig,axs=plt.subplots(1,3,figsize=(14,4.8),sharey=True)
    default_colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
    for ax,s in zip(axs,SCENARIOS):
        subset=agg[(agg.scenario==s)]
        for dep in (1,2):
            main=subset[(subset.depth==dep)&(subset.arm=='main')].iloc[0]
            ctrl=subset[(subset.depth==dep)&(subset.arm!='main')].iloc[0]
            ax.bar(dep-.20,100*main.p_opt,width=.19,color=default_colors[0],label='Main QPU' if dep==1 else '')
            ax.bar(dep+.02,100*ctrl.p_opt,width=.19,color=default_colors[1],label='Scrambled QPU' if dep==1 else '')
            ax.scatter([dep-.20],[100*main.ideal_p_opt],marker='D',color='black',label='Main ideal' if dep==1 else '',zorder=4)
        ax.axhline(100/256,color='grey',linestyle=':',label='Uniform 1/256 (theory)')
        ax.set_xticks([1,2],['p=1','p=2']);ax.set_title(s);ax.grid(axis='y',alpha=.2)
    axs[0].set_ylabel('P(exact optimum) (%)')
    axs[-1].legend(fontsize=8)
    fig.suptitle('Measured results; uniform line is NOT a measured control')
    fig.tight_layout();fig.savefig(output/'03_ideal_main_scrambled_uniform.png',dpi=175);plt.close(fig)
    # Visualization 4: layouts and the paired depth difference.
    fig,ax=plt.subplots(figsize=(12,5.5))
    for i,s in enumerate(SCENARIOS):
        sub=paired[paired.scenario==s]
        for k,r in enumerate(sub.itertuples()):
            ax.scatter(i+(k-(len(sub)-1)/2)*.032,100*r.p1_minus_p2,
                       marker=('s' if r.identical_logical_physical_mapping else 'x'),s=60)
    ax.axhline(0,color='black',linestyle='--',alpha=.4)
    ax.set_xticks(range(3),SCENARIOS);ax.set_ylabel('P(opt) p1 − p2 (pp)')
    ax.set_title('Physical layout comparison within each paired job\nSquare = identical p1/p2 logical-to-physical mapping; X = different')
    ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(output/'04_layout_caution.png',dpi=175);plt.close(fig)

    # Write machine-readable integrity statistics and transparent findings.
    dt=[iso_dt(x) for x in jobs_df['submitted_utc'] if iso_dt(x) is not None]
    span_hours=(max(dt)-min(dt)).total_seconds()/3600 if dt else None
    summary={'stage':'S7.1','jobs':len(job_ids),'circuits':len(jobs_df),'shots':int(jobs_df.shots.sum()),
      'count_records':count_rows_total,'sha256_checks_passed':sha_checks,
      'pub_counts_vs_csv':'PASS','bitstring_reversal_vs_ticker_column':'PASS',
      'independent_probability_cash_turnover_wilson':'PASS',
      'independent_financial_objective_and_ideal':'PASS' if financial is not None else 'PENDING: trusted S1 rolling NPZ not in supplied archive',
      'submitted_span_hours':span_hours,'calibration_last_update_values':sorted(set(cal.calibration_last_update)) if len(cal) else [],
      'unique_snapshot_hashes':int(cal.snapshot_sha.nunique()) if len(cal) else 0,
      'unique_logical_physical_mappings':int(jobs_df.initial_layout_logical_to_physical.nunique()),
      'all_jobs_have_exact_optimum_at_least_once':bool((jobs_df[jobs_df.arm=='main'].best_observed_success==1).all()),
      'Qiskit_measurement_semantics':'Source code measure_all maps c[i] to logical q[i]; actual saved ISA circuit text is not available, so static audit cannot prove measurement wiring for each historical ISA circuit.',
      'disclosure':'All jobs are concentrated in one time period; bootstrap intervals are exploratory. Layout differences affect attribution.'}
    (output/'S7_1_integrity_summary.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    lines=['# S7.1 — Independent audit of S6/S6.2/S6.3 hardware measurements','',
      f'**Integrity:** {len(job_ids)} unique IBM jobs, {len(jobs_df)} circuits, {int(jobs_df.shots.sum()):,} raw shots. Raw provider counts are byte-equivalent in content to CSV counts by PUB. SHA-256 matches passed: {sha_checks}.',
      '**Qiskit bit ordering:** all observed keys and `ticker_order_bits` columns satisfy `ticker_order_bits == qiskit_bitstring[::-1]`; the saved Qiskit source constructs `measure_all()` before transpilation. This is a consistency audit, not direct inspection of missing historical ISA circuit text.',
      '**Financial objective verification:** '+ ('independently recalculated from local locked S1 NPZ, including original cost objective, all 256 states, exact optimum, ideal QAOA and control distributions, and measured financial expectations.' if financial is not None else '**PENDING:** S1 trusted financial NPZ absent from supplied archive. Recorded objective means, ideal curves, TVD and best-observed financial portfolios have not been independently recalculated in this pass. Run this script inside the original project root, which has S1. Do not claim this check passed yet.'),
      '**Statistical caveat:** per-circuit and pooled Wilson CIs quantify finite-shot uncertainty only. Job-level paired bootstrap is exploratory; same-day executions are not independent calibration observations.',
      '**Controls:** scrambled-cost control is not a uniform distribution. Uniform 1/256 is a *theoretical reference* for one optimum, not measured on IBM. Gamma=0 can compile away two-qubit gates and is not automatically same-shape.',
      '**Financial claim:** expected objective gaps are monthly model units, not realized return in basis points. Most frequent, best observed, expected allocation and per-shot exact hit probability differ.',
      '**Classical baseline:** 256 states allow trivial exact enumeration; prior S4 SA success must be reported. No quantum advantage.',
      f'**Time window:** {span_hours:.2f} hours between first and last submission (not distinct calibration days).' if span_hours is not None else '',
      f'**Calibration last-update values in archived property snapshots:** {summary["calibration_last_update_values"]}',
      '', '## Main paired depth results',
      '| Scenario | Jobs | Mean p1−p2 (pp) | Exploratory 95% job bootstrap (pp) | p1-win jobs |',
      '|---|---:|---:|---:|---:|',
    ]
    for r in boot.itertuples():
        lines.append(f'| {r.scenario} | {r.jobs} | {100*r.mean_difference:+.2f} | {100*r.bootstrap95_lower:+.2f} to {100*r.bootstrap95_upper:+.2f} | {r.positive_p1_jobs}/{r.jobs} |')
    lines.extend(['','## Comparison of exact optimum detection to alternative metrics',
      '1. **Per-shot P(opt)**: relative frequency of measured exact state (primary experiment endpoint).',
      '2. **Best-of-1,024**: at least one exact optimum in each 1,024-shot sample; usually 1 even if per-shot quality is poor.',
      '3. **Modal sample**: most frequently measured portfolio, generally not the optimal portfolio.',
      '4. **Expected objective**: expectation of monthly risk-return-turnover penalty; requires S1 source for independent verification.',
      '5. **Mean cash and turnover**: averages of decisions across measured distributions, not a single implemented portfolio.',
      '', '## Required remaining check before locking S7',
      'Run `python scripts/audit_s7_1.py --project-root .` inside the actual project with `data/processed/U8_rolling_inputs.npz` present, then confirm independent financial audit PASS.',
      'Optionally run `python scripts/probe_qiskit_readout.py` locally to verify nontrivial layout/readout bit order with the installed Qiskit SDK (does not connect to IBM).',
      'Do not delete or exclude layout-changing jobs. Stratify or add layout as a covariate only with complete disclosure.',
      'Additional later-day calibration jobs should be labelled robustness-only and kept separate from the original 28 jobs.',
      ])
    (output/'S7_1_audit_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2,default=str));print('S7.1 audit written:',output.resolve())
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-root',type=Path,default=Path('.'),help='Local QPO repo (needed for full S1 financial audit)')
    p.add_argument('--archive',type=Path,help='Optional S6_S6_3_complete_results.zip; if omitted read results in project root')
    p.add_argument('--output',type=Path,help='Where to save outputs; default project/results/S7_1')
    a=p.parse_args()
    project=a.project_root.resolve();output=(a.output or project/'results'/'S7_1').resolve()
    with source_root(a.archive.resolve() if a.archive else None,project) as root:
        audit(root,project,output)


if __name__=='__main__':main()
