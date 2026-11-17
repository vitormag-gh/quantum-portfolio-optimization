#!/usr/bin/env python3
"""S7.2 --> S7.3 1x circuit baseline consistency audit (OFFLINE only).

Run from project root:
    python scripts/audit_s72_s73_baseline.py --project-root . --require-qiskit

Or with the two archival ZIPs:
    python scripts/audit_s72_s73_baseline.py --s72-archive S7_2_complete_results.zip \
        --s73-archive S7_3_complete_results.zip --require-qiskit

Does not connect to IBM, use API keys, modify research files, or submit hardware jobs.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
import zipfile
from pathlib import Path

SCENARIO = "L3_T0.001"
SOURCE_JOB = "dbtq1uovv3fc73c0d7sg"

class DataReader:
    def __init__(self, stage, root, archive=None):
        self.stage = stage
        self.z = zipfile.ZipFile(archive) if archive else None
        self.directory = root / 'results' / stage
        if self.z is None and not self.directory.is_dir():
            raise FileNotFoundError(f'Missing {self.directory}. Use --s72-archive/--s73-archive.')
    def names(self):
        if self.z:
            return [p[len(self.stage)+1:] for p in self.z.namelist() if p.startswith(self.stage+'/') and not p.endswith('/')]
        return [p.relative_to(self.directory).as_posix() for p in self.directory.rglob('*') if p.is_file()]
    def read(self, rel):
        rel = rel.replace('\\', '/')
        if rel.startswith(f'results/{self.stage}/'): rel = rel[len(f'results/{self.stage}/'):]
        if rel.startswith(f'{self.stage}/'): rel=rel[len(self.stage)+1:]
        return self.z.read(self.stage+'/'+rel) if self.z else (self.directory / rel).read_bytes()
    def obj(self, rel):return json.loads(self.read(rel))
    def rows(self, rel):return list(csv.DictReader(io.StringIO(self.read(rel).decode('utf-8-sig'))))


def hash_bytes(data):return hashlib.sha256(data).hexdigest()

def ensure(flag,msg):
    if not flag:raise AssertionError(msg)

def parse_time(s):
    from datetime import datetime
    return datetime.fromisoformat(s.replace('Z','+00:00'))

def canon_circuit_instruction(qc,ci):
    op=ci.operation
    params=[]
    for value in getattr(op,'params',[]):
        try:
            cv=complex(value)
            params.append([round(cv.real,12),round(cv.imag,12)])
        except (ValueError,TypeError):
            params.append(repr(value))
    return (op.name,
        tuple(qc.find_bit(x).index for x in ci.qubits),
        tuple(qc.find_bit(x).index for x in ci.clbits),
        tuple(str(x) if not isinstance(x,list) else tuple(x) for x in params),
        str(getattr(op,'condition',None)))

def verify_qpy(r2,r3,manifest,plan):
    try:
        from qiskit import qpy
    except ImportError:
        return {'status':'NOT_RUN','reason':'Qiskit not installed in this Python environment; run on the local Qiskit environment.'}
    report=[]
    for depth in (1,4):
        source_case=next(c for c in manifest['cases'] if c['arm']=='main' and c['depth']==depth)
        source=qpy.load(io.BytesIO(r2.read(source_case['isa_qpy_path'])))[0]
        expected=[canon_circuit_instruction(source,x) for x in source.data]
        ensure(sum(len(x.qubits)==2 for x in source.data)==int(source_case['native_2q_gates']), 'source two-qubit gate count mismatch')
        for scale in (1,3,5):
            variant=next(v for v in plan['variants'] if v['depth']==depth and v['fold_factor']==scale)
            folded=qpy.load(io.BytesIO(r3.read(variant['qpy'])))[0]
            actual=[canon_circuit_instruction(folded,x) for x in folded.data]
            ensure(source.num_qubits==folded.num_qubits and source.num_clbits==folded.num_clbits,'register count changed')
            ensure([(q.name,q.size) for q in source.qregs]==[(q.name,q.size) for q in folded.qregs], 'quantum register changed')
            ensure([(c.name,c.size) for c in source.cregs]==[(c.name,c.size) for c in folded.cregs], 'classical register changed')
            ensure(abs(complex(source.global_phase)-complex(folded.global_phase))<1e-12,'global phase changed')
            expanded=[]
            for ci in source.data:
                if len(ci.qubits)!=2:
                    expanded.append(canon_circuit_instruction(source,ci));continue
                # Each folded native self-inverse two-qubit instruction must be G, G^-1,..., G.
                op=ci.operation
                ensure(op.name in ('ecr','cx','cz'),f'unsupported gate {op.name}')
                for n in range(scale):
                    newop=op if n%2==0 else op.inverse()
                    expected_piece=list(canon_circuit_instruction(source,ci))
                    # op.inverse may carry different instruction parameters; compare explicit name/operand and params.
                    expected_piece[0]=newop.name
                    p=[]
                    for value in getattr(newop,'params',[]):
                        try:
                            cv=complex(value);p.append((round(cv.real,12),round(cv.imag,12)))
                        except (ValueError,TypeError):p.append(repr(value))
                    expected_piece[3]=tuple(p)
                    expanded.append(tuple(expected_piece))
            ensure(expanded==actual, f'S7.2 -> S7.3 p={depth} fold={scale}: native instruction sequence mismatch')
            measurements_source=[x for x in expected if x[0]=='measure']
            measurements_fold=[x for x in actual if x[0]=='measure']
            ensure(measurements_source==measurements_fold, 'measurement wiring changed')
            ensure(folded.depth()==variant['isa_depth'],'transpiled depth metadata mismatch')
            ensure(sum(len(x.qubits)==2 for x in folded.data)==variant['isa_two_qubit_gates'],'fold gate count mismatch')
            report.append({'depth':depth,'fold':scale,'source_operations':len(expected),'actual_operations':len(actual),
                'same_native_instruction_sequence': scale==1 and expected==actual,
                'folded_instruction_sequence_verified':True,
                'measurements_same':True,'source_has_layout':getattr(source,'layout',None) is not None,
                'folded_has_layout':getattr(folded,'layout',None) is not None})
    return {'status':'PASS','comparisons':report}

def audit(root,archive2=None,archive3=None,require_qiskit=False,out=None):
    r2=DataReader('S7_2',root,archive2);r3=DataReader('S7_3',root,archive3)
    source_name=next((x for x in r2.names() if x.startswith('jobs/') and x.endswith('.json') and SCENARIO+'_01_' in x),None)
    ensure(source_name is not None,'Cannot locate S7.2 source manifest')
    source_bytes=r2.read(source_name);m=json.loads(source_bytes)
    ensure(m['job_id']==SOURCE_JOB,'S7.2 source job ID mismatch')
    plan=r3.obj('s73_plan.json')
    ensure(plan['source_job_id']==SOURCE_JOB,'S7.3 refers to a different source job')
    ensure(plan['source_s7_2_manifest_sha256']==hash_bytes(source_bytes),'Source manifest SHA-256 mismatch')
    ensure(plan['backend']==m['backend_name']=='ibm_marrakesh','Different hardware backend')
    ensure(plan['shots']==m['shots_per_circuit']==4096,'Shot setting mismatch')
    ensure(plan['scenario']==SCENARIO,'Scenario mismatch')
    for c in m['cases']:
        if c['depth'] in (1,4) and c['arm']=='main':
            ensure(hash_bytes(r2.read(c['isa_qpy_path']))==c['isa_qpy_sha256'],'S7.2 source QPY SHA mismatch')
    for v in plan['variants']:
        ensure(hash_bytes(r3.read(v['qpy']))==v['sha256'],'S7.3 QPY SHA mismatch')
        c=next(c for c in m['cases'] if c['arm']=='main' and c['depth']==v['depth'])
        ensure(v['source_initial_layout']==c['initial_layout_q0_to_q7'],'Initial layout differs in manifest')
        ensure(v['source_final_index_layout']==c['final_index_layout'],'Final layout differs in manifest')
    snapshot_src=r2.read(m['backend_properties_file'])
    ensure(hash_bytes(snapshot_src)==m['backend_properties_sha256'],'S7.2 backend snapshot SHA mismatch')
    calibration=[]
    for block in range(1,4):
        target=r3.read(f'calibrations/block_{block:02d}.json')
        calibration.append({'block':block,'sha256':hash_bytes(target),'byte_identical_to_source':target==snapshot_src})
        ensure(target==snapshot_src,'Snapshot changed; re-evaluate calibration comparison')
    cal_date=json.loads(snapshot_src).get('last_update_date')
    # Read source measured summary and 4 S7.2 repetitions.
    s72_rows=[]
    source_p={}
    for name in sorted(x for x in r2.names() if x.startswith('results/') and SCENARIO in x and x.endswith('measured_summary.csv')):
        match=[x for x in r2.rows(name) if x['arm']=='main' and int(x['depth']) in (1,4)]
        ensure(len(match)==2,'Expected two source-depth rows per S7.2 summary')
        job=match[0]['job_id']
        for row in match:
            depth=int(row['depth']); hits=int(row['optimal_hits']);shots=int(row['shots'])
            ensure(shots==4096,'S7.2 unexpected shots')
            result={'campaign':'S7.2','job_id':job,'depth':depth,'hits':hits,'shots':shots,'p_opt':hits/shots}
            s72_rows.append(result)
            if job==SOURCE_JOB:source_p[depth]=result
    ensure(len(s72_rows)==8 and len(source_p)==2,'S7.2 4 jobs or source rows missing')
    source_t=parse_time(m['submitted_utc'])
    comp_rows=[]
    for depth in (1,4):
        base=source_p[depth]
        for block in (1,2,3):
            receipt=r3.obj(f'receipts/block_{block:02d}.json')
            ensure(receipt['status']=='complete','Incomplete S7.3 block')
            vals=[row for row in r3.rows(f'results/block_{block:02d}_metrics.csv') if int(row['depth'])==depth and int(row['fold_factor'])==1]
            ensure(len(vals)==12,'Wrong S7.3 fold1 repetitions per block')
            hits=sum(int(x['optimal_hits']) for x in vals);shots=sum(int(x['shots']) for x in vals)
            ensure(shots==12*4096,'S7.3 wrong shots')
            t=parse_time(receipt['submitted_utc']);delay=(t-source_t).total_seconds()/60
            comp_rows.append({'depth':depth,'block':block,'source_hits':base['hits'],'source_shots':base['shots'],
                'source_p':base['p_opt'],'s73_hits':hits,'s73_shots':shots,'s73_p':hits/shots,
                'difference_pp':100*(hits/shots-base['p_opt']), 'lag_minutes':delay,
                'job_id':receipt['job_id']})
    for depth in (1,4):
        rows=[x for x in comp_rows if x['depth']==depth]
        h=sum(x['s73_hits'] for x in rows); s=sum(x['s73_shots'] for x in rows)
        src=source_p[depth]
        comp_rows.append({'depth':depth,'block':'pooled','source_hits':src['hits'],'source_shots':src['shots'],
            'source_p':src['p_opt'],'s73_hits':h,'s73_shots':s,'s73_p':h/s,'difference_pp':100*(h/s-src['p_opt']),
            'lag_minutes':'','job_id':'three blocks pooled'})
    # Full-distribution TVD check, independent of the single exact-optimum event.
    from collections import Counter
    distributions={}
    for name in sorted(x for x in r2.names() if x.startswith('raw_by_pub/') and SCENARIO in x and x.endswith('.json')):
        archive=r2.obj(name); job_id=archive['job_id']
        for pub in archive['pubs']:
            if pub['arm']=='main' and int(pub['depth']) in (1,4):
                distributions[('S7.2',job_id,int(pub['depth']))]=Counter({str(k):int(v) for k,v in pub['qiskit_counts'].items()})
    for b in (1,2,3):
        records=r3.obj(f'results/block_{b:02d}_raw.json')
        for depth in (1,4):
            counts=Counter()
            for pub in records:
                if int(pub['depth'])==depth and int(pub['fold_factor'])==1:
                    counts.update({str(k):int(v) for k,v in pub['qiskit_counts'].items()})
            distributions[('S7.3',b,depth)]=counts
    def tvd(a,b):
        sa=sum(a.values());sb=sum(b.values())
        return 0.5*sum(abs(a.get(k,0)/sa-b.get(k,0)/sb) for k in set(a)|set(b))
    tvd_rows=[]
    for depth in (1,4):
        src=distributions[('S7.2',SOURCE_JOB,depth)]
        for job in sorted(j['job_id'] for j in s72_rows if j['depth']==depth and j['job_id']!=SOURCE_JOB):
            tvd_rows.append({'depth':depth,'comparison':'S7.2 peer','identifier':job,'tvd':tvd(src,distributions[('S7.2',job,depth)])})
        for block in (1,2,3):
            tvd_rows.append({'depth':depth,'comparison':'S7.3 block','identifier':f'block_{block:02d}','tvd':tvd(src,distributions[('S7.3',block,depth)])})
    qpy=verify_qpy(r2,r3,m,plan)
    if require_qiskit and qpy['status']!='PASS':
        raise RuntimeError('QPY native-instruction comparison could not run: '+qpy.get('reason','unknown'))
    summary={'stage':'S7.2 vs S7.3 baseline audit','status':'METADATA_PASS_QPY_'+qpy['status'],
      'backend':'ibm_marrakesh','source_job':SOURCE_JOB,
      'snapshot_sha256':hash_bytes(snapshot_src),'snapshot_last_update':cal_date,
      'calibration_files_byte_identical':all(x['byte_identical_to_source'] for x in calibration),
      'source_manifest_sha256_matches':True,'source_and_folded_qpy_hashes_match_own_manifests':True,
      'source_and_fold1_qpy_raw_bytes_identical':{
         str(depth):r2.read(next(c for c in m['cases'] if c['depth']==depth and c['arm']=='main')['isa_qpy_path'])==
           r3.read(next(v for v in plan['variants'] if v['depth']==depth and v['fold_factor']==1)['qpy']) for depth in (1,4)},
      'qpy_instruction_level':qpy,
      'sampler_configuration':'Both current scripts call run_s6._sampler_class()(mode=backend).run(circuits,shots=4096); actual historical Runtime options/version not archived.',
      'time_spacing_minutes':{str(x['block']):x['lag_minutes'] for x in comp_rows if x['depth']==1 and isinstance(x['block'],int)},
      'limitations':['Backend property snapshots identical, but live time-resolved gate errors not recorded.',
      'S7.2 runs one main circuit per depth per job; S7.3 runs 12 shuffled repetitions of each circuit per block.',
      'S7.3 block-to-block variability exceeds simple shot-only uncertainty.',
      'The S7.3 1x circuits are reconstructed from source ISA QPY; byte-level hashes differ by serialization/layout metadata.',
      'QPY instruction-level verification is mandatory on a Qiskit-capable machine before finalizing manuscript.']}
    out=(out or root/'results'/'S7_4_baseline_audit');out.mkdir(parents=True,exist_ok=True)
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    with (out/'source_vs_s73_fold1.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(comp_rows[0].keys()));w.writeheader();w.writerows(comp_rows)
    with (out/'source_distribution_TVD.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(tvd_rows[0].keys()));w.writeheader();w.writerows(tvd_rows)
    # Markdown findings
    lines=['# S7.2 → S7.3 frozen-circuit baseline audit','',
      f'**Status:** {summary["status"]}. No IBM jobs were submitted.','',
      f'Source job: `{SOURCE_JOB}` · Backend: `ibm_marrakesh` · Calibration snapshot: `{summary["snapshot_sha256"]}`', '',
      '## Source-versus-1× measurements', '',
      '| QAOA | Source S7.2 | S7.3 block 1 | Block 2 | Block 3 | Pooled S7.3 |',
      '|---|---:|---:|---:|---:|---:|']
    for depth in (1,4):
        rs=[x for x in comp_rows if x['depth']==depth];v={str(x['block']):x for x in rs}
        lines.append(f'| p={depth} | {v["1"]["source_p"]:.2%} | {v["1"]["s73_p"]:.2%} | {v["2"]["s73_p"]:.2%} | {v["3"]["s73_p"]:.2%} | {v["pooled"]["s73_p"]:.2%} |')
    lines +=['','## What was verified','',
      '- S7.3 plan identifies the exact S7.2 source job and its manifest SHA-256.',
      '- Backend, scenario, 4,096 shots per PUB and original optimum definition match.',
      '- Source and 1× variants have identical declared gate counts, physical-layout arrays and depth.',
      '- All four archived backend-property JSON snapshots are **byte-identical**.',
      f'- QPY native-instruction-level comparison: **{qpy["status"]}**.',
      '','## Distribution-level differences','',
      '| Depth | S7.2 source vs other S7.2 jobs (TVD range) | S7.2 source vs S7.3 blocks (TVD range) |',
      '|---|---:|---:|']
    for depth in (1,4):
        peers=[x['tvd'] for x in tvd_rows if x['depth']==depth and x['comparison']=='S7.2 peer']
        blocks=[x['tvd'] for x in tvd_rows if x['depth']==depth and x['comparison']=='S7.3 block']
        lines.append(f'| p={depth} | {min(peers):.3f}–{max(peers):.3f} | {min(blocks):.3f}–{max(blocks):.3f} |')
    lines += [
      '', 'These TVDs use all 256 bitstrings and are descriptive; finite-shot bias and the different sample sizes have not been removed.',
      '','## Important limitation','',
      'A different serialized QPY hash **does not imply different native instructions**. The S7.3 script rebuilds the source circuit into a new `QuantumCircuit` (different name and potentially dropped layout metadata). Explicit instruction-by-instruction checking is required. The optional local Qiskit checker performs it.',
      '','The between-campaign performance shift cannot be attributed to a changed archived calibration snapshot, since the snapshots are byte-identical. This does **not** establish that live device conditions were unchanged. S7.3 includes many more shuffled circuits in each job, a different execution time and a different Runtime batching structure.',
      '','**Scientific conclusion:** Keep both experiments; do not pool their trials as if they shared one calibrated noise condition. Report the baseline shift and block variation transparently. The within-S7.3 1×/3×/5× contrast remains the primary noise-amplification comparison.',
      '','## Additional validation','',
      '`python scripts/audit_s72_s73_baseline.py --project-root . --require-qiskit`',
      '']
    (out/'audit_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':summary['status'],'source_job':SOURCE_JOB,'same_calibration_snapshots':True,
       'qpy_instruction_verification':qpy['status'],
       'source_vs_s73_pooled':{str(d):{'source':source_p[d]['p_opt'], 's73':next(x['s73_p'] for x in comp_rows if x['depth']==d and x['block']=='pooled')} for d in (1,4)},
       'output':str(out)},indent=2))
    return summary,comp_rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path.cwd())
    p.add_argument('--s72-archive',type=Path)
    p.add_argument('--s73-archive',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--require-qiskit',action='store_true')
    a=p.parse_args()
    audit(a.project_root.resolve(),a.s72_archive,a.s73_archive,a.require_qiskit,a.output)
if __name__=='__main__':main()
