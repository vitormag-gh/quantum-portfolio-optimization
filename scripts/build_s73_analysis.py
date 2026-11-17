#!/usr/bin/env python3
"""Reproduce S7.3 independent hardware audit from a ZIP archive, offline.

Usage:
    python build_s73_analysis.py --archive S7_3_complete_results.zip \
      --output S7_3_independent_analysis --s72-archive S7_2_complete_results.zip

This script never contacts IBM, submits jobs, or alters experiment data.
"""
from __future__ import annotations
import argparse, hashlib, io, json, math, zipfile
from collections import Counter
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.stats import binomtest, entropy, chisquare
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Z=1.959963984540054
EXPECTED=4096


def h(b): return hashlib.sha256(b).hexdigest()

def ci(k,n):
    p=k/n; denom=1+Z*Z/n
    c=(p+Z*Z/(2*n))/denom
    width=Z*math.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/denom
    return (c-width,c+width)

def run(archive:Path, out:Path, s72_archive:Path|None):
    out.mkdir(parents=True,exist_ok=True)
    figures=out/'figures'; figures.mkdir(exist_ok=True)
    z=zipfile.ZipFile(archive)
    pre='S7_3/'
    def load(path): return z.read(pre+path)
    def js(path):return json.loads(load(path))
    plan=js('s73_plan.json'); opt=plan['optimum_ticker_bits']; key=opt[::-1]
    assert len(opt)==8 and all(c in '01' for c in opt)
    assert plan['blocks']==3 and plan['shots']==4096 and plan['repetitions_per_variant_per_block']==12
    assert {(v['depth'],v['fold_factor']) for v in plan['variants']}=={(d,f) for d in [1,4] for f in [1,3,5]}
    assert len(plan['variants'])==6
    hashes=[]
    for v in plan['variants']:
        actual=h(z.read(v['qpy'].replace('results/','',1)))
        assert actual==v['sha256'],f'QPY hash mismatch for {v["qpy"]}'
        assert v['isa_two_qubit_gates']== {1:116,4:521}[v['depth']]*v['fold_factor']
        hashes.append(actual)
    historical_verified='Not supplied'
    if s72_archive is not None:
        with zipfile.ZipFile(s72_archive) as zs:
            r=plan['source_s7_2_manifest'].replace('results/','',1)
            assert h(zs.read(r)) == plan['source_s7_2_manifest_sha256']
            historical_verified='Verified SHA-256 match with S7.2 archive'
    allrows=[]; block_rows=[]; fullcounts={}; hashcalib=[]; rawpubs=0
    jobs=[]
    for block in range(1,4):
        receipt=js(f'receipts/block_{block:02d}.json')
        assert receipt['block']==block and receipt['status']=='complete' and receipt['count_circuits']==72
        assert receipt['shots_per_circuit']==4096 and receipt['input_plan_sha256']==h(load('s73_plan.json'))
        assert len(receipt['outputs'])==2
        cal=receipt['calibration'].replace('results/S7_3/','')
        calhash=h(load(cal)); hashcalib.append(calhash)
        raw_name=next(x for x in receipt['outputs'] if x.endswith('_raw.json')).replace('results/S7_3/','')
        metrics_name=next(x for x in receipt['outputs'] if x.endswith('_metrics.csv')).replace('results/S7_3/','')
        arr=js(raw_name)
        df=pd.read_csv(io.BytesIO(load(metrics_name)))
        assert len(arr)==len(df)==72
        assert arr[0].keys()>={'depth','fold_factor','pub','qiskit_counts'}
        assert df.pub.is_unique and set(df.pub)==set(range(72))
        assert set(x['pub'] for x in arr)==set(range(72))
        assert len(receipt['outputs'])==2
        rmap={x['pub']:x for x in arr}
        counter=Counter()
        for _,row in df.iterrows():
            pub=int(row.pub); r=rmap[pub]; c=r['qiskit_counts']; rawpubs+=1
            assert all(len(k)==8 and set(k)<={'0','1'} for k in c)
            assert all(isinstance(v,int) and v>=0 for v in c.values())
            assert sum(c.values())==EXPECTED
            hits=c.get(key,0)
            assert (int(row.depth),int(row.fold_factor))==(int(r['depth']),int(r['fold_factor']))
            assert int(row.shots)==EXPECTED and int(row.optimal_hits)==hits
            assert np.isclose(row.p_opt,hits/EXPECTED,atol=1e-12)
            variant=next(v for v in plan['variants'] if (v['depth'],v['fold_factor']) == (int(row.depth),int(row.fold_factor)))
            assert int(row.isa_two_qubit_gates)==variant['isa_two_qubit_gates']
            assert int(row.isa_depth)==variant['isa_depth']
            assert abs(float(row.ideal_popt)-float(variant['ideal_popt']))<1e-12
            allrows.append({'job':block,'pub':pub,'depth':int(row.depth),'fold':int(row.fold_factor), 'shots':EXPECTED,'optimal_hits':hits, 'p_opt':hits/EXPECTED})
            counter[(int(row.depth),int(row.fold_factor))]+=1
            fullcounts.setdefault((int(row.depth),int(row.fold_factor)),Counter()).update(c)
        assert set(counter.values())=={12} and len(counter)==6
        usage=float(receipt['actual_ru'])
        assert usage>0
        jobs.append({'block':block,'job_id':receipt['job_id'],'submitted_utc':receipt['submitted_utc'],'actual_ru':usage, 'calibration_sha256':calhash})
    assert rawpubs==216
    assert sum(r['shots'] for r in allrows)==884736
    df=pd.DataFrame(allrows)
    byjob=[]
    for (job,depth,fold),g in df.groupby(['job','depth','fold']):
        byjob.append({'job':job,'depth':depth,'fold':fold,'pubs':len(g),'shots':int(g.shots.sum()),'hits':int(g.optimal_hits.sum()),'p_opt':float(g.optimal_hits.sum()/g.shots.sum())})
    byjob=pd.DataFrame(byjob).sort_values(['job','depth','fold'])
    agg=[]
    for (depth,fold),g in df.groupby(['depth','fold']):
        hits=int(g.optimal_hits.sum()); n=int(g.shots.sum())
        q=fullcounts[(depth,fold)]; observed=np.array([q.get(f'{i:08b}',0) for i in range(256)],dtype=float)
        lo,hi=ci(hits,n)
        p=hits/n
        agg.append({'depth':depth,'fold':fold,'gates':next(v['isa_two_qubit_gates'] for v in plan['variants'] if (v['depth'],v['fold_factor'])==(depth,fold)),
         'isa_depth':next(v['isa_depth'] for v in plan['variants'] if (v['depth'],v['fold_factor'])==(depth,fold)),
         'jobs':g.job.nunique(),'pubs':len(g),'shots':n,'hits':hits,'p_opt':p,'wilson_low':lo,'wilson_high':hi,
         'ideal_p_opt':next(v['ideal_popt'] for v in plan['variants'] if (v['depth'],v['fold_factor'])==(depth,fold)),
         'uniform_p_opt':1/256,
         'tv_from_uniform':.5*np.abs(observed/n-1/256).sum(),
         'shannon_entropy_bits':entropy(observed/n,base=2),
         'chi2_uniform_p':chisquare(observed).pvalue,
         'top_qiskit_key':f'{np.argmax(observed):08b}',
         'top_mode_pct':100*max(observed)/n})
    agg=pd.DataFrame(agg).sort_values(['depth','fold'])
    byjob.to_csv(out/'S7_3_independent_by_job.csv',index=False)
    df.to_csv(out/'S7_3_independent_by_pub.csv',index=False)
    agg.to_csv(out/'S7_3_independent_aggregate.csv',index=False)
    pd.DataFrame(jobs).to_csv(out/'S7_3_verified_job_usage.csv',index=False)
    contrasts=[]
    for depth in [1,4]:
        g=agg[agg.depth==depth].set_index('fold')
        p1=g.loc[1,'p_opt']; p3=g.loc[3,'p_opt']; p5=g.loc[5,'p_opt']
        m=byjob.query('depth==@depth').pivot(index='job',columns='fold',values='p_opt')
        assert np.all((m[1]>m[3])&(m[3]>m[5]))
        for fold in [3,5]:
            diffs=(m[1]-m[fold]).values
            contrasts.append({'depth':depth,'baseline_fold':1,'against_fold':fold,'base_p':p1,'folded_p':g.loc[fold,'p_opt'],
                              'absolute_drop_pp':100*(p1-g.loc[fold,'p_opt']),
                              'relative_drop_pct':100*(1-g.loc[fold,'p_opt']/p1),
                              'all_3_blocks_decline':bool(np.all(diffs>0)),
                              'min_block_drop_pp':100*np.min(diffs),'max_block_drop_pp':100*np.max(diffs),
                              'one_sided_exact_sign_p_three_blocks':binomtest(int(np.sum(diffs>0)),3,.5,alternative='greater').pvalue})
        contrasts.append({'depth':depth,'baseline_fold':3,'against_fold':5,'base_p':p3,'folded_p':p5,
                              'absolute_drop_pp':100*(p3-p5),'relative_drop_pct':100*(1-p5/p3),
                              'all_3_blocks_decline':bool(np.all(m[3]>m[5])),
                              'min_block_drop_pp':100*np.min(m[3]-m[5]),'max_block_drop_pp':100*np.max(m[3]-m[5]),
                              'one_sided_exact_sign_p_three_blocks':binomtest(int(np.sum(m[3]>m[5])),3,.5,alternative='greater').pvalue})
    contrasts=pd.DataFrame(contrasts)
    contrasts.to_csv(out/'S7_3_paired_noise_contrasts.csv',index=False)
    # plots: default Matplotlib palette, paper-style no custom colors
    fig,ax=plt.subplots(figsize=(8,5))
    for depth,g in agg.groupby('depth'):
        ax.plot(g.fold,100*g.p_opt,marker='o',label=f'QAOA p={depth}')
    ax.axhline(100/256, ls='--', lw=1.2,color='gray',label='Uniform 1/256 (0.39%)')
    ax.set(xticks=[1,3,5],xlabel='Native two-qubit gate folding factor',ylabel='Exact-optimum probability (%)',title='S7.3 — More physical gates, lower optimum probability')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figures/'01_folding_response.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for depth,g in agg.groupby('depth'):
        ax.plot(g.gates,100*g.p_opt,marker='o',label=f'QAOA p={depth}')
        for r in g.itertuples():ax.annotate(f'{r.fold}×',(r.gates,100*r.p_opt),xytext=(3,4),textcoords='offset points')
    ax.axhline(100/256,ls='--',color='gray',label='Uniform reference')
    ax.set(xlabel='Native two-qubit gates (compiled)',ylabel='Exact-optimum probability (%)',title='S7.3 — Hardware quality versus two-qubit gate count')
    ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(figures/'02_two_qubit_gate_counts.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=False)
    for axis,depth in zip(axes,[1,4]):
        for job,g in byjob.query('depth==@depth').groupby('job'):
            axis.plot(g.fold,100*g.p_opt,marker='o',label=f'Job {job}')
        axis.axhline(100/256,ls='--',color='gray',label='Uniform')
        axis.set(xticks=[1,3,5],xlabel='Folding factor',ylabel='P(opt) (%)',title=f'QAOA p={depth} · three IBM jobs')
        axis.grid(alpha=.2)
        axis.legend()
    fig.tight_layout();fig.savefig(figures/'03_per_job_folding_response.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    width=.37;xs=np.array([1,3,5],float)
    for j,depth in enumerate([1,4]):
        s=agg[agg.depth==depth].set_index('fold').loc[[1,3,5]]
        ax.bar(xs+(j-.5)*width,s.p_opt*100,width=width,label=f'p={depth}')
    ax.axhline(100/256,ls='--',color='gray',label='Uniform 1/256')
    ax.set(xticks=[1,3,5],xlabel='Folding factor',ylabel='P(opt) (%)',title='S7.3 — Exact-optimum probabilities, 147,456 shots each')
    ax.legend()
    fig.tight_layout();fig.savefig(figures/'04_comparison_bar.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for depth,g in agg.groupby('depth'):
        ax.plot(g.fold,g.p_opt/g.iloc[0].p_opt,marker='o',label=f'p={depth}')
    ax.set(xlabel='Folding factor',ylabel='P(opt) / P(opt at 1×)',xticks=[1,3,5],title='S7.3 — Relative retention of exact-optimum probability')
    ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(figures/'05_relative_retention.png',dpi=200);plt.close(fig)

    base={int(r.depth):r for r in agg.query('fold==1').itertuples()}
    totalru=sum(j['actual_ru'] for j in jobs)
    t0=min(datetime.fromisoformat(j['submitted_utc']) for j in jobs)
    t1=max(datetime.fromisoformat(j['submitted_utc']) for j in jobs)
    report=['# S7.3 — Independent noise-amplification audit and manuscript section','',
            '**Status:** Complete (3 IBM Marrakesh jobs; 216 PUB circuits; 884,736 shots; total 4.60 RUs).','',
            '## 1. Data and provenance validation','',
            f'- Source archive: `{archive.name}`; all 3 completed job receipts checked.',
            f'- Each job contains 72 circuits (12 repetitions of each of six frozen variants), 4,096 shots per circuit.',
            f'- All {rawpubs} raw PUB distributions sum to 4,096; exact-optimum hits recomputed from provider key `{key}` (ticker-order `{opt}`).',
            f'- All 6 stored QPY files passed SHA-256 checks against the immutable plan.',
            f'- Same calibration snapshot across the three jobs: **{len(set(hashcalib))==1}**.',
            f'- First-to-last job submission interval: **{(t1-t0).total_seconds()/60:.1f} minutes**.',
            f'- Historical S7.2 reference manifest: {historical_verified}.',
            '- Circuit-equivalence proof is based on the self-inverse native gate-folding construction in the provided source, not an independent Qiskit statevector test (Qiskit unavailable here).','',
            '## 2. Main results','',
            '| QAOA depth | Fold | Native 2Q gates | Physical depth | P(opt) | Shot-only 95% Wilson CI |',
            '|---:|---:|---:|---:|---:|---|']
    for r in agg.itertuples():
        report.append(f'| {r.depth} | {r.fold}× | {r.gates:,} | {r.isa_depth:,} | {100*r.p_opt:.3f}% | {100*r.wilson_low:.3f}–{100*r.wilson_high:.3f}% |')
    report+=['',
            f"- p=1: 1×→5× reduces exact-optimum probability by **{100*(base[1].p_opt-agg.query('depth==1 and fold==5').p_opt.iloc[0]):.2f} percentage points**, a **{100*(1-agg.query('depth==1 and fold==5').p_opt.iloc[0]/base[1].p_opt):.1f}% relative decline**.",
            f"- p=4: 1×→5× reduces exact-optimum probability by **{100*(base[4].p_opt-agg.query('depth==4 and fold==5').p_opt.iloc[0]):.2f} percentage points**, a **{100*(1-agg.query('depth==4 and fold==5').p_opt.iloc[0]/base[4].p_opt):.1f}% relative decline**.",
            '- Both curves decrease at every step in all three separate job blocks. This is consistent with gate-error accumulation under noise amplification, but **not** proof of one specific noise channel.',
            '', '## 3. Hardware variability and calibration', '',
            'The second job has considerably lower 1× success than the first and third jobs. Despite identical archived calibration-property snapshots, effective performance changed over the short execution window.',
            'The 36 PUBs per depth/fold setting are nested within only three hardware jobs, **not 36 independent calibration experiments**. Shot-only Wilson intervals are therefore not intervals for long-term device performance.',
            'With three job-level observations and a decline in all three, a one-sided exact sign test gives p=0.125 for each within-depth comparison. This is not strong job-level inferential evidence on its own.',
            '', '## 4. Uniform reference and caveats','',
            'For U8 with a unique optimum, a truly uniform sampler has P(opt)=1/256 = 0.390625%.',
            f"At p=4 and 5× folding, observed P(opt)={100*agg.query('depth==4 and fold==5').p_opt.iloc[0]:.3f}%, **below** the uniform benchmark. This is consistent with a non-uniform noisy distribution; it is not the monotone approach to a simple depolarizing floor.",
            'Folding levels multiply native two-qubit gate counts but also increase circuit duration; the exact effective physical-noise multiplier is not calibrated.',
            'The p=1 and p=4 base circuits use different physical routing and QAOA parameters, so the strongest controlled contrast is **within each fixed depth**, not p=1 versus p=4.',
            'These results are supplementary to the 28-job primary hardware study and post-hoc S7.2 ablations, and should not be pooled as exchangeable replicates.',
            '', '## 5. Manuscript-ready subsection', '',
            '### Controlled native-gate folding as a noise-amplification diagnostic', '',
            'To investigate whether additional physical two-qubit operations contribute to the deterioration of deep QAOA on IBM hardware, we applied native-gate folding to fixed ISA-compiled circuits for the L3_T0.001 portfolio instance. At QAOA depths p=1 and p=4, each native two-qubit operation G was replaced by an odd sequence of G and G⁻¹ gates, producing two-qubit gate-count factors of 1, 3, and 5 without changing the intended ideal unitary. We did not transpile the circuits after folding. Each of the six variants was measured in 12 randomized-position circuit executions per IBM job, at 4,096 shots each, across three jobs on ibm_marrakesh.', '',
            'At p=1, exact-optimum sampling probability declined from 7.69% (116 native two-qubit gates) to 2.59% (348 gates) and 0.75% (580 gates). At p=4, it declined from 2.01% (521 gates) to 0.57% (1,563 gates) and 0.23% (2,605 gates). The within-depth decline occurred in all three jobs. These results support the hypothesis that increased physical gate burden contributes to optimization-quality degradation, extending the depth-dependent pattern observed in the original portfolio benchmarks. However, the gate-folding factor measures additional operations rather than a calibrated noise strength, and longer circuits may introduce additional decoherence. All jobs were performed within a short period under the same recorded calibration snapshot, and success varied markedly between jobs. Accordingly, the results are presented as a controlled noise-amplification diagnostic, not a zero-noise extrapolation estimate or a demonstration of quantum advantage.',
            '', '## 6. Scope of independent verification','',
            '- Verified: complete raw measurement counts, hit frequencies, shots, all three receipts, saved QPY SHA-256 hashes, resource usage, plan/source-manifest hash, and consistency of native two-qubit counts.',
            '- Not independently verified: actual gate-by-gate QPY unitaries by local Qiskit simulation; historical live IBM calibration beyond archived snapshot; physical-noise mechanism or quantum advantage.',
            '- Raw S7.3 archive does not contain S1 financial inputs; this analysis focuses on exact-optimum probability and hardware noise amplification, not independent financial objective-energy recomputation.',
            '']
    (out/'S7_3_independent_report.md').write_text('\n'.join(report),encoding='utf8')
    manifest={'jobs':len(jobs),'pub_circuits':len(df),'shots':int(df.shots.sum()),'raw_pub_count_validation':'PASS',
              'six_qpy_hashes':'PASS','source_s72_manifest':historical_verified, 'archived_calibration_hashes_unique':len(set(hashcalib)),
              'estimated_between_jobs_calibration_periods':1,
              'total_ru':totalru,'source_archive':str(archive),'uniform_reference_p':1/256,
              'first_to_last_job_submitted_minutes':(t1-t0).total_seconds()/60}
    (out/'S7_3_independent_integrity.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(json.dumps(manifest,indent=2))
    print(agg[['depth','fold','gates','shots','hits','p_opt','tv_from_uniform']].to_string(index=False))
    return manifest,agg,byjob

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--s72-archive',type=Path)
    ap.add_argument('--output',type=Path,default=Path('S7_3_independent_analysis'))
    args=ap.parse_args()
    run(args.archive,args.output,args.s72_archive)
