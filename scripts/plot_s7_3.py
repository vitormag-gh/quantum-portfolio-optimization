"""Offline plots for S7.3 folded native-gate circuits; no hardware access.

    python scripts/plot_s7_3.py
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def wilson(k,n):
    if n==0:return (float('nan'),float('nan'))
    z=1.959963984540054;p=k/n; denom=1+z*z/n
    c=(p+z*z/(2*n))/denom
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return c-h,c+h

def analyze(root):
    folder=root/'results/S7_3';out=folder/'analysis';figdir=out/'figures'
    figdir.mkdir(parents=True,exist_ok=True)
    data=[]; jobs=[]
    for rp in sorted((folder/'receipts').glob('*.json')):
        r=json.loads(rp.read_text(encoding='utf8'))
        if r.get('status')!='complete':
            print('[CAUTION] Excluding unresolved receipt',rp);continue
        metrics=next((x for x in r['outputs'] if x.endswith('_metrics.csv')),None)
        if not metrics:raise RuntimeError(f'Receipt lacks metrics: {rp}')
        df=pd.read_csv(root/metrics)
        if len(df)!=72:raise RuntimeError('Expected 72 circuits for each block')
        if not (df['shots']==4096).all():raise RuntimeError('Unexpected shots per circuit')
        if not (df['optimal_hits']>=0).all() or not (df['optimal_hits']<=4096).all():raise RuntimeError('Invalid counts')
        data.append(df)
        jobs.append({'block':r['block'],'job_id':r.get('job_id'), 'actual_ru':r.get('actual_ru'),
                     'calibration':r.get('calibration'),'submitted_utc':r.get('submitted_utc')})
    if not data:print('No completed S7.3 blocks yet.');return
    df=pd.concat(data,ignore_index=True)
    df.to_csv(out/'S7_3_all_circuit_metrics.csv',index=False)
    pd.DataFrame(jobs).to_csv(out/'S7_3_job_usage.csv',index=False)
    groups=[];perjob=[]
    for (depth,factor),g in df.groupby(['depth','fold_factor']):
        hits=int(g.optimal_hits.sum());shots=int(g.shots.sum())
        lo,hi=wilson(hits,shots)
        groups.append({'depth':int(depth),'fold_factor':int(factor),'jobs':g.block.nunique(),
                       'pubs':len(g),'shots':shots,'optimal_hits':hits,'p_opt':hits/shots,
                       'shot_only_ci_low':lo,'shot_only_ci_high':hi,
                       'two_qubit_gates':int(g.isa_two_qubit_gates.iloc[0]),
                       'mean_depth':float(g.isa_depth.mean()),
                       'ideal_popt':float(g.ideal_popt.iloc[0])})
        for b, gb in g.groupby('block'):
            perjob.append({'block':int(b),'depth':int(depth),'fold_factor':int(factor),
                           'shots':int(gb.shots.sum()),'optimal_hits':int(gb.optimal_hits.sum()),
                           'p_opt':gb.optimal_hits.sum()/gb.shots.sum()})
    a=pd.DataFrame(groups).sort_values(['depth','fold_factor'])
    b=pd.DataFrame(perjob).sort_values(['block','depth','fold_factor'])
    a.to_csv(out/'S7_3_aggregate.csv',index=False)
    b.to_csv(out/'S7_3_by_job.csv',index=False)

    fig,ax=plt.subplots(figsize=(8.0,5.2))
    for d,g in a.groupby('depth'):
        ax.errorbar(g.fold_factor,g.p_opt*100,
                    yerr=[(g.p_opt-g.shot_only_ci_low)*100,(g.shot_only_ci_high-g.p_opt)*100],
                    marker='o',capsize=4,label=f'QAOA p={d}')
    ax.axhline(100/256,linestyle='--',color='gray',label='Uniform reference: 1/256')
    ax.set(title='S7.3: noise amplification preserving ideal unitary',xlabel='Native 2Q gate folding factor',ylabel='Measured exact-optimum probability (%)',xticks=[1,3,5]);ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figdir/'01_popt_by_noise_factor.png',dpi=200);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.0,5.2))
    for d,g in a.groupby('depth'):
        ax.plot(g.two_qubit_gates,g.p_opt*100,marker='o',label=f'QAOA p={d}')
        for _,r in g.iterrows():ax.annotate(f'{int(r.fold_factor)}×',(r.two_qubit_gates,r.p_opt*100),xytext=(5,4),textcoords='offset points')
    ax.axhline(100/256,linestyle='--',color='gray',label='Uniform 1/256')
    ax.set(title='Noise response versus physical two-qubit gate count',xlabel='Native two-qubit operations',ylabel='P(opt) (%)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figdir/'02_popt_by_two_qubit_gates.png',dpi=200);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.0,5.2))
    for (d,f),g in b.groupby(['depth','fold_factor']):
        ax.plot(g.block,g.p_opt*100,marker='o',label=f'p={d} / {f}×')
    ax.set(title='Per-job results (blocks are not distinct calibrations)',xlabel='IBM job/block',ylabel='P(opt) (%)');ax.legend(ncol=2);ax.grid(alpha=.2)
    ax.set_xticks(sorted(b.block.unique()))
    fig.tight_layout();fig.savefig(figdir/'03_per_job_variability.png',dpi=200);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.0,5.2))
    for d,g in a.groupby('depth'):
        ax.plot(g.fold_factor,g.p_opt*100,marker='o',label=f'p={d} hardware')
        ax.axhline(float(g.ideal_popt.iloc[0])*100,linestyle=':',label=f'p={d} ideal')
    ax.set(title='Ideal target stays constant while physical noise increases',xlabel='Gate folding factor',ylabel='P(opt) (%)',xticks=[1,3,5]);ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figdir/'04_ideal_vs_folded.png',dpi=200);plt.close(fig)

    # Descriptive rather than causal/mitigation inference. Experiment is supplementary.
    lines=['# S7.3 native two-qubit gate folding — exploratory robustness results','',
           f'Completed job blocks: **{len(jobs)}/3**.','',
           'A fixed compiled QAOA circuit was folded by replacing each native two-qubit gate',
           'with G(G^-1 G)^k, producing odd 1×, 3× and 5× two-qubit counts while',
           'preserving the intended ideal unitary. No further transpilation was performed.','',
           'These levels are physical gate-count multipliers, not independently verified absolute noise strengths.','',
           '| QAOA depth | Folding | 2Q gates | Shots | P(opt) | Shot-only Wilson 95% |',
           '|---:|---:|---:|---:|---:|---|']
    for _,r in a.iterrows():
        lines.append(f'| {int(r.depth)} | {int(r.fold_factor)}× | {int(r.two_qubit_gates)} | {int(r.shots):,} | {100*r.p_opt:.2f}% | {100*r.shot_only_ci_low:.2f}–{100*r.shot_only_ci_high:.2f}% |')
    lines+=['','**Limitations:** Hardware distribution may approach a floor well before 5×; QAOA p=1',
            'and p=4 have different compiled base mappings. The meaningful isolation is **within each depth**',
            'across fold factors. Multiple PUBs in one job do not imply multiple calibration observations.',
            'Shot-only intervals must not be interpreted as across-day hardware uncertainty.',
            'No quantum advantage or guaranteed ZNE improvement is claimed.',
            'Total QPU RU (if reported): '+str(sum(float(x['actual_ru']) for x in jobs if x['actual_ru'] is not None)),
            '']
    (out/'S7_3_results_summary.md').write_text('\n'.join(lines),encoding='utf8')
    print(f'Saved {len(a)} combinations, {len(jobs)} jobs, 4 PNG charts to {figdir}')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT)
    args=ap.parse_args();analyze(args.root.resolve())
