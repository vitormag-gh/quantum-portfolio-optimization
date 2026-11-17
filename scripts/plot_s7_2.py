"""S7.2 offline ablation figure generator: no IBM access, no blocking GUI.

    python scripts/plot_s7_2.py
    python scripts/plot_s7_2.py --show    # keeps windows open until closed

Reads completed immutable S7.2 job receipts, manifests and measured summaries.
Reports paired differences by job and shot-level Wilson limits separately.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # save images; do not block PowerShell
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
SCENARIOS=('L3_T0.001','L3_T0','L10_T0.001','L0_T0.001')
DEPTHS=(1,2,3,4)

def read_json(p):return json.loads(p.read_text(encoding='utf8'))

def load_runs(root):
    d=root/'results/S7_2/receipts'
    rows=[]; resource=[]
    if not d.is_dir():return pd.DataFrame(),pd.DataFrame()
    for p in sorted(d.glob('*.json')):
        r=read_json(p)
        if r.get('status')!='complete':continue
        mp=root/r['manifest_path']
        m=read_json(mp)
        if m.get('status')!='complete':continue
        source=root/m['outputs']['summary']
        df=pd.read_csv(source,dtype={'best_observed_ticker_bits':str})
        if len(df)!=m['circuit_count']:
            raise ValueError(f'Manifest vs CSV mismatched number of circuits {source}')
        if not (df['shots']==m['shots_per_circuit']).all():
            raise ValueError(f'Circuit shots mismatch: {source}')
        df['slot']=r['slot'];df['repetition']=int(r['slot'].split(':')[1]);df['run_id']=m['run_id']
        df['backend_name']=m['backend_name'];df['submitted_utc']=m.get('submitted_utc')
        bypub={i:e for i,e in enumerate(m['cases'])}
        df['isa_depth']=df['pub_index'].map(lambda i:bypub[int(i)]['transpiled_depth'])
        df['isa_2q']=df['pub_index'].map(lambda i:bypub[int(i)]['native_2q_gates'])
        rows.append(df)
        resource.append({'slot':r['slot'],'scenario':str(df['scenario'].iloc[0]),
                         'run_id':m['run_id'],'job_id':m['job_id'],
                         'actual_ru':m.get('actual_resource_units'),
                         'qpu_circuits':m['circuit_count'],
                         'shots_per_circuit':m['shots_per_circuit']})
    return (pd.concat(rows,ignore_index=True),pd.DataFrame(resource)) if rows else (pd.DataFrame(),pd.DataFrame())

def weighted_mean(x,w):return float(np.average(np.asarray(x,dtype=float),weights=np.asarray(w,dtype=float)))

def wilson(k,n,z=1.959963984540054):
    if n==0:return (np.nan,np.nan)
    p=k/n; d=1+z*z/n; centre=(p+z*z/(2*n))/d
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (centre-half,centre+half)

def analysis(df):
    agg=[]
    for (s,p,arm),g in df.groupby(['scenario','depth','arm']):
        shots=int(g['shots'].sum());hits=int(g['optimal_hits'].sum());low,high=wilson(hits,shots)
        agg.append({'scenario':s,'depth':int(p),'arm':arm,'jobs':int(g['job_id'].nunique()),
                    'shots':shots,'optimal_hits':hits,'p_opt':hits/shots,
                    'shot_wilson95_low':low,'shot_wilson95_high':high,
                    'mean_objective_gap':weighted_mean(g['measured_expected_objective_gap'],g['shots']),
                    'mean_cash':weighted_mean(g['measured_mean_cash_weight'],g['shots']),
                    'mean_turnover':weighted_mean(g['measured_mean_traded_notional'],g['shots']),
                    'mean_tvd':weighted_mean(g['total_variation_from_ideal'],g['shots']),
                    'mean_isa_depth':float(g['isa_depth'].mean()),
                    'mean_isa_2q':float(g['isa_2q'].mean()),
                    'ideal_p_opt':float(g['ideal_probability_exact_optimum'].mean())})
    out=pd.DataFrame(agg)
    paired=[]
    main=df[df['arm']=='main']
    for (s,j),grp in main.groupby(['scenario','slot']):
        bydepth={int(row['depth']):float(row['measured_probability_exact_optimum']) for _,row in grp.iterrows()}
        paired.append({'scenario':s,'slot':j,'repetition':int(grp['repetition'].iloc[0]),
                       **{f'p{d}':bydepth.get(d,float('nan')) for d in DEPTHS},
                       'p1_minus_p2':bydepth.get(1,float('nan'))-bydepth.get(2,float('nan')),
                       'p2_minus_p4':bydepth.get(2,float('nan'))-bydepth.get(4,float('nan'))})
    return out,pd.DataFrame(paired)

def job_uncertainty_and_contrasts(df, paired):
    """Small-sample exploratory bootstraps; same-day jobs not independent calibrations."""
    rng=np.random.default_rng(20261116)
    by_job=[]
    main=df[df['arm']=='main']
    for (sid,depth),g in main.groupby(['scenario','depth']):
        x=np.asarray(g['measured_probability_exact_optimum'],dtype=float)
        if len(x)>1:
            samples=rng.choice(x,size=(5000,len(x)),replace=True).mean(axis=1)
            low,high=np.quantile(samples,[.025,.975])
        else:low=high=float('nan')
        by_job.append({'scenario':sid,'depth':int(depth),'jobs':len(x),
                       'job_mean_p_opt':float(x.mean()),'exploratory_bootstrap_low':low,
                       'exploratory_bootstrap_high':high})
    ref=main[main.scenario=='L3_T0.001']
    contrasts=[]
    for sid in SCENARIOS:
        if sid=='L3_T0.001':continue
        a=main[main.scenario==sid]
        for depth in DEPTHS:
            left=a[a.depth==depth].set_index('repetition')
            right=ref[ref.depth==depth].set_index('repetition')
            overlapping=left.index.intersection(right.index)
            for idx in overlapping:
                aa=left.loc[idx];rr=right.loc[idx]
                contrasts.append({'scenario':sid,'reference':'L3_T0.001','depth':depth,
                                  'repetition':int(idx),
                                  'probability_difference_vs_reference':float(aa['measured_probability_exact_optimum']-rr['measured_probability_exact_optimum']),
                                  'objective_gap_difference_vs_reference':float(aa['measured_expected_objective_gap']-rr['measured_expected_objective_gap'])})
    depth_cis=[]
    for sid,g in paired.groupby('scenario'):
        for delta in ('p1_minus_p2','p2_minus_p4'):
            x=g[delta].dropna().to_numpy(dtype=float)
            if len(x)>1:
                boots=rng.choice(x,size=(5000,len(x)),replace=True).mean(axis=1)
                lo,hi=np.quantile(boots,[.025,.975])
            else:lo=hi=float('nan')
            depth_cis.append({'scenario':sid,'comparison':delta,'jobs':len(x),
                              'mean_difference':float(x.mean()),
                              'exploratory_job_bootstrap95_low':lo,
                              'exploratory_job_bootstrap95_high':hi})
    return pd.DataFrame(by_job),pd.DataFrame(contrasts),pd.DataFrame(depth_cis)

def chart_contrasts(contrasts,figs):
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    if not contrasts.empty:
        g=contrasts.groupby(['scenario','depth'],as_index=False).agg(
            diff_p=('probability_difference_vs_reference','mean'),
            diff_gap=('objective_gap_difference_vs_reference','mean'))
        for sid in [x for x in SCENARIOS if x!='L3_T0.001']:
            x=g[g.scenario==sid].sort_values('depth')
            axes[0].plot(x.depth,x.diff_p*100,'-o',label=sid)
            axes[1].plot(x.depth,x.diff_gap,'-o',label=sid)
    axes[0].set(ylabel='P(opt) vs matched reference (pp)',title='Ablation: exact optimum probability')
    axes[1].set(ylabel='Gap vs matched reference (model units)',title='Ablation: objective gap')
    for ax in axes:
        ax.axhline(0,color='gray',linewidth=1)
        ax.set(xlabel='QAOA depth p',xticks=list(DEPTHS));ax.grid(alpha=.2)
    handles, labels=axes[1].get_legend_handles_labels()
    if handles:axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(figs/'07_one_factor_ablation_contrasts.png',dpi=180);plt.close(fig)

def chart_depth(agg,figs):
    fig,ax=plt.subplots(figsize=(9.0,5.3))
    for s in SCENARIOS:
        d=agg[(agg.scenario==s)&(agg.arm=='main')].sort_values('depth')
        if d.empty:continue
        ax.plot(d.depth,d.p_opt*100,'-o',label=s+' hardware')
        ax.plot(d.depth,d.ideal_p_opt*100,':',alpha=.65,label=s+' ideal')
    ax.set(xlabel='QAOA depth p',ylabel='Exact optimum probability (%)',title='S7.2 — depth response: hardware and ideal',xticks=list(DEPTHS))
    ax.grid(alpha=.25);ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(figs/'01_depth_vs_optimal_hit.png',dpi=180);plt.close(fig)

def chart_arms(agg,figs):
    scenarios=list(SCENARIOS)
    fig,axs=plt.subplots(2,2,figsize=(10.5,7.5),sharex=True)
    for ax,s in zip(axs.flat,scenarios):
        a=agg[agg.scenario==s]
        for arm in ('main','scrambled_cost_control','uniform_reference_at_p1'):
            x=a[a.arm==arm].sort_values('depth')
            if x.empty:continue
            y=x.p_opt*100
            ax.plot(x.depth,y,'-o',label=arm.replace('_',' '))
        ax.set_title(s);ax.set_xticks(list(DEPTHS));ax.grid(alpha=.2)
        ax.set_ylabel('P(exact optimum), %')
    axs[1,0].set_xlabel('QAOA depth');axs[1,1].set_xlabel('QAOA depth')
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=3,fontsize=8)
    fig.suptitle('S7.2 — original, scrambled-cost, uniform-readout reference',y=1.01)
    fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(figs/'02_controls.png',dpi=180);plt.close(fig)

def chart_objective(agg,figs):
    fig,ax=plt.subplots(figsize=(9,5.1))
    for s in SCENARIOS:
        a=agg[(agg.scenario==s)&(agg.arm=='main')].sort_values('depth')
        if not a.empty:ax.plot(a.depth,a.mean_objective_gap,'-o',label=s)
    ax.set(xlabel='QAOA depth p',ylabel='Expected monthly objective gap (model units)',title='S7.2 — financial objective gap',xticks=list(DEPTHS))
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(figs/'03_objective_gaps.png',dpi=180);plt.close(fig)

def chart_resources(agg,figs):
    fig,ax=plt.subplots(figsize=(9,5.1))
    for s in SCENARIOS:
        a=agg[(agg.scenario==s)&(agg.arm=='main')].sort_values('depth')
        if not a.empty:ax.plot(a.depth,a.mean_isa_2q,'-o',label=s)
    ax.set(xlabel='QAOA depth p',ylabel='Native two-qubit gates',title='S7.2 — compilation resource burden',xticks=list(DEPTHS))
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(figs/'04_native_two_qubit_gates.png',dpi=180);plt.close(fig)

def chart_pairs(paired,figs):
    fig,ax=plt.subplots(figsize=(10,4.8))
    for i,s in enumerate(SCENARIOS):
        a=paired[paired.scenario==s]
        if a.empty:continue
        x=np.arange(len(a))+i*4
        ax.scatter(x,a.p1_minus_p2*100,label=s)
    ax.axhline(0,linewidth=1)
    ax.set(ylabel='p=1 minus p=2 (percentage points)',xlabel='Completed job (grouped by scenario)',title='S7.2 — paired within-job depth contrast')
    ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout();fig.savefig(figs/'05_paired_job_contrasts.png',dpi=180);plt.close(fig)

def chart_financial(agg,figs):
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for s in SCENARIOS:
        a=agg[(agg.scenario==s)&(agg.arm=='main')].sort_values('depth')
        if a.empty:continue
        axes[0].plot(a.depth,a.mean_cash*100,'-o',label=s)
        axes[1].plot(a.depth,a.mean_turnover*100,'-o',label=s)
    axes[0].set(title='Mean cash allocation',ylabel='Cash (%)')
    axes[1].set(title='Mean traded notional',ylabel='Turnover (%)')
    for ax in axes:
        ax.set(xlabel='QAOA depth p',xticks=list(DEPTHS));ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(figs/'06_financial_decisions.png',dpi=180);plt.close(fig)

def run(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--show',action='store_true',help='Open saved PNG images in default OS image app, may block')
    a=ap.parse_args(argv);root=a.root.resolve()
    df,resources=load_runs(root)
    if df.empty:print('No completed S7.2 jobs yet.');return 0
    out=root/'results/S7_2/analysis';figs=out/'figures';figs.mkdir(parents=True,exist_ok=True)
    agg,paired=analysis(df)
    job_ci,contrasts,depth_ci=job_uncertainty_and_contrasts(df,paired)
    df.to_csv(out/'s72_all_circuits.csv',index=False)
    agg.to_csv(out/'s72_aggregates.csv',index=False)
    paired.to_csv(out/'s72_paired_jobs.csv',index=False)
    resources.to_csv(out/'s72_resource_usage.csv',index=False)
    job_ci.to_csv(out/'s72_job_probability_bootstrap_exploratory.csv',index=False)
    contrasts.to_csv(out/'s72_ablation_contrasts_by_job.csv',index=False)
    depth_ci.to_csv(out/'s72_depth_job_bootstrap_exploratory.csv',index=False)
    chart_depth(agg,figs);chart_arms(agg,figs);chart_objective(agg,figs)
    chart_resources(agg,figs);chart_pairs(paired,figs);chart_financial(agg,figs)
    chart_contrasts(contrasts,figs)
    lines=['# S7.2 — Post-hoc component ablations','',
           f'Completed unique jobs: **{len(resources)}**','',
           'Training angles, physical initial layout and number of shots are locked within this extension.',
           'The baseline 28-job primary dataset must remain unchanged and be analyzed separately.',
           'Wilson intervals are shot-only; job-to-job variance and calibration windows must be discussed separately.',
           'The uniform reference is NOT depth/interaction matched: the cost layer may transpile away.',
           'The model objective gap is NOT a realized portfolio return or out-of-sample backtest.',
           'Four repetitions per scenario are exploratory, especially if all submitted on one day.','',
           '## Main hardware results','',
           agg[agg.arm=='main'][['scenario','depth','jobs','p_opt','ideal_p_opt','mean_objective_gap','mean_isa_2q']].to_markdown(index=False,floatfmt='.6g'),
           '', '## Exploratory job-level paired comparisons','',
           depth_ci.to_markdown(index=False,floatfmt='.6g'),
           '', '## Provider usage reported by SDK','',resources.to_markdown(index=False)]
    (out/'S7_2_results.md').write_text('\n'.join(lines),encoding='utf8')
    print(f'Saved {len(resources)} jobs, {len(agg)} circuit groups and 7 figures to {figs}')
    if a.show:
        print('For nonblocking inspection, open the PNG files from File Explorer; this command intentionally never starts a long-running GUI.')
    return 0

if __name__=='__main__':sys.exit(run())
