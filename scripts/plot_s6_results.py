"""S6 / S6.2 -- live charts and auditable analysis from real IBM results.

From the project root, in a SEPARATE PowerShell terminal:
  python scripts/plot_s6_results.py
  python scripts/plot_s6_results.py --watch --refresh 20

Without an S6.2 plan, plots the latest completed baseline S6 job.
With S6.2 plan, plots baseline + all completed S6.2 independent jobs.
Never contacts IBM. Does not create or submit quantum circuits.

Requires: pip install numpy pandas matplotlib
All graphs are separate, interactive matplotlib windows (also exported as PNG).
"""
from __future__ import annotations
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson(successes: int, shots: int, z: float=1.96) -> tuple[float, float]:
    if shots <= 0:
        return (np.nan, np.nan)
    p=successes/shots
    den=1+z*z/shots
    mid=(p+z*z/(2*shots))/den
    radius=z*np.sqrt(p*(1-p)/shots+z*z/(4*shots*shots))/den
    return max(0.0,mid-radius),min(1.0,mid+radius)


def read_job(root: Path, manifest_path: Path, label: str) -> dict:
    m=json.loads(manifest_path.read_text(encoding='utf-8'))
    if m.get('status')!='complete' or m.get('mode')!='hardware':
        raise ValueError(f'Incomplete hardware manifest {manifest_path}')
    outs=m.get('outputs',{})
    if not {'measured_summary','raw_counts'} <= set(outs):
        raise ValueError(f'Missing CSV outputs in {manifest_path}')
    summary=root/outs['measured_summary']; counts=root/outs['raw_counts']
    return read_pair(summary,counts,label,manifest=m,manifest_path=manifest_path)


def read_pair(summary: Path, counts: Path, label: str,
              manifest: dict | None = None, manifest_path: Path | None=None) -> dict:
    if not (summary.is_file() and counts.is_file()):
        raise FileNotFoundError(f'Missing measured data: {summary} or {counts}')
    sm=pd.read_csv(summary,dtype={'scenario':str,'arm':str,'job_id':str,'best_observed_ticker_bits':str})
    rc=pd.read_csv(counts,dtype={'scenario':str,'arm':str,'job_id':str,
                                'qiskit_bitstring':str,'ticker_order_bits':str})
    required_s={'scenario','depth','arm','job_id','shots','optimal_hits',
        'measured_probability_exact_optimum','ideal_probability_exact_optimum',
        'measured_expected_objective_gap','measured_mean_cash_weight',
        'measured_mean_traded_notional','total_variation_from_ideal'}
    required_c={'scenario','depth','arm','job_id','qiskit_bitstring','ticker_order_bits','counts'}
    if not required_s <= set(sm) or not required_c <= set(rc):
        raise ValueError(f'Unexpected S6 CSV schema for {summary}')
    if len(sm)!=len(sm.drop_duplicates(['scenario','depth','arm'])):
        raise ValueError('Duplicate summary circuit rows within a job')
    sm['run']=label;rc['run']=label
    sm['depth']=sm['depth'].astype(int);rc['depth']=rc['depth'].astype(int)
    rc['counts']=rc['counts'].astype(int)
    if (rc['counts'] < 0).any() or (sm['shots'] <= 0).any():
        raise ValueError('Invalid shot counts')
    if not (rc['qiskit_bitstring'].str.len()==rc['ticker_order_bits'].str.len()).all():
        raise ValueError('Ticker and Qiskit bitstring length mismatch')
    if not (rc['qiskit_bitstring'].str[::-1]==rc['ticker_order_bits']).all():
        raise ValueError('Ticker order was not reversed from Qiskit bit order')
    a=rc.groupby(['scenario','depth','arm'],dropna=False)['counts'].sum()
    b=sm.set_index(['scenario','depth','arm'])['shots'].astype(int)
    if not a.index.equals(b.index):
        a=a.sort_index();b=b.sort_index()
    if not a.equals(b):
        raise ValueError(f'Counts do not sum to reported shots for {summary}')
    if (sm['job_id'].nunique()!=1 or rc['job_id'].nunique()!=1 or sm['job_id'].iloc[0]!=rc['job_id'].iloc[0]):
        raise ValueError('Job ID mismatch')
    return {'summary':sm,'counts':rc,'manifest':manifest or {},'manifest_path':manifest_path,
            'label':label,'job_id':sm['job_id'].iloc[0],
            'source_summary':summary,'source_counts':counts}


def discover(root: Path, manual_summary: str | None=None,
             manual_counts: str | None=None, plan_path: str | None=None) -> tuple[list[dict],dict | None]:
    if manual_summary:
        sm=Path(manual_summary).resolve()
        if manual_counts:
            ct=Path(manual_counts).resolve()
        elif sm.name.endswith('_measured_summary.csv'):
            ct=sm.with_name(sm.name.replace('_measured_summary.csv','_raw_counts.csv'))
        else:
            raise ValueError('Provide --counts for this summary filename')
        return [read_pair(sm,ct,'baseline')],None
    pp=Path(plan_path).resolve() if plan_path else root/'results'/'S6_2'/'U8_L3_T0.001_s62_plan.json'
    if pp.is_file():
        plan=json.loads(pp.read_text(encoding='utf-8'))
        path=root/plan['baseline_manifest']
        if sha256(path)!=plan['baseline_manifest_sha256']:
            raise ValueError('S6 baseline manifest does not match S6.2 plan')
        jobs=[read_job(root,path,'baseline')]
        for i in range(1,plan['repetitions_after_baseline']+1):
            rec=root/'results'/'S6_2'/f's62_replicate_{i:02d}.json'
            if not rec.exists():
                continue
            r=json.loads(rec.read_text(encoding='utf-8'))
            if r.get('status')!='complete':
                print(f'[NOTE] Repeat {i}: {r.get("status")}; not included in plots.',file=sys.stderr)
                continue
            rp=root/r['manifest_path']
            m=json.loads(rp.read_text(encoding='utf-8'))
            if m.get('job_id')!=r.get('job_id') or m.get('backend_name')!=plan['backend_name']:
                raise ValueError(f'S6.2 repeat {i} job/backend changed')
            if m.get('input_provenance')!=plan['input_provenance']:
                raise ValueError(f'S6.2 repeat {i} input fingerprint mismatch')
            if m.get('shots_per_circuit')!=plan['shots_per_circuit']:
                raise ValueError(f'S6.2 repeat {i} shot-budget mismatch')
            jobs.append(read_job(root,rp,f'rep{i:02d}'))
        return jobs,plan
    files=sorted((root/'results'/'S6').glob('*_s6_hardware_*.json'),key=lambda p:p.stat().st_mtime,reverse=True)
    for file in files:
        try:
            d=json.loads(file.read_text(encoding='utf-8'))
            if d.get('status')=='complete' and d.get('mode')=='hardware' and d.get('outputs'):
                return [read_job(root,file,'baseline')],None
        except (ValueError,KeyError):
            continue
    raise FileNotFoundError('No complete S6 job CSVs found in results/S6. Run S6 first or give --summary CSV.')


def audit(jobs: list[dict], scenario: str, plan: dict | None):
    seen=set()
    baseline_meta=jobs[0]['manifest']
    base_cases={(e['scenario'],e['depth'],e['arm']):e for e in baseline_meta.get('cases',[])}
    for job in jobs:
        if job['job_id'] in seen:
            raise ValueError('Duplicate IBM job ID: independent repetitions cannot reuse one job')
        seen.add(job['job_id'])
        sm=job['summary']
        if not (sm['scenario']==scenario).all():
            raise ValueError(f'Unexpected scenario in job {job["job_id"]} - do not pool')
        if len(sm)!=4 or set(sm['depth'])!={1,2} or set(sm['arm'])!={'main','scrambled_cost_control'}:
            raise ValueError('Expected the exact four matched main/control circuits at p=1,2')
        if job['manifest'] and baseline_meta:
            m=job['manifest']
            if m.get('backend_name')!=baseline_meta.get('backend_name') or m.get('input_provenance')!=baseline_meta.get('input_provenance'):
                raise ValueError('Backend or source inputs differ between IBM jobs')
            for key in ('seed_transpiler','optimization_level','control','shots_per_circuit'):
                if m.get(key)!=baseline_meta.get(key):
                    raise ValueError(f'Protocol parameter {key} changed across repetitions')
            newcases={(e['scenario'],e['depth'],e['arm']):e for e in m.get('cases',[])}
            for k,ref in base_cases.items():
                if k not in newcases:
                    raise ValueError(f'Missing circuit {k} in job {job["job_id"]}')
                this=newcases[k]
                if not np.allclose(this.get('angles',[]),ref.get('angles',[]),atol=1e-12,rtol=0):
                    raise ValueError(f'Frozen angles changed for {k}')
                a=ref.get('transpilation',{}); b=this.get('transpilation',{})
                for field in ('native_two_qubit_gates','transpiled_depth','initial_layout','final_index_layout','isa_qasm_sha256'):
                    if field in a and field in b and a[field]!=b[field]:
                        print(f'[CAUTION] {job["label"]} circuit {k}: {field} changed since baseline; '
                              'do not attribute all differences solely to noise.',file=sys.stderr)
    return True


def combine(jobs: list[dict]) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    df=pd.concat([j['summary'] for j in jobs],ignore_index=True)
    counts=pd.concat([j['counts'] for j in jobs],ignore_index=True)
    metrics=[]
    for (scenario,depth,arm),g in df.groupby(['scenario','depth','arm'],sort=True):
        nhits=int(g['optimal_hits'].sum()); nshots=int(g['shots'].sum()); lo,hi=wilson(nhits,nshots)
        w=g['shots'].to_numpy(dtype=float)
        out={'scenario':scenario,'depth':int(depth),'arm':arm,'jobs':len(g),
             'shots':nshots,'optimal_hits':nhits,'p_opt':nhits/nshots,
             'shot_only_wilson95_low':lo,'shot_only_wilson95_high':hi,
             'ideal_p_opt':float(g['ideal_probability_exact_optimum'].iloc[0])}
        for m in ('measured_expected_objective_gap','measured_mean_cash_weight',
                  'measured_mean_traded_notional','total_variation_from_ideal'):
            out[m]=float(np.average(g[m],weights=w))
            out[m+'_between_job_sd']=float(g[m].std(ddof=1)) if len(g)>1 else np.nan
        out['p_opt_between_job_sd']=float(g['measured_probability_exact_optimum'].std(ddof=1)) if len(g)>1 else np.nan
        metrics.append(out)
    return df,counts,pd.DataFrame(metrics)


def paired_depth_summary(df:pd.DataFrame,seed:int=2607)->dict:
    main=df[df['arm']=='main']
    vals=main.pivot(index='run',columns='depth',values='measured_probability_exact_optimum')
    if not {1,2}<=set(vals.columns) or vals[[1,2]].isna().any().any():
        return {}
    diff=(vals[1]-vals[2]).to_numpy(dtype=float)
    out={'jobs':len(diff),'mean_p1_minus_p2':float(np.mean(diff)),
         'run_differences':dict(zip(vals.index, map(float,diff)))}
    if len(diff)>=3:
        # Cluster resampling of independently submitted jobs: exploratory with n≈5.
        rng=np.random.default_rng(seed)
        samples=rng.choice(diff,size=(12000,len(diff)),replace=True).mean(axis=1)
        out['exploratory_job_bootstrap95']=[float(x) for x in np.quantile(samples,[.025,.975])]
    return out


def save_figure(fig,folder:Path,name:str):
    folder.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder/f'{name}.png',dpi=165,bbox_inches='tight')
    fig.canvas.draw_idle()


def setup_fig(name: str, figsize=(9,5.5)):
    fig=plt.figure(num=name,figsize=figsize)
    fig.clf()
    return fig,fig.add_subplot(111)


def plot_all(root:Path,jobs:list[dict],df:pd.DataFrame,counts:pd.DataFrame,
             aggregated:pd.DataFrame,scenario:str,out_dir:Path):
    # 1: ideal versus experimental p(opt), with shot-only Wilson limits.
    fig,ax=setup_fig('01 - Ideal versus hardware P(opt)')
    xs=np.array([1,2]); widths=.24
    data=aggregated.set_index(['depth','arm'])
    ideal=[data.loc[(p,'main'),'ideal_p_opt']*100 for p in xs]
    main=[data.loc[(p,'main'),'p_opt']*100 for p in xs]
    ctrl=[data.loc[(p,'scrambled_cost_control'),'p_opt']*100 for p in xs]
    ax.bar(xs-widths,ideal,widths,label='Noiseless ideal (S5)')
    for x0,vals,arm,label in [(xs,main,'main','IBM main'),
                              (xs+widths,ctrl,'scrambled_cost_control','IBM scrambled control')]:
        lower=np.array([data.loc[(p,arm),'shot_only_wilson95_low']*100 for p in xs]);
        upper=np.array([data.loc[(p,arm),'shot_only_wilson95_high']*100 for p in xs]);
        ax.bar(x0,vals,widths,label=label,yerr=[np.array(vals)-lower,upper-np.array(vals)],
               capsize=4)
    ax.set_xticks(xs,['p=1','p=2']);ax.set_ylabel('Exact-optimum probability (%)')
    ax.set_title(f'{scenario}: ideal vs IBM QPU · {len(jobs)} job(s)')
    ax.legend();ax.grid(axis='y',alpha=.2)
    ax.text(.01,-.17,'Whiskers: pooled shot-only Wilson 95%; not independent-job confidence limits.',
            transform=ax.transAxes,fontsize=9)
    save_figure(fig,out_dir,'01_probability_ideal_vs_hardware')

    # 2: paired per-job results (shows drift and reproducibility).
    fig,ax=setup_fig('02 - Reproducibility across separate IBM jobs')
    main_df=df[df['arm']=='main']
    pivot=main_df.pivot(index='run',columns='depth',values='measured_probability_exact_optimum')
    for label,rr in pivot.iterrows():
        ax.plot([1,2],[rr[1]*100,rr[2]*100],marker='o',alpha=.8,label=label)
    ax.set_xticks([1,2],['p=1','p=2']);ax.set_xlim(.75,2.25)
    ax.set_ylabel('Exact-optimum probability (%)');ax.set_title('Each line is one separate IBM job (main circuits)')
    ax.grid(alpha=.2);ax.legend(title='IBM job',loc='best',fontsize=9)
    save_figure(fig,out_dir,'02_per_job_depth_comparison')

    # 3-6: expected objective gap, mean cash, mean turnover, TV distance.
    specifications=[('measured_expected_objective_gap','Expected financial objective gap',
                    'Cost units / month','03_expected_objective_gap'),
                    ('measured_mean_cash_weight','Expected cash allocation','Weight (%)','04_cash_allocation'),
                    ('measured_mean_traded_notional','Mean one-way ETF turnover','Notional (%)','05_turnover'),
                    ('total_variation_from_ideal','Total variation distance from ideal','TVD (0 to 1)','06_distribution_distance')]
    optimum_cash=None
    original=root/'results'/'S4'
    # If original S4 CSV is present, use exact optimum's ETF selection to set cash benchmark.
    if jobs[0].get('manifest'):
        provenance=jobs[0]['manifest'].get('input_provenance',{})
        csv_path=original/f"{provenance.get('universe','U8')}_{provenance.get('decision_date','')}_exact_optima.csv"
        if csv_path.exists():
            ex=pd.read_csv(csv_path,dtype={'bitstring':str})
            matching=ex[ex['scenario']==scenario]
            if not matching.empty and 'cash_weight' in matching:
                optimum_cash=float(matching.iloc[0]['cash_weight'])
    if optimum_cash is None and 'best_observed_ticker_bits' in df:
        cand=df[(df['arm']=='main')&(df['best_observed_gap_monthly']<1e-10)]
        if not cand.empty:
            b=cand.iloc[0]['best_observed_ticker_bits']
            if isinstance(b,str) and set(b)<={'0','1'}:
                optimum_cash=1-b.count('1')/len(b)
    for metric,heading,ylab,name in specifications:
        fig,ax=setup_fig(name)
        for arm,label in [('main','Main QAOA'),('scrambled_cost_control','Scrambled control')]:
            g=aggregated[aggregated['arm']==arm].sort_values('depth')
            values=g[metric].to_numpy(float)
            if metric in ('measured_mean_cash_weight','measured_mean_traded_notional'):
                values=values*100
            ax.plot(g['depth'],values,marker='o',linewidth=2,label=label)
            if len(jobs)>=2:
                sd=g[metric+'_between_job_sd'].to_numpy(float)
                if metric in ('measured_mean_cash_weight','measured_mean_traded_notional'):
                    sd=sd*100
                ax.errorbar(g['depth'],values,yerr=sd,fmt='none',capsize=4,alpha=.7)
        if metric=='measured_mean_cash_weight' and optimum_cash is not None:
            ax.axhline(optimum_cash*100,linestyle='--',label='Exact optimum cash')
        ax.set_xticks([1,2],['p=1','p=2']);ax.set_xlim(.75,2.25)
        ax.set_ylabel(ylab);ax.set_title(f'{heading} · {scenario}')
        ax.grid(alpha=.2);ax.legend()
        save_figure(fig,out_dir,name)

    # 7: top most frequently sampled portfolios, with Qiskit -> ETF bit order.
    top=counts.groupby('ticker_order_bits')['counts'].sum().nlargest(14).index.tolist()
    g=counts[counts['ticker_order_bits'].isin(top)].groupby(['depth','arm','ticker_order_bits'])['counts'].sum()
    matrix=np.zeros((4,len(top)),dtype=float)
    for row,(p,arm) in enumerate([(1,'main'),(1,'scrambled_cost_control'),
                                   (2,'main'),(2,'scrambled_cost_control')]):
        nshots=int(df[(df['depth']==p)&(df['arm']==arm)]['shots'].sum())
        matrix[row]=[100*g.get((p,arm,b),0)/nshots for b in top]
    fig,ax=setup_fig('07 - Measured portfolio bitstring distribution',figsize=(12,5))
    im=ax.imshow(matrix,aspect='auto')
    ax.set_xticks(np.arange(len(top)),top,rotation=55,ha='right',fontsize=9)
    ax.set_yticks(np.arange(4),['p=1 main','p=1 scrambled','p=2 main','p=2 scrambled'])
    ax.set_title('Most frequently sampled ETF selections (ticker-order bitstrings)')
    ax.set_xlabel('1 = buy/hold 12.5% ETF block; 0 = no ETF position')
    fig.colorbar(im,ax=ax,label='Observed frequency (%)')
    save_figure(fig,out_dir,'07_bitstring_distribution')

    # 8/9: physical circuit resource demands from stored IBM manifest.
    resource_rows=[]
    for job in jobs:
        for entry in job['manifest'].get('cases',[]):
            trans=entry.get('transpilation') or {}
            if trans:
                resource_rows.append({'depth':entry['depth'],'arm':entry['arm'],
                                      'run':job['label'],
                                      'transpiled_depth':trans.get('transpiled_depth',np.nan),
                                      'native_two_qubit_gates':trans.get('native_two_qubit_gates',np.nan)})
    if resource_rows:
        res=pd.DataFrame(resource_rows)
        for field,title,name in [('transpiled_depth','ISA circuit depth','08_isa_depth'),
                                 ('native_two_qubit_gates','Native two-qubit gates','09_two_qubit_gates')]:
            fig,ax=setup_fig(name)
            for arm,label in [('main','Main'),('scrambled_cost_control','Control')]:
                groups=res[res['arm']==arm].groupby('depth')[field]
                depths=sorted(groups.groups)
                values=[groups.get_group(p).mean() for p in depths]
                ax.plot(depths,values,marker='o',label=label)
            ax.set_xticks([1,2],['p=1','p=2']);ax.set_ylabel(field.replace('_',' '))
            ax.set_title(title+' · transpiled for real IBM backend')
            ax.grid(alpha=.2);ax.legend()
            save_figure(fig,out_dir,name)


def write_analysis(jobs:list[dict],df:pd.DataFrame,aggregated:pd.DataFrame,
                   paired:dict,out_dir:Path,scenario:str):
    out_dir.mkdir(parents=True,exist_ok=True)
    aggregated.to_csv(out_dir/'s6_s62_aggregate_metrics.csv',index=False,float_format='%.12g')
    df.to_csv(out_dir/'s6_s62_by_job.csv',index=False,float_format='%.12g')
    (out_dir/'s6_s62_paired_depth_results.json').write_text(json.dumps(paired,indent=2),encoding='utf-8')
    lines=[f'# S6/S6.2 hardware analysis — {scenario}',
           f'Independent IBM jobs: **{len(jobs)}**',
           '', '## Primary measure',
           'Each QPU job has four paired circuits: p=1/p=2 main and scrambled controls.',
           'Wilson intervals pool shots and capture shot sampling uncertainty only; they do not measure calibration drift.',
           'The job-level bootstrap is exploratory because the sample of hardware jobs is small.',
           'Scrambled-cost controls preserve circuit interaction support but are NOT uniform-random noise controls.',
           '', '## Per-circuit aggregate',
           '```',aggregated[['depth','arm','jobs','optimal_hits','shots','p_opt',
                            'measured_expected_objective_gap','measured_mean_cash_weight',
                            'measured_mean_traded_notional']].to_string(index=False),
           '```','','## Paired main depth result', '```json',json.dumps(paired,indent=2),'```',
           '', '## Interpretation limits',
           '- No quantum advantage claim: eight-bit exhaustive enumeration and simulated annealing remain efficient.',
           '- The observed circuit-depth effect can be associated with noise, routing, gate depth and time variation; it is not causal proof.',
           '- Financial objective gap is not directly an investment return shortfall.',
           '- Expected cash/turnover are distribution averages, not individual selected ETF portfolios.',
           '- Repeated jobs over different time windows are more informative about drift than multiple circuits in one job.',
           '- Noisy QAOA versus simulated annealing must report differing compute resources transparently.',
           '', '## IBM job IDs']
    lines += [f"- {j['label']}: `{j['job_id']}`" for j in jobs]
    (out_dir/'S6_S6_2_analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def render(args)->int:
    jobs,plan=discover(args.root,args.summary,args.counts,args.plan)
    selected=args.scenario or (plan['scenarios'][0] if plan else jobs[0]['summary'].iloc[0]['scenario'])
    audit(jobs,selected,plan)
    df,counts,ag=combine(jobs)
    paired=paired_depth_summary(df)
    output=args.output or (args.root/'results'/'S6_2'/'figures')
    write_analysis(jobs,df,ag,paired,output,selected)
    plot_all(args.root,jobs,df,counts,ag,selected,output)
    print(f'\nS6/S6.2 dashboard: {len(jobs)} independent IBM job(s); scenario {selected}')
    print(ag[['depth','arm','jobs','optimal_hits','shots','p_opt','measured_expected_objective_gap',
              'measured_mean_cash_weight','measured_mean_traded_notional']].to_string(index=False))
    if paired:
        print(f"\nPaired p=1 minus p=2 (main) = {100*paired['mean_p1_minus_p2']:.2f} percentage points")
        if 'exploratory_job_bootstrap95' in paired:
            l,u=paired['exploratory_job_bootstrap95']
            print(f'Exploratory across-job bootstrap 95% interval: {l*100:.2f} to {u*100:.2f} pp')
    print(f'\nCharts and analysis files saved in: {output}')
    return len(jobs)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',type=Path,default=ROOT,help='Repository root')
    p.add_argument('--summary',help='Single S6 measured_summary.csv to inspect outside the repository')
    p.add_argument('--counts',help='Matching raw_counts.csv when using --summary')
    p.add_argument('--plan',help='S6.2 protocol plan JSON; autodetects by default')
    p.add_argument('--scenario',default=None)
    p.add_argument('--output',type=Path,default=None,help='PNG/CSV output directory')
    p.add_argument('--no-show',action='store_true',help='Save PNG figures without opening windows')
    p.add_argument('--watch',action='store_true',help='Refresh plots when new IBM results appear')
    p.add_argument('--refresh',type=int,default=20,help='Watch-mode refresh interval in seconds')
    args=p.parse_args(argv)
    args.root=args.root.resolve()
    if args.output:
        args.output=args.output.resolve()
    if args.watch and args.no_show:
        p.error('--watch cannot be combined with --no-show')
    if args.refresh<2:
        p.error('Use --refresh >= 2')
    jobs_seen=-1
    try:
        while True:
            try:
                n=render(args)
            except (FileNotFoundError,ValueError) as exc:
                print(f'[DATA ERROR] {exc}',file=sys.stderr)
                if not args.watch:
                    raise SystemExit(2) from exc
                n=jobs_seen
            if not args.watch:
                if not args.no_show:
                    print('Close the figure windows to return to the terminal.')
                    plt.show()
                else:
                    plt.close('all')
                break
            if n!=jobs_seen:
                print(f'\nLive mode: {n} IBM job(s) found. Refreshing every {args.refresh} seconds. Ctrl+C to exit.')
                jobs_seen=n
            plt.show(block=False)
            plt.pause(args.refresh)
    except KeyboardInterrupt:
        print('\nS6/S6.2 monitoring stopped by user.')

if __name__=='__main__':
    main()
