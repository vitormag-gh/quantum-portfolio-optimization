"""S6.3 graphical analysis: original S6 + all S6.2 + S6.3 hardware jobs.

  python scripts/plot_s6_3_results.py                # save all PNG/CSV/Markdown outputs
  python scripts/plot_s6_3_results.py --show         # open cross-scenario graphs
  python scripts/plot_s6_3_results.py --watch --refresh 30  # rewrite graphs as jobs finish

No IBM connection, no QPU submission. Requires numpy/pandas/matplotlib and the
original scripts/plot_s6_results.py from the S6.2 update. This reuses its
raw-count validation, exact metric calculations and nine graphs per scenario.
The analysis never treats multiple shots from one QPU job as independent jobs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from scripts.run_s6_3 import load_or_init_plan, receipt_path, SCENARIOS  # noqa: E402
from scripts.plot_s6_results import (read_job, discover, audit, combine,  # noqa: E402
    paired_depth_summary, plot_all, write_analysis, setup_fig, save_figure)


def find_jobs(root: Path):
    plan = load_or_init_plan(root)
    base, _ = discover(root, None, None, None)
    if len(base) != 5:
        raise ValueError(f'Expected 5 pre-existing S6/S6.2 results; found {len(base)}')
    grouped = {sid: [] for sid in SCENARIOS}
    grouped['L3_T0.001'].extend(base)
    ids = {x['job_id'] for x in base}
    for slot in plan['schedule']:
        rp = receipt_path(root, slot['slot'])
        if not rp.exists():
            continue
        receipt = json.loads(rp.read_text(encoding='utf-8'))
        if receipt.get('status') != 'complete':
            print(f'[CAUTION] {slot["slot"]} has an unresolved receipt: excluded pending manual review.',file=sys.stderr)
            continue
        if receipt.get('slot') != slot['slot'] or receipt.get('plan_id') != plan['plan_id']:
            raise ValueError('Invalid receipt plan/slot identity.')
        mp = root / receipt['manifest_path']
        job = read_job(root, mp, slot['slot'])
        if job['job_id'] != receipt['job_id'] or job['job_id'] in ids:
            raise ValueError('Duplicate or mismatched IBM job ID in S6.3 data.')
        ids.add(job['job_id'])
        grouped[slot['scenario']].append(job)
    return plan, grouped


def clean_for_plot(jobs: list[dict], scenario: str):
    audit(jobs, scenario, None)
    df, counts, aggregate = combine(jobs)
    paired = paired_depth_summary(df)
    return df, counts, aggregate, paired


def overview_plots(root: Path, aggregate: pd.DataFrame, job_table: pd.DataFrame,
                   output: Path, count_by_scenario: dict):
    out = output / '00_cross_scenario'
    out.mkdir(parents=True, exist_ok=True)
    main = aggregate[aggregate['arm']=='main'].copy()
    scenario_order = [s for s in SCENARIOS if s in set(main['scenario'])]
    x = np.arange(len(scenario_order),dtype=float)

    # Cross-scenario comparison: ideal versus measured p=1 and p=2.
    fig, ax = setup_fig('S6.3 overview 01 - Optimal portfolio probabilities', figsize=(11,6))
    width=.20
    for idx,depth in enumerate((1,2)):
        values=[100*float(main[(main.scenario==s)&(main.depth==depth)]['p_opt'].iloc[0]) for s in scenario_order]
        ideal=[100*float(main[(main.scenario==s)&(main.depth==depth)]['ideal_p_opt'].iloc[0]) for s in scenario_order]
        ax.bar(x+(idx-.5)*width, values,width,label=f'Hardware p={depth}')
        ax.scatter(x+(idx-.5)*width, ideal,marker='D',s=48,label=f'Ideal p={depth}')
    ax.set_xticks(x, [f'{s}\n{count_by_scenario[s]} jobs' for s in scenario_order]);ax.set_ylabel('Exact-optimum probability (%)')
    ax.set_title('QAOA ideal vs measured hardware success — by financial scenario')
    ax.grid(axis='y',alpha=.2);ax.legend(ncol=2)
    save_figure(fig,out,'01_optimal_probability_by_scenario')

    # Paired success-probability depth differences, one point per IBM job.
    fig,ax=setup_fig('S6.3 overview 02 - Depth reversal by job',figsize=(11,6))
    rng=np.random.default_rng(20261112)
    for i,s in enumerate(scenario_order):
        g=job_table[(job_table.scenario==s)&(job_table.arm=='main')]
        pivot=g.pivot(index='run',columns='depth',values='measured_probability_exact_optimum')
        if 1 in pivot and 2 in pivot:
            dif=(pivot[1]-pivot[2]).dropna().to_numpy(float)*100
            if len(dif):
                ax.scatter(i+rng.uniform(-.09,.09,size=len(dif)),dif,s=50,alpha=.7,label=f'{s}: {len(dif)} jobs')
                ax.plot([i-.18,i+.18],[np.mean(dif),np.mean(dif)],linewidth=3)
    ax.axhline(0,linestyle='--',color='black',alpha=.7)
    ax.set_xticks(range(len(scenario_order)),scenario_order)
    ax.set_ylabel('Hardware P(opt) p=1 − p=2 (percentage points)')
    ax.set_title('Each point is a paired IBM job; bar is mean across jobs')
    ax.grid(axis='y',alpha=.2)
    save_figure(fig,out,'02_paired_depth_difference_by_job')

    # Expected objective gap and mean cash by scenario/depth.
    for metric,title,ylab,filename,mult in [
        ('measured_expected_objective_gap','Expected optimization objective gap','Monthly objective units','03_objective_gap_by_scenario',1),
        ('measured_mean_cash_weight','Expected cash allocation','Cash allocation (%)','04_cash_by_scenario',100),
        ('total_variation_from_ideal','Total variation distance vs ideal','TVD','05_distribution_distance_by_scenario',1),
        ('native_two_qubit_gates','Hardware two-qubit gate count','Two-qubit gates','06_two_qubit_gates_by_scenario',1)]:
        source = main if metric != 'native_two_qubit_gates' else None
        if source is None:
            rows=[]
            for s in scenario_order:
                subset=job_table[(job_table.scenario==s)&(job_table.arm=='main')]
                if 'native_two_qubit_gates' in subset and subset['native_two_qubit_gates'].notna().any():
                    rows.extend([{'scenario':s,'depth':int(p),'native_two_qubit_gates':float(g['native_two_qubit_gates'].mean())}
                                for p,g in subset.groupby('depth')])
            if not rows: continue
            source=pd.DataFrame(rows)
        fig,ax=setup_fig('S6.3 overview '+filename,figsize=(10,5.5))
        for depth in (1,2):
            vals=[]
            for s in scenario_order:
                slice_=source[(source.scenario==s)&(source.depth==depth)]
                vals.append(float(slice_[metric].iloc[0])*mult if not slice_.empty else np.nan)
            ax.bar(x+(depth-1.5)*.28,vals,width=.28,label=f'p={depth}')
        ax.set_xticks(x,scenario_order);ax.set_ylabel(ylab);ax.set_title(title+' across portfolio scenarios')
        ax.grid(axis='y',alpha=.2);ax.legend()
        save_figure(fig,out,filename)


def render(root: Path, show: bool = False):
    plan, grouped = find_jobs(root)
    out = root/'results/S6_3/figures'
    analysis_dir=root/'results/S6_3/analysis'
    analysis_dir.mkdir(parents=True,exist_ok=True)
    aggregations=[]; job_metrics=[]; paired_rows=[]
    count_by={}
    for scenario in SCENARIOS:
        jobs=grouped[scenario]
        count_by[scenario]=len(jobs)
        if not jobs:
            print(f'{scenario}: no results yet; skipping figures.')
            continue
        df,counts,ag,paired=clean_for_plot(jobs, scenario)
        # Copy resource counts from underlying original run manifest.
        resources={}
        for j in jobs:
            m=j.get('manifest',{})
            for e in m.get('cases',[]):
                transp=e.get('transpilation',{})
                resources[(j['label'],e.get('scenario'),e.get('depth'),e.get('arm'))]=(
                    transp.get('native_two_qubit_gates',np.nan),transp.get('transpiled_depth',np.nan))
        df['native_two_qubit_gates']=[resources.get((r.run,r.scenario,r.depth,r.arm),(np.nan,np.nan))[0]
                                       for r in df.itertuples()]
        df['isa_depth']=[resources.get((r.run,r.scenario,r.depth,r.arm),(np.nan,np.nan))[1]
                         for r in df.itertuples()]
        agg_dir=out/scenario
        plot_all(root,jobs,df,counts,ag,scenario,agg_dir)
        write_analysis(jobs,df,ag,paired,agg_dir,scenario)
        ag['scenario']=scenario
        aggregations.append(ag)
        job_metrics.append(df)
        paired_rows.append({'scenario':scenario, 'jobs':paired.get('jobs',0),
                            'mean_p1_minus_p2':paired.get('mean_p1_minus_p2',np.nan),
                            'job_bootstrap_low':paired.get('exploratory_job_bootstrap95',[np.nan,np.nan])[0],
                            'job_bootstrap_high':paired.get('exploratory_job_bootstrap95',[np.nan,np.nan])[1],
                            'per_job_differences_json':json.dumps(paired.get('run_differences',{}))})
        print(f'{scenario:12} {len(jobs)} jobs | p1-p2={100*paired.get("mean_p1_minus_p2",np.nan):+.2f} pp')
        # Keep only compact cross-scenario windows visible. Detailed plots are saved to PNG.
        plt.close('all')
    if not aggregations:
        raise FileNotFoundError('No complete S6/S6.2/S6.3 CSV result files found.')
    a=pd.concat(aggregations,ignore_index=True)
    d=pd.concat(job_metrics,ignore_index=True)
    pa=pd.DataFrame(paired_rows)
    a.to_csv(analysis_dir/'s63_all_scenario_aggregate.csv',index=False,float_format='%.12g')
    d.to_csv(analysis_dir/'s63_all_job_metrics.csv',index=False,float_format='%.12g')
    pa.to_csv(analysis_dir/'s63_paired_depth_summary.csv',index=False,float_format='%.12g')
    overview_plots(root,a,d,out,count_by)
    summary_lines=['# S6.3 — Multi-scenario hardware analysis',
                   'This analysis uses all completed jobs; unfinished/uncertain jobs are excluded until reviewed.',
                   'Job-level bootstrap intervals are exploratory, and calibrations can remain correlated across consecutive jobs.',
                   'No quantum-advantage claim is supported by this eight-bit experiment.', '',
                   '## Main depth comparison',
                   pa.to_string(index=False),'',
                   '## Aggregate metrics',
                   a[['scenario','depth','arm','jobs','shots','p_opt','ideal_p_opt',
                      'measured_expected_objective_gap','measured_mean_cash_weight',
                      'measured_mean_traded_notional']].to_string(index=False),
                   '', 'All three financial scenarios share the same financial snapshot and S5 input provenance.',
                   'L3 jobs include the five existing S6/S6.2 experiments.',
                   'Controls use scrambled cost coefficients, not a uniform random null.',
                   'Circuits with different ISA depths/layouts must not be treated as otherwise equivalent.']
    (analysis_dir/'S6_3_analysis.md').write_text('\n'.join(summary_lines)+'\n',encoding='utf-8')
    print(f'\nSaved {len(aggregations)} scenario(s), {sum(count_by.values())} jobs to {out}')
    if show:
        plt.show()
    else:
        plt.close('all')
    return sum(count_by.values())


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--show',action='store_true',help='Open interactive cross-scenario charts; detailed plots are saved as PNG')
    p.add_argument('--no-show',action='store_true',help='Explicitly suppress windows (default)')
    p.add_argument('--watch',action='store_true',help='Update charts periodically as hardware jobs finish')
    p.add_argument('--refresh',type=int,default=30)
    args=p.parse_args(argv)
    if args.show and args.no_show:
        p.error('Choose --show or --no-show')
    if args.watch and args.show:
        p.error('--watch and --show are mutually exclusive: use separate command for interactive overview')
    if args.refresh < 5:
        p.error('--refresh must be >= 5 seconds')
    root=args.root.resolve()
    try:
        if args.watch:
            print('Watching S6.3 results; Ctrl+C to stop. Charts are saved to PNG, no IBM connection.')
            last=-1
            while True:
                n=render(root, show=False)
                if n!=last:
                    print(f'Complete IBM jobs visible: {n}')
                    last=n
                time.sleep(args.refresh)
        else:
            render(root, show=args.show)
    except KeyboardInterrupt:
        print('Stopped monitoring (no hardware job affected).')
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,RuntimeError,FileNotFoundError) as exc:
        print(f'[S6.3 PLOT ERROR] {exc}',file=sys.stderr)
        sys.exit(2)
