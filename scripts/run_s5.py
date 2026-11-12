"""S5: noiseless statevector QAOA p=1/2 + classical COBYLA benchmark.

Requires S1, S3, and S4 *on the same decision date*:
    python scripts/run_s3.py --universe U8
    python scripts/run_s4.py --universe U8 --trials 40 --budget 96 --seed 20261111
    python scripts/run_s5.py --universe U8 --depths 1,2 --restarts 3 --budget 96 --shots 4096 --seed 20261111

Uses pre-validated S3 Hamiltonians and S4 ground truth. Does NOT run on IBM
hardware or simulate noise. Ideal finite-shot measurement samples are explicitly
separate from statevector probabilities and from COBYLA function evaluations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))
from qpo.portfolio_model import (  # noqa: E402
    enumerate_states,parse_holdings,portfolio_statistics,read_s1_snapshot,
)
from qpo.qubo_ising import qubo_to_ising,qubo_energies  # noqa: E402
from qpo.classical_optimizers import exact_enumeration,wilson_interval  # noqa: E402
from qpo.qaoa_simulation import (  # noqa: E402
    make_problem,ideal_probabilities,optimize_cobyla,sample_ideal_counts,
    ticker_bits_from_index,
)
from scripts.run_s4 import _load_validated_s3  # noqa: E402


def _sha256(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv_words(value:str)->tuple[str,...]:
    out=tuple(x.strip() for x in value.split(',') if x.strip())
    if not out:raise argparse.ArgumentTypeError('Expected comma-separated values')
    return out


def _depths(value:str)->tuple[int,...]:
    try: out=tuple(int(x) for x in _csv_words(value))
    except ValueError as exc:raise argparse.ArgumentTypeError('Depths must be integers') from exc
    if len(out)!=len(set(out)) or any(x<1 or x>5 for x in out):
        raise argparse.ArgumentTypeError('Unique depths required: 1..5')
    return out


def _read_s4(root:Path,stem:str,universe:str,date:str,s1sha:str,s3sha:str):
    directory=root/'results'/'S4'
    manifest_path=directory/f'{stem}_s4_manifest.json'
    exact_path=directory/f'{stem}_exact_optima.csv'
    summary_path=directory/f'{stem}_benchmark_summary.csv'
    for file in (manifest_path,exact_path,summary_path):
        if not file.is_file():
            raise FileNotFoundError(f'Missing S4 output: {file}. Run S4 first on the matching date.')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest.get('universe')!=universe or manifest.get('decision_date')!=date
        or manifest.get('source_s1_sha256')!=s1sha
        or manifest.get('source_s3_coefficients_sha256')!=s3sha):
        raise ValueError('S4 experiment is stale or from a different S1/S3 run; rerun S4')
    return (pd.read_csv(exact_path,dtype={"bitstring":str}),pd.read_csv(summary_path),manifest,
            {str(f.relative_to(root)):_sha256(f) for f in (manifest_path,exact_path,summary_path)})


def run_s5(*,root:Path=PROJECT,universe:str='U8',decision_date:str|None=None,
           previous_bits:str|None=None,depths:tuple[int,...]=(1,2),restarts:int=3,
           budget:int=96,shots:int=4096,seed:int=20261111,
           scenarios:tuple[str,...]|None=None,tie_tolerance:float=1e-12,
           run_tag:str|None=None)->dict:
    if any(int(v)!=v or v<1 for v in (restarts,budget,shots)) or budget<2:
        raise ValueError('restarts, budget>=2, shots must be positive integers')
    if not depths or any(int(p)!=p or p<1 or p>5 for p in depths) or len(set(depths))!=len(depths):
        raise ValueError('Provide unique QAOA depths in 1..5')
    if int(seed)!=seed or seed<0 or not np.isfinite(tie_tolerance) or tie_tolerance<0:
        raise ValueError('Invalid seed/tie_tolerance')
    if run_tag is not None and not re.fullmatch(r'[a-zA-Z0-9_-]{1,32}',run_tag):
        raise ValueError('run_tag must contain only letters, digits, underscore, hyphen')
    root=Path(root).resolve()
    source=root/'data'/'processed'/f'{universe}_rolling_inputs.npz'
    snapshot=read_s1_snapshot(source,decision_date=decision_date,expected_universe=universe)
    s1sha=_sha256(source)
    cases,stored_prev,s3manifest,s3sha=_load_validated_s3(
        root,universe,snapshot.decision_date,expected_sha256=s1sha,
        tickers=snapshot.tickers,previous_bits=previous_bits)
    stem=f'{universe}_{snapshot.decision_date}'
    s4exact,s4summary,s4manifest,s4sha=_read_s4(
        root,stem,universe,snapshot.decision_date,s1sha,s3sha)
    if s4manifest.get('previous_portfolio_bits')!=stored_prev:
        raise ValueError('S4 and S3 previous portfolio holdings do not match')
    original_scenario_index={sid:i for i,(sid,_,_,_) in enumerate(cases)}
    if scenarios is not None:
        requested=set(scenarios)
        available={c[0] for c in cases}
        if not requested<=available:
            raise ValueError(f'Unknown scenario(s): {sorted(requested-available)}. Available={sorted(available)}')
        cases=[c for c in cases if c[0] in requested]
    if not cases:
        raise ValueError('No scenarios selected')
    previous=parse_holdings(stored_prev,snapshot.n)
    # A fixed vector of all ETF choices, in Qiskit little-endian statevector order.
    allstates=enumerate_states(snapshot.n)
    metadata=portfolio_statistics(snapshot,allstates,previous,risk_aversion=0.,trading_cost_rate=0.)
    # metadata rows indexed by human ticker strings, not integer statevector indices.
    base=metadata.set_index('bitstring')
    state_bits=[ticker_bits_from_index(idx,snapshot.n) for idx in range(1<<snapshot.n)]
    cash=base.loc[state_bits,'cash_weight'].to_numpy(dtype=float)
    traded=base.loc[state_bits,'traded_notional'].to_numpy(dtype=float)
    etf_count=base.loc[state_bits,'etf_count'].to_numpy(dtype=float)
    ret=base.loc[state_bits,'expected_return_monthly'].to_numpy(dtype=float)
    var=base.loc[state_bits,'variance_monthly'].to_numpy(dtype=float)
    out=root/'results'/'S5';out.mkdir(parents=True,exist_ok=True)
    output_stem=stem if run_tag is None else f'{stem}_{run_tag}'
    summary_rows=[];restart_rows=[];convergence_rows=[];proba_rows=[];shot_rows=[];sensitivity_rows=[]
    angles_rows=[]
    for sid,lam,tau,qubo in cases:
        exact=exact_enumeration(qubo,tie_tolerance=tie_tolerance)
        subset=s4exact[s4exact['scenario']==sid]
        oracle_bits=set(exact.optimum_bitstrings)
        if set(subset['bitstring'].astype(str))!=oracle_bits:
            raise ValueError(f'S4 ground-state bitstrings disagree with S3 for {sid}')
        if not np.allclose(subset['objective'].to_numpy(dtype=float),exact.best_energy,atol=1e-11,rtol=0):
            raise ValueError(f'S4 exact values disagree with S3 for {sid}')
        ising=qubo_to_ising(qubo)
        problem=make_problem(ising)
        s3_energies=qubo_energies(qubo,problem.states_by_index)
        if not np.allclose(s3_energies,problem.energies,atol=1e-11,rtol=0):
            raise AssertionError('QAOA statevector indexing disagrees with S3 QUBO')
        optimal_indices=np.fromiter((i for i,bits in enumerate(state_bits) if bits in oracle_bits),dtype=int)
        span=max(0.,float(exact.span))
        optimum_cash=subset['cash_weight'].to_numpy(dtype=float)
        optimum_turnover=subset['traded_notional'].to_numpy(dtype=float)
        baseline=s4summary[(s4summary['scenario']==sid)&(s4summary['method']=='simulated_annealing')]
        sa_hit=float(baseline.iloc[0]['hit_rate']) if len(baseline)==1 else np.nan
        for depth in depths:
            # Use disjoint, reproducible seeds for each scenario/depth/restart.
            # SeedSequence key derives from stable scenario index + depth, not Python hash.
            sequence=np.random.SeedSequence([int(seed),original_scenario_index[sid],depth])
            local_seeds=[int(s.generate_state(1,dtype=np.uint32)[0]) for s in sequence.spawn(restarts+1)]
            runs=[]
            for rep in range(int(restarts)):
                run=optimize_cobyla(problem,depth=depth,budget=budget,seed=local_seeds[rep],restart=rep)
                runs.append(run)
                restart_rows.append({
                    'scenario':sid,'lambda':lam,'tau':tau,'depth':depth,'restart':rep,
                    'seed':run.seed,'max_evaluations':budget,'function_evaluations':run.function_evaluations,
                    'success_flag':int(run.success),'optimizer_message':run.message,
                    'initial_angles':json.dumps(run.initial_angles.tolist()),
                    'best_angles':json.dumps(run.angles.tolist()),
                    'best_expected_objective':run.expected_objective,
                    'best_expected_objective_gap':max(0.,run.expected_objective-exact.best_energy),
                })
                for eval_id,obj,best_so_far in zip(run.trace_evaluation,run.trace_expected_cost,run.trace_best_so_far):
                    convergence_rows.append({'scenario':sid,'depth':depth,'restart':rep,
                                             'evaluation':int(eval_id),'expected_objective':float(obj),
                                             'best_expected_objective_so_far':float(best_so_far)})
            champion=min(runs,key=lambda r:r.expected_objective)
            champion_id=int(np.argmin([r.expected_objective for r in runs]))
            probabilities=ideal_probabilities(problem,champion.angles,depth=depth)
            counts=sample_ideal_counts(problem,champion.angles,depth=depth,
                                       shots=shots,seed=local_seeds[-1])
            pmass=float(probabilities[optimal_indices].sum())
            hits=int(counts[optimal_indices].sum()); ci=wilson_interval(hits,int(shots))
            observed=np.flatnonzero(counts)
            best_idx=int(observed[np.argmin(problem.energies[observed])])
            mode_idx=int(np.argmax(counts))
            expected_obj=float(probabilities@problem.energies)
            sampled_obj=float(counts@problem.energies/shots)
            mean_cash=float(probabilities@cash)
            mean_turnover=float(probabilities@traded)
            summary_rows.append({
                'scenario':sid,'lambda':lam,'tau':tau,'universe':universe,
                'decision_date':snapshot.decision_date,'depth':depth,
                'starts':int(restarts),'total_cobyla_function_evaluations':sum(r.function_evaluations for r in runs),
                'cobyla_budget_per_restart':int(budget),'champion_restart':champion_id,
                'ideal_expected_objective':expected_obj,'exact_optimum':exact.best_energy,
                'expected_objective_gap':max(0.,expected_obj-exact.best_energy),
                'normalized_expected_gap':(max(0.,expected_obj-exact.best_energy)/span) if span>tie_tolerance else 0.,
                'ideal_probability_exact_optimum':pmass,'num_optima':len(oracle_bits),
                'ideal_mean_cash_weight':mean_cash,'cash_error_to_nearest_exact_optimum':float(np.min(np.abs(optimum_cash-mean_cash))),
                'ideal_mean_turnover':mean_turnover,'turnover_error_to_nearest_exact_optimum':float(np.min(np.abs(optimum_turnover-mean_turnover))),
                'ideal_mean_etf_count':float(probabilities@etf_count),
                'ideal_mean_portfolio_expected_return_monthly':float(probabilities@ret),
                'ideal_mean_portfolio_variance_monthly':float(probabilities@var),
                'ideal_shots':int(shots),'ideal_shot_seed':local_seeds[-1],
                'sampled_exact_hit_count':hits,'sampled_exact_hit_rate':hits/shots,
                'sampled_exact_hit_wilson95_low':ci[0],'sampled_exact_hit_wilson95_high':ci[1],
                'sampled_mean_objective':sampled_obj,
                'best_sampled_bitstring':state_bits[best_idx],
                'best_sampled_gap':max(0.,float(problem.energies[best_idx]-exact.best_energy)),
                'most_frequent_sampled_bitstring':state_bits[mode_idx],
                'most_frequent_sampled_cash_weight':float(cash[mode_idx]),
                's4_annealing_trial_hit_rate':sa_hit,
                'hamiltonian_energy_scale':problem.scale,
                'logical_zz_couplings':ising.count_zz_pairs(),
            })
            # Pre-specified local angle perturbation ablation (no optimizer refit).
            # This tests how quickly success probability and energy degrade
            # around the frozen simulation-trained champion parameter vector.
            for dimension,base_angle in enumerate(champion.angles):
                low,high=((-2*np.pi,2*np.pi) if dimension<depth else (0.,np.pi))
                for delta in (-.3,-.1,.1,.3):
                    perturbed=champion.angles.copy()
                    perturbed[dimension]=np.clip(base_angle+delta,low,high)
                    actual_delta=float(perturbed[dimension]-base_angle)
                    if abs(actual_delta)<1e-12: continue
                    other=ideal_probabilities(problem,perturbed,depth=depth)
                    sensitivity_rows.append({
                        'scenario':sid,'depth':depth,
                        'angle_name':('gamma' if dimension<depth else 'beta'),
                        'layer':dimension+1 if dimension<depth else dimension-depth+1,
                        'base_value':float(base_angle),
                        'requested_perturbation_radians':delta,
                        'actual_perturbation_radians':actual_delta,
                        'perturbed_expected_objective':float(other@problem.energies),
                        'perturbed_probability_exact_optimum':float(other[optimal_indices].sum()),
                        'champion_expected_objective':expected_obj,
                        'champion_probability_exact_optimum':pmass,
                    })
            angles_rows.append({'scenario':sid,'depth':depth,'restart':champion_id,
                                'gamma':champion.angles[:depth].copy(),
                                'beta':champion.angles[depth:].copy(),
                                'scale':problem.scale})
            for idx in range(1<<snapshot.n):
                proba_rows.append({'scenario':sid,'depth':depth,'basis_index':idx,
                                   'ticker_order_bitstring':state_bits[idx],
                                   'qiskit_count_key':state_bits[idx][::-1],
                                   'probability_ideal':float(probabilities[idx]),
                                   'financial_objective_monthly':float(problem.energies[idx]),
                                   'is_exact_optimum':int(idx in optimal_indices),
                                   'cash_weight':float(cash[idx]),
                                   'traded_notional':float(traded[idx])})
                if counts[idx]:
                    shot_rows.append({'scenario':sid,'depth':depth,'basis_index':idx,
                                      'ticker_order_bitstring':state_bits[idx],
                                      'qiskit_count_key':state_bits[idx][::-1],
                                      'counts_ideal_shots':int(counts[idx])})
            print(f'{sid:12} | p={depth} | ideal P(opt) {pmass:.2%} | '
                  f'expected gap {max(0.,expected_obj-exact.best_energy):.3e} | '
                  f'shots {hits}/{shots} | COBYLA eval {sum(r.function_evaluations for r in runs)}')

    files={
        'summary':out/f'{output_stem}_s5_summary.csv',
        'restarts':out/f'{output_stem}_s5_restarts.csv',
        'convergence':out/f'{output_stem}_s5_convergence.csv',
        'probabilities':out/f'{output_stem}_s5_probabilities.csv',
        'ideal_shots':out/f'{output_stem}_s5_ideal_shots.csv',
        'angle_sensitivity':out/f'{output_stem}_s5_angle_sensitivity.csv',
        'angles':out/f'{output_stem}_s5_best_angles.npz',
        'manifest':out/f'{output_stem}_s5_manifest.json',
    }
    tables={'summary':pd.DataFrame(summary_rows),'restarts':pd.DataFrame(restart_rows),
            'convergence':pd.DataFrame(convergence_rows),'probabilities':pd.DataFrame(proba_rows),
            'ideal_shots':pd.DataFrame(shot_rows),
            'angle_sensitivity':pd.DataFrame(sensitivity_rows)}
    for kind,table in tables.items():
        table.to_csv(files[kind],index=False,float_format='%.17g')
    # Variable-depth angle arrays cannot be rectangular; encode as 2-d rows of
    # NaN-padded gamma/beta in plain numeric arrays, never pickle/object dtype.
    maxdepth=max(depths)
    gammas=np.full((len(angles_rows),maxdepth),np.nan,dtype=float)
    betas=np.full_like(gammas,np.nan)
    for row,a in enumerate(angles_rows):
        gammas[row,:a['depth']]=a['gamma'];betas[row,:a['depth']]=a['beta']
    np.savez_compressed(files['angles'],
                        scenario_ids=np.array([a['scenario'] for a in angles_rows],dtype='U64'),
                        depths=np.array([a['depth'] for a in angles_rows],dtype=int),
                        gamma=gammas,beta=betas,
                        hamiltonian_energy_scale=np.array([a['scale'] for a in angles_rows]),
                        tickers=np.array(snapshot.tickers,dtype='U32'),
                        previous_bits=np.array(stored_prev,dtype=f'U{snapshot.n}'))
    versions={}
    for pkg in ('numpy','pandas','scipy','qiskit'):
        try:versions[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:versions[pkg]='not installed'
    manifest={
        'stage':'S5','generated_utc':datetime.now(timezone.utc).isoformat(),
        'universe':universe,'decision_date':snapshot.decision_date,
        'run_tag':run_tag,
        'ticker_order':list(snapshot.tickers),
        'previous_bits':stored_prev,'source_s1_sha256':s1sha,
        'source_s3_coefficients_sha256':s3sha,
        'source_s4_file_sha256':s4sha,
        'scenarios':[{'id':sid,'lambda':lam,'tau':tau} for sid,lam,tau,_ in cases],
        'parameters':{
            'depths':list(depths),'restarts_per_scenario_depth':int(restarts),
            'cobyla_max_evaluations_per_restart':int(budget),'ideal_measurement_shots':int(shots),
            'seed':int(seed),'exact_tie_tolerance_monthly':float(tie_tolerance),
            'initial_restart_0':'fixed linear-ramp initialization; other restarts random',
            'optimizer':'COBYLA (SciPy), bounded angles, noiseless normalized expectation',
            'angle_convention':'gamma[0:p], beta[0:p]',
            'gamma_range':'[-2*pi, 2*pi] (explicit search interval; not claimed as a physical period)',
            'beta_range':'[0, pi]',
            'hamiltonian_scale':'sum absolute Ising h_i + sum absolute upper-triangle J_ij, else 1',
            'cost_unit':'monthly S2 financial objective, including turnover constant, excluding common -rf',
            'statevector_index':'integer index=sum(2**i*x_i); ticker[i] -> Qiskit qubit[i]',
            'circuit_unitary':'cost phase then Rx mixer, p layers; global offset excluded from circuit',
            'convergence_objective':'exact statevector expectation, NO hardware shots',
            'shot_sampling':'post-optimization multinomial from ideal probabilities; NO simulated noise',
            'angle_sensitivity':'single-angle offsets -0.3,-0.1,+0.1,+0.3 radians, clipped to explicit bounds; no retraining',
        },
        'versions':versions,
        'cautions':[
            'S5 ideal statevector and its finite-shot sampling are NOT real hardware measurements and include no device noise.',
            'COBYLA function evaluations do not equal QPU jobs or physical shots. S4 evaluations do not have identical computational cost.',
            'QAOA expectation minimization is not equivalent to maximizing probability of the exact optimum.',
            'This small instance does not demonstrate a quantum advantage; exact enumeration and simulated annealing are very effective.',
            'Financial means are distribution expectations over discrete portfolios, not realized backtest outcomes.',
            'Frozen noiseless angles should be assessed separately on noisy QPU in S6.',
        ],
        'exports':{key:str(path.relative_to(root)) for key,path in files.items() if key!='manifest'},
    }
    files['manifest'].write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('\nS5 output files:')
    for key,path in files.items():print(f'  {key}: {path}')
    return {'files':files,'manifest':manifest,**tables}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=PROJECT)
    ap.add_argument('--universe',choices=('U8','U10','U12'),default='U8')
    ap.add_argument('--date',help='Decision date; default latest from S1')
    ap.add_argument('--previous',help='Existing holdings, ticker-order bits; must match S3/S4')
    ap.add_argument('--depths',type=_depths,default=(1,2),help='QAOA depths, e.g. 1,2')
    ap.add_argument('--restarts',type=int,default=3)
    ap.add_argument('--budget',type=int,default=96,help='COBYLA function evaluations per restart')
    ap.add_argument('--shots',type=int,default=4096,help='Ideal measurement draws after training')
    ap.add_argument('--seed',type=int,default=20261111)
    ap.add_argument('--scenarios',type=_csv_words,help='Subset, e.g. L3_T0.001,L10_T0.005')
    ap.add_argument('--tie-tolerance',type=float,default=1e-12)
    ap.add_argument('--tag',help='Optional output filename suffix; prevents overwriting other S5 runs')
    args=ap.parse_args()
    run_s5(root=args.root,universe=args.universe,decision_date=args.date,
           previous_bits=args.previous,depths=args.depths,restarts=args.restarts,
           budget=args.budget,shots=args.shots,seed=args.seed,
           scenarios=args.scenarios,tie_tolerance=args.tie_tolerance,run_tag=args.tag)

if __name__=='__main__':main()
