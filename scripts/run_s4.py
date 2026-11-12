"""QPO S4: exact portfolio oracle vs simulated annealing vs random search.

Run S3 first with the same U8 decision date and parameter grid. From the repo:
    python scripts/run_s3.py --universe U8
    python scripts/run_s4.py --universe U8
    python scripts/run_s4.py --universe U8 --trials 40 --budget 96 --seed 20261111

Optional U10/U12 (classical only; separate S3 files needed):
    python scripts/run_s3.py --universe U10
    python scripts/run_s4.py --universe U10

S4 deliberately consumes S3's validated QUBO coefficient archive and verifies
its financial-data SHA256, scenario settings, and S2 objective consistency.
Never reads S1 evaluation-only forward returns or downloads financial data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from qpo.portfolio_model import (  # noqa: E402
    enumerate_states, parse_holdings, portfolio_statistics, read_s1_snapshot,
)
from qpo.qubo_ising import QUBOModel, qubo_energies  # noqa: E402
from qpo.classical_optimizers import (  # noqa: E402
    exact_enumeration, random_search, simulated_annealing, wilson_interval,
)


def _load_validated_s3(root: Path, universe: str, date: str, *,
                       expected_sha256: str, tickers: tuple[str,...],
                       previous_bits: str | None) -> tuple[list[tuple[str,float,float,QUBOModel]],str,dict,str]:
    stem = f'{universe}_{date}'
    path = root / 'results' / 'S3' / f'{stem}_hamiltonians.npz'
    manifest_path = root / 'results' / 'S3' / f'{stem}_s3_manifest.json'
    if not path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f'S3 coefficients/manifest missing for {stem}. '
                                'First run: python scripts/run_s3.py --universe '
                                f'{universe}' + (f' --date {date}' if date else ''))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('source_s1_sha256') != expected_sha256:
        raise ValueError('S1 input changed since S3; rerun S3 first to avoid stale coefficient data')
    if manifest.get('universe') != universe or manifest.get('decision_date') != date:
        raise ValueError('S3 manifest universe/date mismatch')
    with np.load(path, allow_pickle=False) as pack:
        ids = [str(x) for x in pack['scenario_ids']]
        s3tickers = tuple(str(x) for x in pack['tickers'])
        saved_prev = str(pack['previous_bits'].item())
        if previous_bits is not None and previous_bits != saved_prev:
            raise ValueError(f'S3 previous holdings={saved_prev}, requested {previous_bits}. '
                             'Rerun S3 with --previous for matching S4 experiment.')
        if s3tickers != tickers or str(pack['decision_date'].item()) != date:
            raise ValueError('S3 ticker order or decision date differs from the S1 data')
        matrices = np.asarray(pack['qubo_matrices'], dtype=float)
        constants = np.asarray(pack['qubo_constants'], dtype=float)
    rows = manifest.get('scenario_results', [])
    manifest_ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)) or ids != manifest_ids or matrices.shape != (len(ids),len(tickers),len(tickers)) or constants.shape != (len(ids),):
        raise ValueError('S3 scenario IDs or coefficient dimensions mismatch')
    scenarios=[]
    for i,(sid,row) in enumerate(zip(ids,rows)):
        if row['num_states_checked'] != 2**len(tickers) or row['max_abs_s2_ising']>1e-11:
            raise ValueError(f'S3 validation not certified for scenario {sid}')
        model = QUBOModel(matrices[i],float(constants[i]),tickers)
        scenarios.append((sid,float(row['lambda']),float(row['tau']),model))
    return scenarios,saved_prev,manifest,hashlib.sha256(path.read_bytes()).hexdigest()


def _minimum_decision_error(observed: float, allowed: np.ndarray) -> float:
    return float(np.min(np.abs(observed-allowed)))


def run_s4(*, root: Path = PROJECT, universe: str='U8', decision_date: str | None=None,
           previous_bits: str | None=None, trials: int=40, budget: int=96,
           seed: int=20261111, tie_tolerance: float=1e-12,
           start_temperature_ratio: float=0.5,
           end_temperature_ratio: float=0.001) -> dict:
    if int(trials) != trials or trials < 1 or int(budget) != budget or budget < 1:
        raise ValueError('trials and budget must be positive integers')
    if int(seed) != seed or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    root = Path(root).resolve()
    source = root / 'data' / 'processed' / f'{universe}_rolling_inputs.npz'
    snapshot = read_s1_snapshot(source, decision_date=decision_date, expected_universe=universe)
    file_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    scenarios, s3previous, s3manifest, s3sha = _load_validated_s3(
        root,universe,snapshot.decision_date,expected_sha256=file_sha,
        tickers=snapshot.tickers,previous_bits=previous_bits)
    previous = parse_holdings(s3previous,snapshot.n)
    portfolio_states = enumerate_states(snapshot.n)
    labels = [''.join(map(str,x)) for x in portfolio_states]
    output = root / 'results' / 'S4'
    output.mkdir(parents=True,exist_ok=True)
    stem = f'{universe}_{snapshot.decision_date}'

    # Spawn disjoint random streams, one for each scenario/method/trial.
    streams = iter(np.random.SeedSequence(int(seed)).spawn(len(scenarios)*2*int(trials)))
    summary_rows, exact_rows, trial_rows, curve_rows = [],[],[],[]
    for scenario_id, lam,tau,model in scenarios:
        exact = exact_enumeration(model, tie_tolerance=tie_tolerance)
        stats = portfolio_statistics(snapshot,portfolio_states,previous,
                                     risk_aversion=lam,trading_cost_rate=tau)
        full_energies = qubo_energies(model,portfolio_states)
        difference = float(np.max(np.abs(stats['objective'].to_numpy()-full_energies)))
        if difference>1e-11:
            raise AssertionError(f'S4/S2 costs disagree for {scenario_id}: {difference}')
        optmask = np.abs(full_energies-exact.best_energy) <= tie_tolerance
        if int(optmask.sum()) != exact.n_optima:
            raise AssertionError('Exact tie-count mismatch')
        exact_financial = stats.loc[optmask]
        optimal_bits = set(exact.optimum_bitstrings)
        for _, r in exact_financial.iterrows():
            exact_rows.append({
                'scenario':scenario_id,'lambda':lam,'tau':tau,
                'bitstring':r['bitstring'],'objective':r['objective'],
                'cash_weight':r['cash_weight'],'etf_count':int(r['etf_count']),
                'expected_return_monthly':r['expected_return_monthly'],
                'volatility_monthly':r['volatility_monthly'],
                'traded_notional':r['traded_notional'],
                'trading_cost_monthly':r['trading_cost_monthly'],
            })
        # Run stochastic methods under identical *candidate* budgets per trial.
        for method, optimizer in [('simulated_annealing', simulated_annealing),
                                  ('random_search', random_search)]:
            successes = 0
            best_traces=[]
            normalized_traces=[]
            run_times=[]
            gaps=[]
            near_successes=0
            for rep in range(int(trials)):
                local_seed = int(next(streams).generate_state(1,dtype=np.uint32)[0])
                opts = {'evaluations':int(budget),'seed':local_seed}
                if method=='simulated_annealing':
                    opts.update(start_temperature_ratio=start_temperature_ratio,
                                end_temperature_ratio=end_temperature_ratio)
                run = optimizer(model,**opts)
                chosen = stats.loc[stats['bitstring']==run.best_bits].iloc[0]
                gap = max(0.0,float(chosen['objective'])-exact.best_energy)
                normalized_gap = gap / exact.span if exact.span>tie_tolerance else 0.0
                near_optimal = normalized_gap <= 0.01 if exact.span>tie_tolerance else gap <= tie_tolerance
                hit = run.best_bits in optimal_bits
                successes += int(hit)
                near_successes += int(near_optimal)
                gaps.append(gap)
                run_times.append(run.elapsed_seconds)
                trace = np.maximum(0.,run.best_energy_trace-exact.best_energy)
                best_traces.append(trace)
                normalized_traces.append(trace / exact.span if exact.span>tie_tolerance else np.zeros_like(trace))
                trial_rows.append({
                    'scenario':scenario_id,'lambda':lam,'tau':tau,'method':method,
                    'trial':rep,'seed':local_seed,'candidate_budget':int(budget),
                    'best_bitstring':run.best_bits,'best_objective':float(chosen['objective']),
                    'exact_optimum':exact.best_energy,'objective_gap':gap,
                    'normalized_gap':normalized_gap,'optimal_hit':int(hit),
                    'within_1pct_objective_span':int(near_optimal),
                    'cash_weight':float(chosen['cash_weight']),
                    'cash_error_to_nearest_exact_optimum':_minimum_decision_error(
                        float(chosen['cash_weight']),exact_financial['cash_weight'].to_numpy()),
                    'traded_notional':float(chosen['traded_notional']),
                    'turnover_error_to_nearest_exact_optimum':_minimum_decision_error(
                        float(chosen['traded_notional']),exact_financial['traded_notional'].to_numpy()),
                    'expected_return_monthly':float(chosen['expected_return_monthly']),
                    'volatility_monthly':float(chosen['volatility_monthly']),
                    'accepted_moves':run.accepted_moves,'elapsed_seconds':run.elapsed_seconds,
                })
            lo,hi = wilson_interval(successes,int(trials))
            span = exact.span
            summary_rows.append({
                'scenario':scenario_id,'lambda':lam,'tau':tau,'method':method,
                'universe':universe,'decision_date':snapshot.decision_date,
                'num_states':exact.number_states,'num_exact_optima':exact.n_optima,
                'exact_optimum':exact.best_energy,'worst_objective':exact.worst_energy,
                'objective_span':span,'exact_enumeration_seconds':exact.elapsed_seconds,
                'trials':int(trials),'candidate_budget_per_trial':int(budget),
                'exact_hits':successes,'hit_rate':successes/trials,
                'hit_rate_wilson95_low':lo,'hit_rate_wilson95_high':hi,
                'near_optimal_rate_1pct_span':near_successes/trials,
                'mean_best_objective_gap':float(np.mean(gaps)),
                'median_best_objective_gap':float(np.median(gaps)),
                'mean_normalized_gap':float(np.mean(gaps)/span) if span>tie_tolerance else 0.0,
                'mean_trial_seconds':float(np.mean(run_times)),
                'uniform_random_one_draw_hit_probability':exact.n_optima/exact.number_states,
                'uniform_random_analytic_hit_probability_after_budget':
                    1-(1-exact.n_optima/exact.number_states)**budget,
            })
            trace_arr = np.asarray(best_traces)
            norm_arr = np.asarray(normalized_traces)
            hit_trace = np.asarray(trace_arr<=tie_tolerance,dtype=float)
            for step in range(int(budget)):
                curve_rows.append({
                    'scenario':scenario_id,'lambda':lam,'tau':tau,'method':method,
                    'evaluations':step+1,
                    'mean_best_gap':float(np.mean(trace_arr[:,step])),
                    'median_best_gap':float(np.median(trace_arr[:,step])),
                    'mean_normalized_best_gap':float(np.mean(norm_arr[:,step])),
                    'fraction_reaching_exact_optimum':float(np.mean(hit_trace[:,step])),
                })
            print(f'{scenario_id:12} | {method:19} | exact {exact.best_energy:+.7f}'
                  f' | hit {successes:2}/{trials} ({successes/trials:.1%})'
                  f' | mean gap {np.mean(gaps):.3e}')

    files = {
        'exact_optima':output/f'{stem}_exact_optima.csv',
        'summary':output/f'{stem}_benchmark_summary.csv',
        'trials':output/f'{stem}_benchmark_trials.csv',
        'convergence':output/f'{stem}_convergence.csv',
        'manifest':output/f'{stem}_s4_manifest.json',
    }
    pd.DataFrame(exact_rows).to_csv(files['exact_optima'],index=False,float_format='%.17g')
    pd.DataFrame(summary_rows).to_csv(files['summary'],index=False,float_format='%.17g')
    pd.DataFrame(trial_rows).to_csv(files['trials'],index=False,float_format='%.17g')
    pd.DataFrame(curve_rows).to_csv(files['convergence'],index=False,float_format='%.17g')
    manifest={
        'stage':'S4','created_utc':datetime.now(timezone.utc).isoformat(),
        'universe':universe,'decision_date':snapshot.decision_date,
        'tickers_in_ticker_order':list(snapshot.tickers),
        'previous_portfolio_bits':s3previous,
        'previous_holdings_are_illustrative':s3manifest.get('previous_holdings_are_illustrative',True),
        'source_s1_path':str(source.relative_to(root)),
        'source_s1_sha256':file_sha,
        'source_s3_coefficients_sha256':s3sha,
        'source_s3_validation_manifest':f'results/S3/{stem}_s3_manifest.json',
        'algorithm_parameters':{
            'annealing':'Metropolis single-bit flips; best encountered state; log-geometric schedule',
            'start_temperature_ratio':start_temperature_ratio,
            'end_temperature_ratio':end_temperature_ratio,
            'temperature_scale':'max_i(|Q_ii| + 2 sum_{j!=i}|Q_ij|), computed without oracle',
            'random_search':'uniform random bitstrings with replacement',
            'trials_per_method':int(trials),'candidate_evaluations_per_trial':int(budget),
            'seed':int(seed),'tie_absolute_tolerance_monthly':tie_tolerance,
            'success_definition':'best-encountered bitstring in exact-optimal set',
            'near_success_definition':'normalized objective gap <= 1% full objective range',
            'uncertainty':'Wilson binomial 95% CI over independent random-seed trials',
        },
        'scenarios':[{'id':sid,'lambda':lam,'tau':tau} for sid,lam,tau,_ in scenarios],
        'cautions':[
            'Small U8 search space (256 states) is intentionally easy for exact CPU enumeration; no quantum advantage claimed.',
            'Matched candidate counts do not imply equal floating-point work or CPU time; simulated annealing uses fast delta energies.',
            'S4 means/intervals measure optimizer random seeds on one financial snapshot, not market or hardware uncertainty.',
            'S4 uses only S1 decision-time estimates and validated S3 coefficients, never forward realized returns.',
            'Different assets N imply different 1/N allocation granularity, so U8/U10/U12 are not like-for-like scaling benchmarks.',
            'No forecast/economic out-of-sample result should be inferred from in-sample objective minimization.',
        ],
        'output_files':{key:str(path.relative_to(root)) for key,path in files.items() if key!='manifest'},
    }
    files['manifest'].write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('\nS4 files:')
    for key,path in files.items():print(f'  {key}: {path}')
    return {'files':files,'manifest':manifest,
            'summary':pd.DataFrame(summary_rows),
            'exact':pd.DataFrame(exact_rows),
            'trials':pd.DataFrame(trial_rows),
            'convergence':pd.DataFrame(curve_rows)}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=PROJECT)
    parser.add_argument('--universe',choices=('U8','U10','U12'),default='U8')
    parser.add_argument('--date',help='S1 decision date YYYY-MM-DD; default latest')
    parser.add_argument('--previous',help='Must match S3 previous holdings; default read from its manifest')
    parser.add_argument('--trials',type=int,default=40,help='Independent randomized trials per method and scenario')
    parser.add_argument('--budget',type=int,default=96,help='Objective candidate budget per trial (including initial state)')
    parser.add_argument('--seed',type=int,default=20261111)
    parser.add_argument('--tie-tolerance',type=float,default=1e-12)
    parser.add_argument('--start-temp-ratio',type=float,default=0.5)
    parser.add_argument('--end-temp-ratio',type=float,default=0.001)
    args=parser.parse_args()
    run_s4(root=args.root,universe=args.universe,decision_date=args.date,
           previous_bits=args.previous,trials=args.trials,budget=args.budget,seed=args.seed,
           tie_tolerance=args.tie_tolerance,
           start_temperature_ratio=args.start_temp_ratio,
           end_temperature_ratio=args.end_temp_ratio)


if __name__=='__main__':
    main()
