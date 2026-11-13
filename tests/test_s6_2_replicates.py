"""Offline S6.2 tests; never use credentials or hardware."""
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_s6_2 as s62
import plot_s6_results as plots


def create_fake_baseline(root:Path):
    out=root/'results'/'S6'
    out.mkdir(parents=True)
    cases=[]
    for p in (1,2):
        for arm in ('main','scrambled_cost_control'):
            cases.append({'scenario':'L3_T0.001','depth':p,'arm':arm,'angles':[.1,.2,.3,.4],
                          'transpilation':{'transpiled_depth':217*p,
                                           'native_two_qubit_gates':116 if p==1 else 250,
                                           'initial_layout':{'a':0},
                                           'isa_qasm_sha256':'testhash'}})
    names=['main','scrambled_cost_control']
    sm=[];raw=[]
    for p in (1,2):
        for arm in names:
            shots=64;hits=10 if arm=='main' else 2
            bits='00000101'
            counts={bits:hits,'00000000':shots-hits}
            row={'scenario':'L3_T0.001','depth':p,'arm':arm,'job_id':'fake_original_job',
                 'shots':shots,'optimal_hits':hits,'measured_probability_exact_optimum':hits/shots,
                 'ideal_probability_exact_optimum':.3 if p==1 else .4,
                 'measured_expected_objective_gap':.0002*p,
                 'measured_mean_cash_weight':.7,'measured_mean_traded_notional':.3,
                 'total_variation_from_ideal':.2,
                 'best_observed_gap_monthly':0,
                 'best_observed_ticker_bits':'10100000'}
            sm.append(row)
            for b,c in counts.items():
                raw.append({'scenario':'L3_T0.001','depth':p,'arm':arm,'job_id':'fake_original_job',
                            'qiskit_bitstring':b,'ticker_order_bits':b[::-1],'counts':c})
    pd.DataFrame(sm).to_csv(out/'baseline_measured_summary.csv',index=False)
    pd.DataFrame(raw).to_csv(out/'baseline_raw_counts.csv',index=False)
    manifest={'status':'complete','mode':'hardware','backend_kind':'IBM backend',
              'job_id':'fake_original_job','backend_name':'ibm_test_fake',
              'shots_per_circuit':64,'control':'scrambled','seed_transpiler':42,
              'optimization_level':1,
              'input_provenance':{'universe':'U8','decision_date':'2025-12-31',
                                  's5_angles_sha256':'fake'},
              'cases':cases,
              'outputs':{'measured_summary':'results/S6/baseline_measured_summary.csv',
                         'raw_counts':'results/S6/baseline_raw_counts.csv'}}
    m=out/'U8_2025-12-31_s6_hardware_initial.json'
    m.write_text(json.dumps(manifest))
    # The child process would reside here in a real repository.
    (root/'scripts').mkdir(exist_ok=True)
    (root/'scripts'/'run_s6.py').write_text('# dummy')
    return m


def test_init_plan_and_dry_run(tmp_path,capsys):
    create_fake_baseline(tmp_path)
    path=s62.init_plan(tmp_path,None,4)
    plan=s62.load_plan(tmp_path)
    assert path.exists() and plan['total_jobs_target']==5
    assert plan['shots_per_circuit']==64
    s62.repeat(tmp_path,plan,1,'Vitor-free-ibm',False,True)
    assert not s62.receipt_path(tmp_path,1).exists()
    output=capsys.readouterr().out
    assert '--backend ibm_test_fake' in output
    assert '--shots 64' in output
    assert '--confirm-hardware-run' not in output.split('DRY RUN')[1].split('\n')[1]
    with pytest.raises(FileExistsError):
        s62.init_plan(tmp_path,None,4)


def test_no_reuse_of_existing_replicate(tmp_path):
    create_fake_baseline(tmp_path)
    s62.init_plan(tmp_path,None,4)
    s62.receipt_path(tmp_path,1).write_text('{"status":"needs_reconciliation"}')
    with pytest.raises(FileExistsError):
        s62.repeat(tmp_path,s62.load_plan(tmp_path),1,None,True,False)


def test_plotting_reads_baseline_and_repeats(tmp_path):
    bp=create_fake_baseline(tmp_path)
    s62.init_plan(tmp_path,str(bp),4)
    jobs,plan=plots.discover(tmp_path)
    assert len(jobs)==1 and plan['baseline_job_id']=='fake_original_job'
    plots.audit(jobs,'L3_T0.001',plan)
    summary,raw,aggregate=plots.combine(jobs)
    assert len(aggregate)==4
    assert plots.paired_depth_summary(summary)['mean_p1_minus_p2']==0
    assert plots.wilson(187,1024)[0]>.15
    # Two independent new jobs using the exact same synthetic stats.
    for i in (1,2):
        original=json.loads(bp.read_text())
        original['job_id']=f'fake_rep_{i}'
        files=original['outputs']
        for typ in ('measured_summary','raw_counts'):
            old=tmp_path/files[typ]
            new=old.with_name(f'rep{i}_'+old.name)
            data=old.read_text().replace('fake_original_job',f'fake_rep_{i}')
            new.write_text(data)
            files[typ]=new.relative_to(tmp_path).as_posix()
        new_m=bp.with_name(f'U8_2025-12-31_s6_hardware_rep{i}.json')
        new_m.write_text(json.dumps(original))
        receipt={'status':'complete','manifest_path':new_m.relative_to(tmp_path).as_posix(),
                 'job_id':f'fake_rep_{i}'}
        s62.receipt_path(tmp_path,i).write_text(json.dumps(receipt))
    jobs,plan=plots.discover(tmp_path)
    assert len(jobs)==3
    plots.audit(jobs,'L3_T0.001',plan)
    summary,raw,aggregate=plots.combine(jobs)
    paired=plots.paired_depth_summary(summary)
    assert paired['jobs']==3
    assert 'exploratory_job_bootstrap95' in paired
    plots.plot_all(tmp_path,jobs,summary,raw,aggregate,'L3_T0.001',tmp_path/'png')
    assert len(list((tmp_path/'png').glob('*.png')))>=9
