"""Offline regression checks. NEVER contacts IBM; uses generated mock manifests + real-schema CSVs."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_s6_3 as s63

FIXTURE = Path(__file__).resolve().parent / 'fixtures'


def make_fixture(root: Path):
    (root/'scripts').mkdir(parents=True)
    (root/'scripts/__init__.py').write_text('',encoding='utf-8')
    for file in ('run_s6_3.py','plot_s6_3_results.py'):
        shutil.copy2(Path(s63.__file__).parent/file,root/'scripts'/file)
    shutil.copy2(FIXTURE/'plot_s6_results.py',root/'scripts/plot_s6_results.py')
    (root/'scripts/run_s6.py').write_text('raise SystemExit("SIMULATION ONLY: do not submit")\n', encoding='utf-8')
    prov={'universe':'U8','decision_date':'2025-12-31','tickers':['SPY','IWM','VEA','VWO','IEF','LQD','TIP','VNQ'],
          'previous_bits':'10101010','s1_sha256':'fixture_s1','s3_coefficients_sha256':'fixture_s3',
          's4_file_sha256':{},'s5_manifest_sha256':'fixture_s5_m','s5_angles_sha256':'fixture_s5_a',
          's5_tag':None}
    s6 = root/'results/S6';s6.mkdir(parents=True)
    s62 = root/'results/S6_2';s62.mkdir(parents=True)
    orig_summary=pd.read_csv(FIXTURE/'original_summary.csv',dtype={'best_observed_ticker_bits':str})
    orig_counts=pd.read_csv(FIXTURE/'original_counts.csv',dtype={'qiskit_bitstring':str,'ticker_order_bits':str})

    def new_job(job_id: str, scenario: str, tag: str):
        mpath=s6/f'U8_2025-12-31_s6_hardware_{tag}.json'
        sm=orig_summary.copy();sm['job_id']=job_id;sm['scenario']=scenario
        rc=orig_counts.copy();rc['job_id']=job_id;rc['scenario']=scenario
        sf=s6/f'{mpath.stem}_measured_summary.csv'
        rf=s6/f'{mpath.stem}_raw_counts.csv'
        sm.to_csv(sf,index=False);rc.to_csv(rf,index=False)
        cases=[]
        for depth in (1,2):
            for arm in ('main','scrambled_cost_control'):
                c={'scenario':scenario,'depth':depth,'arm':arm,
                   'angles':[0.5]*depth*2,
                   'transpilation':{'native_two_qubit_gates':depth*100,'transpiled_depth':depth*200}}
                if arm=='scrambled_cost_control':c['control_seed']=20261111
                cases.append(c)
        m={'stage':'S6','status':'complete','mode':'hardware','job_id':job_id,
           'backend_name':'ibm_marrakesh','backend_kind':'IBM backend','shots_per_circuit':1024,
           'seed_transpiler':42,'optimization_level':1,'control':'scrambled',
           'input_provenance':prov,'cases':cases,
           'outputs':{'measured_summary':sf.relative_to(root).as_posix(),
                      'raw_counts':rf.relative_to(root).as_posix()}}
        s63.save_json(mpath,m)
        return mpath,m

    baseline,bm=new_job('mock-baseline','L3_T0.001','test_baseline')
    old={'stage':'S6.2','status':'locked','total_jobs_target':5,'repetitions_after_baseline':4,
         'baseline_manifest':baseline.relative_to(root).as_posix(),
         'baseline_manifest_sha256':s63.digest(baseline), 'baseline_job_id':bm['job_id'],
         'backend_name':'ibm_marrakesh','scenarios':['L3_T0.001'],'depths':[1,2],
         'universe':'U8','decision_date':'2025-12-31','input_provenance':prov,
         'shots_per_circuit':1024,'control':'scrambled','control_seed':20261111,
         'seed_transpiler':42,'optimization_level':1}
    s63.save_json(s62/'U8_L3_T0.001_s62_plan.json',old)
    for n in range(1,5):
        mp,m=new_job(f'mock-old-{n}','L3_T0.001',f'test_rep{n}')
        r={'stage':'S6.2','status':'complete','provider_status':'complete','replicate':n,
           'manifest_path':mp.relative_to(root).as_posix(),
           'manifest_sha256':s63.digest(mp),'job_id':m['job_id']}
        s63.save_json(s62/f's62_replicate_{n:02d}.json',r)
    return new_job


class S63OfflineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.make_job=make_fixture(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_plan_is_23_jobs_and_interleaved(self):
        plan=s63.load_or_init_plan(self.root)
        self.assertEqual(len(plan['schedule']),23)
        self.assertEqual(plan['schedule'][0]['slot'],'L3_T0.001:01')
        self.assertEqual(plan['schedule'][1]['slot'],'L10_T0.005:01')
        self.assertEqual(plan['schedule'][2]['slot'],'L0_T0:01')
        self.assertEqual(plan['schedule'][-1]['slot'],'L0_T0:08')
        self.assertEqual(plan['overall_total_target'],28)
        self.assertEqual(plan['existing_jobs_count'],5)
        self.assertEqual(s63.load_or_init_plan(self.root),plan)
        status,ids=s63.reconcile(self.root,plan)
        self.assertEqual(len(ids),5)
        self.assertEqual(len([x for x in status.values() if x=='pending']),23)

    def test_cli_preview_and_selected_slot_never_submits(self):
        rc=s63.main(['--root',str(self.root),'--dry-run','--only','L0_T0', '--max-jobs','3'])
        self.assertEqual(rc,0)
        self.assertFalse(list((self.root/'results/S6_3/receipts').glob('*.json')))
        rc=s63.main(['--root',str(self.root),'--slot','L10_T0.005:02'])
        self.assertEqual(rc,0)
        self.assertFalse(list((self.root/'results/S6_3/receipts').glob('*.json')))

    def test_finished_jobs_are_skipped_and_incomplete_receipt_blocks_resume(self):
        plan=s63.load_or_init_plan(self.root)
        slot=plan['schedule'][0]
        mp,m=self.make_job('new-mock-one',slot['scenario'],'test_s63_job1')
        run_id='test_s63_job1'
        rp=s63.receipt_path(self.root,slot['slot'])
        s63.save_json(rp,{'status':'attempt_started','slot':slot['slot'],
                           'plan_id':plan['plan_id'],'run_id':run_id})
        statuses,ids=s63.reconcile(self.root,plan)
        self.assertEqual(statuses[slot['slot']],'complete')
        self.assertIn('new-mock-one',ids)
        self.assertEqual(s63.read_json(rp)['status'],'complete')
        slot2=plan['schedule'][1]
        rp2=s63.receipt_path(self.root,slot2['slot'])
        s63.save_json(rp2,{'status':'attempt_started','slot':slot2['slot'],
                           'plan_id':plan['plan_id'],'run_id':'unknown-never-submit'})
        with self.assertRaisesRegex(RuntimeError,'UNRESOLVED'):
            s63.reconcile(self.root,plan)

    def test_modified_s62_provenance_is_refused(self):
        s63.load_or_init_plan(self.root)
        planpath=self.root/'results/S6_2/U8_L3_T0.001_s62_plan.json'
        data=s63.read_json(planpath);data['backend_name']='untrusted_backend'
        s63.save_json(planpath,data)
        with self.assertRaises((ValueError,RuntimeError)):
            s63.load_or_init_plan(self.root)

    def test_batch_loop_two_jobs_then_resume_without_resubmission(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        plan=s63.load_or_init_plan(self.root)
        statuses,ids=s63.reconcile(self.root,plan)
        args=SimpleNamespace(account_name='test-saved-alias',
                             estimated_ru_per_job=.05, min_gap_minutes=0,
                             no_analysis=True)
        submitted=[]
        def pretend_ibm_run(cmd, cwd=None, check=False):
            scenario=cmd[cmd.index('--scenarios')+1]
            run_id=cmd[cmd.index('--run-id')+1]
            submitted.append((scenario,run_id))
            self.make_job(f'offline-ibm-job-{len(submitted)}',scenario,run_id)
            return SimpleNamespace(returncode=0)
        with patch.object(s63,'validate_locked_inputs',return_value=None), patch.object(s63.subprocess,'run',side_effect=pretend_ibm_run):
            s63.execute(self.root,plan,plan['schedule'][:2],args,statuses,ids)
            status2,ids2=s63.reconcile(self.root,plan)
            self.assertEqual(sum(v=='complete' for v in status2.values()),2)
            next_jobs=[j for j in plan['schedule'] if status2[j['slot']]=='pending'][:2]
            s63.execute(self.root,plan,next_jobs,args,status2,ids2)
        self.assertEqual(len(submitted),4)
        self.assertEqual([x[0] for x in submitted], ['L3_T0.001','L10_T0.005','L0_T0','L3_T0.001'])
        statuses3,_=s63.reconcile(self.root,plan)
        self.assertEqual(sum(v=='complete' for v in statuses3.values()),4)
        self.assertFalse(s63.lock_file(self.root).exists())

    def test_matplotlib_analysis_all_three_scenarios(self):
        import importlib.util
        import matplotlib
        matplotlib.use('Agg',force=True)
        plan=s63.load_or_init_plan(self.root)
        for i in (0,1,2):
            slot=plan['schedule'][i]
            mp,m=self.make_job(f'new-mock-{i}',slot['scenario'],f's63_test_{i}')
            rp=s63.receipt_path(self.root,slot['slot'])
            s63.save_json(rp,{'status':'complete','slot':slot['slot'],
                               'plan_id':plan['plan_id'],'run_id':f's63_test_{i}',
                               'manifest_path':mp.relative_to(self.root).as_posix(),
                               'manifest_sha256':s63.digest(mp),'job_id':m['job_id'],
                               'finished_utc':s63.utc()})
        # Use the identical plotting module installed in the local test repository.
        sys.path.insert(0,str(self.root))
        try:
            spec=importlib.util.spec_from_file_location('plot_s63_under_test',self.root/'scripts/plot_s6_3_results.py')
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            count=module.render(self.root)
        finally:
            sys.path.remove(str(self.root))
        self.assertEqual(count,8)
        output=self.root/'results/S6_3/figures'
        for scenario in s63.SCENARIOS:
            self.assertTrue((output/scenario/'01_probability_ideal_vs_hardware.png').is_file())
        self.assertTrue((output/'00_cross_scenario/01_optimal_probability_by_scenario.png').is_file())
        self.assertTrue((self.root/'results/S6_3/analysis/s63_all_scenario_aggregate.csv').is_file())


if __name__=='__main__':
    unittest.main(verbosity=2)
