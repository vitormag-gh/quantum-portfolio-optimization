"""Offline S7.2 protocol tests. No IBM account and no Qiskit package required."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
LIB=Path('/mnt/data/qaoa-portfolio-lab')
if LIB.exists():sys.path.insert(0,str(LIB))

def get_module(file,name):
    spec=importlib.util.spec_from_file_location(name,BASE/'scripts'/file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

class TestProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s72=get_module('run_s7_2.py','run_s7_2_testing')
        cls.plot=get_module('plot_s7_2.py','plot_s7_2_testing')

    def test_interleave_and_job_total(self):
        s=self.s72.schedule()
        self.assertEqual(len(s),16)
        self.assertEqual(len(set(x['slot'] for x in s)),16)
        self.assertEqual([x['scenario'] for x in s[:4]],list(self.s72.SCENARIOS))
        self.assertEqual([x['repetition'] for x in s[-4:]],[4]*4)

    def test_resource_estimate_scales_with_shots(self):
        one=self.s72.estimates(9,4096)
        two=self.s72.estimates(9,8192)
        self.assertGreater(two,one)
        self.assertGreater(one,.2)
        self.assertLess(one,.5)

    def test_no_double_submit_for_existing_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.s72.path_for(root,'L3_T0.001:01')
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text('{}')
            self.assertTrue(p.exists())
            with self.assertRaisesRegex(ValueError,'Unknown slot'):
                self.s72.path_for(root,'L9_T0:11')

    def test_uniform_control_ideal(self):
        from qpo.qubo_ising import IsingModel
        from qpo.qaoa_simulation import make_problem,ideal_probabilities
        n=8
        model=IsingModel(0.,np.arange(1,n+1,dtype=float),np.zeros((n,n)),tuple(f'T{i}' for i in range(n)))
        problem=make_problem(model)
        angles=np.array([.4,.6])
        self.s72.train_uniform_check(problem,angles)
        u=self.s72.uniform_problem(problem)
        result=ideal_probabilities(u,angles,depth=1)
        self.assertTrue(np.allclose(result,1/256))

    def test_plot_synthetic_complete_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            mp=root/'results/S7_2/jobs/synthetic.json'
            mp.parent.mkdir(parents=True,exist_ok=True)
            receipt=root/'results/S7_2/receipts/L3_T0.001_repeat_01.json'
            receipt.parent.mkdir(parents=True,exist_ok=True)
            output=root/'results/S7_2/results/synthetic_measured_summary.csv'
            output.parent.mkdir(parents=True,exist_ok=True)
            cases=[];rows=[]
            for p in (1,2,3,4):
                for arm in ('main','scrambled_cost_control'):
                    i=len(cases)
                    cases.append({'scenario':'L3_T0.001','depth':p,'arm':arm,'transpiled_depth':p*120,
                                  'native_2q_gates':p*85})
                    rows.append({'pub_index':i,'job_id':'job-synthetic','scenario':'L3_T0.001','depth':p,
                                 'arm':arm,'shots':4096,'optimal_hits':400-20*p,
                                 'measured_probability_exact_optimum':(400-20*p)/4096,
                                 'ideal_probability_exact_optimum':.45-.01*p,
                                 'measured_expected_objective_gap':.001*p,
                                 'measured_mean_cash_weight':.7,'measured_mean_traded_notional':.4,
                                 'total_variation_from_ideal':.3})
            cases.append({'scenario':'L3_T0.001','depth':1,'arm':'uniform_reference_at_p1',
                          'transpiled_depth':6,'native_2q_gates':0})
            rows.append({'pub_index':8,'job_id':'job-synthetic','scenario':'L3_T0.001','depth':1,
                         'arm':'uniform_reference_at_p1','shots':4096,'optimal_hits':14,
                         'measured_probability_exact_optimum':14/4096,
                         'ideal_probability_exact_optimum':1/256,
                         'measured_expected_objective_gap':.001,
                         'measured_mean_cash_weight':.5,'measured_mean_traded_notional':.5,
                         'total_variation_from_ideal':.3})
            pd.DataFrame(rows).to_csv(output,index=False)
            mp.write_text(json.dumps({'status':'complete','circuit_count':9,'shots_per_circuit':4096,
                                      'backend_name':'ibm_marrakesh','run_id':'synthetic','job_id':'job-synthetic',
                                      'cases':cases,'outputs':{'summary':'results/S7_2/results/synthetic_measured_summary.csv'}}))
            receipt.write_text(json.dumps({'status':'complete','slot':'L3_T0.001:01',
                                           'manifest_path':'results/S7_2/jobs/synthetic.json'}))
            self.assertEqual(self.plot.run(['--root',str(root)]),0)
            path=root/'results/S7_2/analysis/figures/01_depth_vs_optimal_hit.png'
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size,5000)
            paired=pd.read_csv(root/'results/S7_2/analysis/s72_paired_jobs.csv')
            self.assertEqual(len(paired),1)

if __name__=='__main__':unittest.main(verbosity=2)
