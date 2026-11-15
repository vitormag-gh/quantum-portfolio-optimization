"""Run with: python -m unittest discover -s tests -p test_s7_1_offline.py -v"""
import hashlib
import pandas as pd
from pathlib import Path
import tempfile
import unittest
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_s7_1 import wilson, read_trusted_financial, calc_ideal, scenario_params, synthetic_control, read_measured_summary


class TestAuditMethods(unittest.TestCase):
    def test_wilson_extremes(self):
        a,b=wilson(0,1024)
        self.assertEqual(a,0)
        self.assertGreater(b,0)
        c,d=wilson(1024,1024)
        self.assertLess(c,1);self.assertAlmostEqual(d,1)

    def test_scenario_parameters(self):
        self.assertEqual(scenario_params('L3_T0.001'),(3.0,.001))
        self.assertEqual(scenario_params('L0_T0'),(0.0,0.0))
        with self.assertRaises(ValueError):scenario_params('L0_Tbad')

    def test_independent_financial_and_uniform_gamma_zero(self):
        n=8
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'U8_rolling_inputs.npz'
            mu=np.array([[.002,.001,.0009,.0007,.0004,.0003,.0002,.0001]])
            sigma=np.eye(n)[None,:,:]*.002
            rf=np.array([.00015])
            np.savez(p, dates=np.array(['2025-12-31']),mu=mu,sigma=sigma,rf=rf,
                     tickers=np.array(['SPY','IWM','VEA','VWO','IEF','LQD','TIP','VNQ']))
            sha=hashlib.sha256(p.read_bytes()).hexdigest()
            data=read_trusted_financial(p,{'s1_sha256':sha,'decision_date':'2025-12-31',
                   'tickers':['SPY','IWM','VEA','VWO','IEF','LQD','TIP','VNQ'],
                   'previous_bits':'10101010'})
            f=data['L3_T0.001']
            bit=np.array([1,0,1,0,0,0,0,0])
            val=-(mu[0]-rf[0])@bit/n+3*bit@(sigma[0]@bit)/(n*n)+.001*sum(abs(bit-np.array([1,0,1,0,1,0,1,0])))/n
            idx=5
            self.assertAlmostEqual(f['energies'][idx],val,places=13)
            for dep in [1,2]:
                angles=[0.0]*dep+[.7]*dep
                for arm in ['main','scrambled_cost_control']:
                    ideal=calc_ideal(f,angles,dep,arm)
                    np.testing.assert_allclose(ideal,np.ones(256)/256,rtol=0,atol=1e-14)

    def test_best_observed_bitstring_preserves_leading_zeros(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'summary.csv'
            p.write_text('best_observed_ticker_bits\n01010100\n10100000\n')
            df=read_measured_summary(p)
            self.assertEqual(df['best_observed_ticker_bits'].tolist(),['01010100','10100000'])
            self.assertTrue(all(isinstance(v,str) for v in df['best_observed_ticker_bits']))

    def test_invalid_bitstrings_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'summary.csv'
            p.write_text('best_observed_ticker_bits\n10100\n')
            with self.assertRaises(AssertionError):
                read_measured_summary(p)

    def test_scrambling_deterministic(self):
        h=np.arange(1.,9.); j=np.ones((8,8))-np.eye(8)
        a,b=synthetic_control(h,j);c,d=synthetic_control(h,j)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
        self.assertEqual(b.shape,(8,8))

if __name__=='__main__':unittest.main()
