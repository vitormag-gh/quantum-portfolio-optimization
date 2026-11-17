"""No QPU access: SDK usage compatibility and safe budget/resume checks."""
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / 'scripts' / 'run_s7_3.py'
spec = importlib.util.spec_from_file_location('s73_fixed', SRC)
s73 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s73)

class UsageTests(unittest.TestCase):
    def test_new_metrics_resource_units(self):
        class J:
            def metrics(self): return {'usage': {'status':'complete','unit':'resource_units','value':1.245,'qpu_charge_time_seconds':74.7}}
            def usage(self): raise AssertionError('Prefer explicit RU metrics')
        self.assertEqual(s73.read_job_ru(J()),(1.245,'job.metrics().usage.value (RU)'))

    def test_old_sdk_seconds_without_keyword(self):
        class J:
            def metrics(self): return {}
            def usage(self): return 60*1.75
        ru,src=s73.read_job_ru(J())
        self.assertAlmostEqual(ru,1.75)
        self.assertEqual(src,'job.usage() seconds / 60')

    def test_new_sdk_keyword(self):
        class J:
            def metrics(self): return {}
            def usage(self,resource_units=False):
                return 1.32 if resource_units else 79.2
        self.assertEqual(s73.read_job_ru(J()),(1.32,'job.usage(resource_units=True)'))

    def test_seconds_from_metrics(self):
        class J:
            def metrics(self): return {'usage': {'status':'complete','qpu_charge_time_seconds':90}}
            def usage(self): raise AssertionError('Should not need usage()')
        ru,src=s73.read_job_ru(J())
        self.assertEqual(ru,1.5)

    def test_pending_metrics_stops_safely(self):
        class J:
            def metrics(self): return {'usage': {'status':'pending','unit':'resource_units','value':1}}
            def usage(self): raise AssertionError('Should not consume provisional RU')
        ru,_=s73.read_job_ru(J())
        self.assertIsNone(ru)

    def test_reconcile_only_modifies_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            base=root/'results/S7_3/receipts'
            base.mkdir(parents=True)
            output=root/'results/S7_3/results/block_01_metrics.csv'
            output.parent.mkdir(parents=True)
            output.write_text('ok',encoding='utf8')
            receipt={'status':'complete','job_id':'test123','block':1,'actual_ru':None,'outputs':['results/S7_3/results/block_01_metrics.csv']}
            s73.write_json(base/'block_01.json',receipt)
            class Job:
                def metrics(self): return {'usage':{'status':'complete','unit':'resource_units','value':1.7}}
            class Service:
                def __init__(self,**kw): pass
                def job(self,jid):
                    assert jid=='test123'
                    return Job()
            fake=types.SimpleNamespace(QiskitRuntimeService=Service)
            with patch.dict(sys.modules,{'qiskit_ibm_runtime':fake}):
                s73.reconcile_usage(root,{},'Vitor-free-ibm')
            updated=s73.read_json(base/'block_01.json')
            self.assertEqual(updated['actual_ru'],1.7)
            self.assertEqual(updated['status'],'complete')
            self.assertTrue(output.is_file())
            self.assertFalse((base/'block_02.json').exists())
            self.assertFalse((base/'block_03.json').exists())

if __name__=='__main__': unittest.main()
