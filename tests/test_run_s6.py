"""S6 lock checks using synthetic ETF data, no QPU calls."""
import pytest
from scripts.run_s3 import run_s3
from scripts.run_s4 import run_s4
from scripts.run_s5 import run_s5
from scripts.run_s6 import load_locked_cases
from test_run_s5 import fixture


def test_s6_uses_locked_s5_inputs(tmp_path):
    fixture(tmp_path)
    run_s3(root=tmp_path,universe='U8',risk_aversions=(3.,),cost_rates=(.001,))
    run_s4(root=tmp_path,universe='U8',trials=2,budget=8,seed=3)
    run_s5(root=tmp_path,universe='U8',depths=(1,2),restarts=1,
           budget=8,shots=32,seed=4,scenarios=('L3_T0.001',))
    cases,meta=load_locked_cases(tmp_path,'U8',scenarios=('L3_T0.001',),depths=(1,2))
    assert len(cases)==2
    assert cases[0]['problem'].n==8
    assert cases[0]['scenario']=='L3_T0.001'
    assert cases[1]['depth']==2
    assert meta['previous_bits'] and meta['s5_angles_sha256']
    with pytest.raises(ValueError,match='Missing S5 trained angles'):
        load_locked_cases(tmp_path,'U8',scenarios=('L3_T0.001',),depths=(3,))
