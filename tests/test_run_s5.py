"""End-to-end S5 integration: uses synthetic S1, validated S3/S4 outputs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from scripts.run_s3 import run_s3
from scripts.run_s4 import run_s4
from scripts.run_s5 import run_s5


def fixture(root:Path,n:int=8):
    out=root/'data'/'processed';out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(2026)
    r=rng.normal(0.,.012,(n,n))
    sigma=r@r.T
    np.savez_compressed(out/f'U{n}_rolling_inputs.npz',
        dates=np.array(['2025-12-31'],dtype='U10'),
        tickers=np.array([f'ETF{i}' for i in range(n)],dtype='U12'),
        mu=np.linspace(-.004,.011,n)[None,:],sigma=sigma[None,:,:],
        rf=np.array([.002]),universe=np.array(f'U{n}'))


def test_end_to_end_s5_outputs_and_seeds(tmp_path):
    fixture(tmp_path)
    run_s3(root=tmp_path,universe='U8',risk_aversions=(0.,3.),cost_rates=(0.,.001))
    run_s4(root=tmp_path,universe='U8',trials=3,budget=8,seed=44)
    data=run_s5(root=tmp_path,universe='U8',depths=(1,2),restarts=2,
                budget=18,shots=120,seed=20,scenarios=('L3_T0.001',))
    assert len(data['summary'])==2
    assert len(data['restarts'])==4
    assert len(data['probabilities'])==2*256
    assert data['summary']['ideal_probability_exact_optimum'].between(0,1).all()
    assert (data['summary']['expected_objective_gap']>=0).all()
    assert data['summary']['sampled_exact_hit_count'].between(0,120).all()
    assert data['summary']['total_cobyla_function_evaluations'].between(2,36).all()
    assert data['summary']['cash_error_to_nearest_exact_optimum'].between(0,1).all()
    for p in data['files'].values(): assert p.is_file()
    with np.load(data['files']['angles'],allow_pickle=False) as a:
        assert a['gamma'].shape==(2,2)
    saved=json.loads(data['files']['manifest'].read_text(encoding='utf-8'))
    assert saved['source_s4_file_sha256']
    b=run_s5(root=tmp_path,universe='U8',depths=(1,2),restarts=2,
             budget=18,shots=120,seed=20,scenarios=('L3_T0.001',))
    cols=['scenario','depth','sampled_exact_hit_count','best_sampled_bitstring','ideal_probability_exact_optimum']
    pd.testing.assert_frame_equal(data['summary'][cols],b['summary'][cols])


def test_s5_requires_s4_and_rejects_stale_files(tmp_path):
    fixture(tmp_path)
    run_s3(root=tmp_path,universe='U8',risk_aversions=(3.,),cost_rates=(0.,))
    with pytest.raises(FileNotFoundError,match='Run S4'):
        run_s5(root=tmp_path,universe='U8',depths=(1,),restarts=1,budget=4,shots=4)
    run_s4(root=tmp_path,universe='U8',trials=1,budget=4)
    with pytest.raises(ValueError,match='Unknown scenario'):
        run_s5(root=tmp_path,universe='U8',depths=(1,),restarts=1,budget=4,shots=4,scenarios=('BOGUS',))
    src=tmp_path/'data'/'processed'/'U8_rolling_inputs.npz'
    with np.load(src,allow_pickle=False) as a:content={k:a[k].copy() for k in a.files}
    content['mu'][0,0]+=.0002
    np.savez_compressed(src,**content)
    with pytest.raises(ValueError,match='S1 input changed'):
        run_s5(root=tmp_path,universe='U8',depths=(1,),restarts=1,budget=4,shots=4)
