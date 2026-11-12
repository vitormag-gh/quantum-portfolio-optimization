"""S4 output integration tests; all inputs are synthetic, never historical."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from scripts.run_s3 import run_s3
from scripts.run_s4 import run_s4


def generate_fixture(root:Path,n=8):
    out=root/'data'/'processed';out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(2026)
    a=rng.normal(0,.01,(n,n))
    sigma=a.T@a
    np.savez_compressed(out/f'U{n}_rolling_inputs.npz',
                        dates=np.array(['2024-12-31'],dtype='U10'),
                        tickers=np.array([f'ETF{i}' for i in range(n)],dtype='U10'),
                        mu=np.linspace(-.005,.012,n).reshape(1,n),
                        sigma=sigma.reshape(1,n,n),
                        rf=np.array([.002]),universe=np.array(f'U{n}'))


def test_s4_from_validated_s3_and_reproducible(tmp_path):
    generate_fixture(tmp_path)
    run_s3(root=tmp_path,universe='U8',risk_aversions=(0.,3.),cost_rates=(0.,.001))
    a=run_s4(root=tmp_path,universe='U8',trials=4,budget=16,seed=42)
    assert len(a['summary'])==8
    assert len(a['trials'])==4*2*4
    assert len(a['convergence'])==4*2*16
    assert a['files']['exact_optima'].exists()
    assert (a['summary']['hit_rate']>=0).all() and (a['summary']['hit_rate']<=1).all()
    assert (a['trials']['objective_gap']>=0).all()
    for p in a['files'].values():assert p.exists()
    with open(a['files']['manifest']) as f: manifest=json.load(f)
    assert manifest['source_s1_sha256']
    assert manifest['algorithm_parameters']['candidate_evaluations_per_trial']==16
    assert manifest['source_s3_coefficients_sha256']
    b=run_s4(root=tmp_path,universe='U8',trials=4,budget=16,seed=42)
    columns=['method','scenario','trial','seed','best_bitstring','objective_gap','optimal_hit']
    pd.testing.assert_frame_equal(a['trials'][columns],b['trials'][columns])


def test_s4_rejects_modified_financial_data_and_previous_mismatch(tmp_path):
    generate_fixture(tmp_path)
    run_s3(root=tmp_path,universe='U8',risk_aversions=(0,),cost_rates=(0,))
    with pytest.raises(ValueError,match='previous'):
        run_s4(root=tmp_path,universe='U8',previous_bits='00000000',trials=1,budget=4)
    source=tmp_path/'data'/'processed'/'U8_rolling_inputs.npz'
    with np.load(source) as data:
        content={k:data[k].copy() for k in data.files}
    content['mu'][0,0]+=.001
    np.savez_compressed(source,**content)
    with pytest.raises(ValueError,match='changed since S3'):
        run_s4(root=tmp_path,universe='U8',trials=1,budget=4)


def test_s4_requires_validated_s3_files(tmp_path):
    generate_fixture(tmp_path)
    with pytest.raises(FileNotFoundError,match='run_s3'):
        run_s4(root=tmp_path,universe='U8',trials=1,budget=4)
