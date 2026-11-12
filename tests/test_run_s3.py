"""S3 CLI / artifact smoke tests with synthetic fixture, not market data."""
from pathlib import Path
import json
import numpy as np


def test_run_s3_outputs_and_dtype_safety(tmp_path):
    from scripts.run_s3 import run_s3
    n = 8
    output = tmp_path / "data" / "processed"
    output.mkdir(parents=True)
    a = np.arange(1, n+1, dtype=float)
    sigma = .0001 * np.eye(n) + .00001 * np.outer(a, a)
    np.savez_compressed(output / "U8_rolling_inputs.npz",
                        dates=np.array(["2020-02-29"],dtype="U10"),
                        tickers=np.array(["SPY", "IWM", "VEA", "VWO", "IEF", "LQD", "TIP", "VNQ"],dtype="U4"),
                        mu=np.full((1,n), .008),
                        sigma=sigma.reshape(1,n,n), rf=np.array([.002]),
                        universe=np.array("U8"))
    report = run_s3(root=tmp_path, universe="U8", risk_aversions=(0.0,3.0), cost_rates=(0.0,.001))
    assert report["energies_csv"].is_file()
    assert report["hamiltonians_npz"].is_file()
    assert report["manifest_path"].is_file()
    with np.load(report["hamiltonians_npz"],allow_pickle=False) as npz:
        assert npz["qubo_matrices"].shape==(4,8,8)
        assert npz["ising_couplings"].shape==(4,8,8)
        assert npz["tickers"][0]=="SPY"
    manifest = json.loads(report["manifest_path"].read_text())
    assert len(manifest["scenario_results"])==4
    assert all(row["max_abs_s2_ising"]<1e-11 for row in manifest["scenario_results"])
    import pandas as pd
    df = pd.read_csv(report["energies_csv"])
    assert len(df)==4*256
    assert np.allclose(df["s2_objective"], df["qubo_energy"])
    assert np.allclose(df["s2_objective"], df["ising_energy"])
