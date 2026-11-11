"""S2 CLI integration test with clearly synthetic local inputs only."""
import json

import numpy as np


def test_run_s2_uses_s1_rolling_snapshot_and_records_hash(tmp_path):
    from run_s2 import run_s2
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    n = 8
    file = processed / "U8_rolling_inputs.npz"
    np.savez_compressed(file,
                        dates=np.array(["2025-12-31"]),
                        tickers=np.array([f"T{i}" for i in range(n)]),
                        universe="U8",
                        mu=np.array([np.linspace(.002,.015,n)]),
                        sigma=np.array([np.eye(n)*.001]),
                        rf=np.array([.001]))
    # No evaluation-only file is present; S2 must not require or load one.
    run = run_s2(root=tmp_path, universe="U8", previous_bits="00000000",
                 risk_aversions=(1.0, 3.0), cost_rates=(0.0, .001))
    assert run["csv"].exists() and run["manifest_path"].exists()
    assert len(run["table"]) == 4*256
    manifest = json.loads(run["manifest_path"].read_text())
    assert manifest["source_s1_sha256"] and len(manifest["source_s1_sha256"]) == 64
    assert manifest["tickers_in_bitstring_order"] == [f"T{i}" for i in range(n)]
    assert manifest["previous_holdings_are_illustrative"]
    assert run["table"]["bitstring"].nunique() == 256
