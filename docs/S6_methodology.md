# S6 — QAOA cross-validation, hardware transpilation, and real IBM QPU sampling

**Status:** S6 runner and controls implemented. **No real IBM Quantum processor has been contacted or run by the delivered files in the author's environment.** Local Qiskit execution and IBM availability must be verified on the researcher's workstation. Do not describe S6 as experimentally complete until a valid IBM job ID and counts are recorded.

## Research purpose

Use frozen S5 COBYLA angles to investigate how results change between the independently implemented ideal statevector and actual measurement on a physical IBM QPU. The scientific emphasis is **measurement probability of exact portfolio optima, original monthly financial objective, cash weight, turnover, and native circuit cost**, not quantum advantage.

## Prerequisites

- S1 U8 rolling NPZ, validated S3 Hamiltonian archive + manifest, S4 exact and baseline outputs, and S5 full-run best angles + manifest for **the same U8, cutoff date, ETF ordering and previous holdings**.
- `pip install -r requirements-s6.txt` in the same Python environment that runs the notebooks. The S6 command checks fingerprints and refuses stale scenario sets.
- To contact real hardware: a valid current IBM Quantum Platform API key/instance or an already-saved named `QiskitRuntimeService` account. Do not upload or commit credentials. Check your IBM instance plan to understand potential costs.

## Phase A — local mathematical validation; no IBM account required

```powershell
python scripts/run_s6.py --mode local --universe U8 --scenarios L3_T0.001 --depths 1,2
```

- Builds S5's **same logical circuit**: `H` initialization, normalized `RZ/RZZ` cost unitary, then `RX` mixer, one or two layers.
- Independently verifies Qiskit statevector complex amplitudes up to global phase and the full 256-outcome probability distribution against the S5 NumPy simulator. Tolerance is `1e-10` by default; **a failure blocks QPU use**.
- Transpiles to an explicitly **synthetic** sparsely coupled `GenericBackendV2` model to assess routing. It is *not* a snapshot of a real IBM layout, performance or noise.
- Includes a reproducible **sign-scrambled cost control** with the same nonzero Z/ZZ interactions and coefficient magnitudes, but randomized signs. Its exact transpiled gate counts may still differ from the main circuit, and any control result must be evaluated using the **original financial objective**.
- Writes a local preflight JSON into `results/S6/`; **does not submit cloud jobs**.

## Phase B — inspect the real IBM backend, without running QPU jobs

```powershell
python scripts/run_s6.py --mode backend-check --universe U8 --scenarios L3_T0.001 --depths 1,2 --account-name Vitor-free-ibm
```

Or use `--backend <available_backend_name>`; without it the program asks the service for a least-busy physical backend. The selected backend and compiled ISA circuits are recorded. If calibration properties are available, they are saved separately with a SHA256 hash. **Backend-check connects and inspects but does not submit QPU jobs**.

The hardware transpiler can expand all-to-all dense covariance couplings into substantial SWAP routing. The JSON records native two-qubit gate counts by **operation arity** (not only `CX`/`CZ`), full transpiled depth, initial physical qubit map and final qubit order if available. `remaining_explicit_swap_operations` does *not* represent the total number of SWAPs: native gates often absorb/decompose routing.

## Phase C — explicit opt-in, paid/free-plan hardware use

After reviewing backend/plan and the Phase B manifest, start a small smoke test:

```powershell
python scripts/run_s6.py --mode hardware --universe U8 --scenarios L3_T0.001 --depths 1,2 --shots 1024 --account-name Vitor-free-ibm --confirm-hardware-run
```

This submits **four circuits** (main + sign-scrambled control for each p=1,2) in one Sampler job. To reduce consumption, use `--control none` (two circuits). To pin a specific backend, pass `--backend <actual_name>`. The user must **explicitly add `--confirm-hardware-run`**. If omitted, S6 refuses QPU submission. Default shots = 1,024 per circuit; a run can still consume a provider's quota or incur fees depending on the IBM instance plan.

The runner attempts to use the client-side `qiskit_ibm_runtime.executor_sampler.Sampler` introduced in Runtime 0.50, falling back to `SamplerV2` on older Runtime versions. It supplies one transpiled circuit per PUB, with a single `meas` register, and reads `pub_result.data.meas.get_counts()`.

**Critically, it saves the job ID to JSON immediately after `sampler.run()` returns and BEFORE blocking on `job.result()`.** If a network or queue failure interrupts the run, keep that JSON: it contains the IBM job identifier for recovery from the platform. Do not retry automatically without checking the original job status.

## Locked reproducibility and data provenance

For every S6 experiment:

- Lock `s1_sha256`, `s3_coefficients_sha256`, S4 manifest/exact/summary hashes, S5 manifest/angles hashes, ETF order, previous holdings, date and chosen scenarios.
- Record logical depths, native transpiled depth/size/operation counts, two-qubit gate counts, initial/final qubit mapping, hardware calibration snapshot (if supported), transpilation seed and SDK versions.
- Store `job_id`, timestamps, all raw per-bitstring counts (first in a standalone JSON snapshot, then as a CSV), and scenario-level measurements.
- Use the **financial objective in original monthly units** to score each bitstring. The circuit's Ising-normalization factor is an internal phase scale, not the reported financial cost.
- `meas` count keys are Qiskit MSB-first strings; reverse each to return to the S1 left-to-right ETF order. A Qiskit string `00000001` corresponds to the first ETF selected.
- For each arm, report the measured and ideal exact-optimum probability (including tied optima), Wilson 95% shot interval, mean financial cost/gap, best-observed bitstring/gap, mean cash, mean turnover and total variation distance from its **own** ideal circuit distribution.
- The sign-scrambled cost control is **not guaranteed to be depth-matched** after transpilation; verify gate counts before claiming any matched comparison. It does not substitute for a repeated-circuit calibration-drift study.

## Publication design and limitations

A single 1,024-shot test is a **smoke test**, not sufficient evidence about calibration drift or statistical repeatability. The final manuscript should lock a protocol, repeat circuits across distinct jobs or calibration windows, pre-specify any exclusion rule and retain failed jobs. A separate held-out hardware-angle-refinement experiment is a *desirable extension*, not implemented in this first S6 delivery. No QPU advantage is claimed; S4 simulated annealing was already 360/360 on U8.

S6 does not use `qiskit-aer` or pretend to emulate specific device noise. A noise model may be added later, with explicit distinction from hardware evidence.

## Reference documentation (official IBM Quantum)

- [Sampler quickstart](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/get-started-with-sampler)
- [Initialize IBM Quantum account](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/initialize-account)
- [IBM transpiler preset pass manager](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.transpiler.generate_preset_pass_manager)
- [GenericBackendV2 for local mock transpilation](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.providers.fake_provider.GenericBackendV2)

**S6 completion gate:** independent Qiskit/S5 statevector match; real backend transpilation audit; successful physical QPU submission; raw counts and job ID stored; at least one repeated physical experiment and suitable controls for manuscript analysis. The final milestone is not yet complete merely because the script exists.
