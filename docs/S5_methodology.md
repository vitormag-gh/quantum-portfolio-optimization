# S5 — Ideal statevector QAOA and classical angle optimization

Status: **implemented and tested with synthetic S1/S3/S4 fixtures; run with your actual U8 data on your computer.**

## Scientific question

How does standard-depth QAOA allocate probability to portfolios minimizing the **cash-aware Markowitz and trading-cost objective**? We compare p=1 and p=2, across nine S3/S4 scenarios, using ideal noiseless simulations and finite ideal shots. **No actual IBM hardware and no device-noise simulation are included in S5.** Hardware/noise belong to S6. We do not claim quantum advantage.

## Exact mathematical conventions

Use the validated S3 Hamiltonian:

$$
H_C=c_I I+\sum_i h_iZ_i+\sum_{i<j}J_{ij} Z_i Z_j.
$$

Let $s=\sum_i|h_i|+\sum_{i<j}|J_{ij}|$ (or 1 when the sum is numerically zero). All $h_i,J_{ij}$ come from S3 on the current date and previous holdings, not from the exact solution, future returns, or tests.

The **actual circuit** for each layer $k$ is:

$$
U_C(\gamma_k)=\exp[-i\gamma_k(H_C-c_I I)/s],\qquad
U_B(\beta_k)=\prod_i\exp[-i\beta_k X_i].
$$

The cost unitary is implemented using $R_Z(2\gamma_k h_i/s)$ on each qubit and $R_{ZZ}(2\gamma_k J_{ij}/s)$ on each logical pair. The mixer is $R_X(2\beta_k)$ on each qubit. Start in $|+\rangle^{\otimes N}$; apply **cost first, mixer second** in each QAOA layer. Omitting $c_I I$ in the gate sequence only removes a global phase; the original monthly costs, including turnover constant, are retained in output.

`theta` order: `gamma_1, ..., gamma_p, beta_1, ..., beta_p` (two angles per layer).

`gamma` is searched over a declared interval $[-2\pi,2\pi]$; this is **not asserted to be its exact period**, because normalized Ising spectra need not be integral. $
`beta` in $[0,\pi]`.

S5 uses **COBYLA** (SciPy) with 96 exact expectation evaluations per restart by default, three starts per scenario-depth, bounded angles and deterministic seed derivation. It retains the best *evaluated in-bounds* point even if COBYLA terminates without an optimality certificate. The optimized expectation is:

$$
\langle C\rangle=\sum_{x\in\{0,1\}^{N}}P_{\gamma,\beta}(x)C(x)
$$

where `C(x)` is the **unaltered S2/S3 cost in monthly financial units**, not scaled cost. The internal minimized expression is its offset-free normalized expectation, which is equivalent up to a positive scaling and additive constant.

## Measurements and interpretations

- `ideal_probability_exact_optimum`: sum of output probabilities over **all** S4 exact-optimal bitstrings, not just one, using the same absolute tie tolerance.
- `ideal_expected_objective` and `expected_objective_gap`: distribution average vs exact minimum; not the best portfolio ever observed.
- `best_sampled_gap`: objective gap of the lowest-energy state observed in the ideal finite-shot sample.
- `sampled_exact_hit_rate`: observed sample frequency of exact optima; Wilson 95% interval applies to **ideal-shot binomial uncertainty only**.
- `ideal_mean_cash_weight`, `ideal_mean_turnover`, `ideal_mean_portfolio_variance_monthly`: expected financial metrics of the quantum output distribution; they do not imply a realized backtest.
- `s4_annealing_trial_hit_rate`: side-by-side classical context. S4 candidate evaluations, COBYLA training evaluations, shots and hardware jobs measure **different resources** and must not be presented as resource-matched comparisons.
- `angle_sensitivity.csv`: single-angle perturbations $\pm0.1, \pm0.3$ radians, clipped to the explicit search bounds; no additional optimization, to assess sensitivity of frozen angles.

**Bit order:** S1 ticker index $i$ = Qiskit qubit $i$. Statevector integer index is $\sum_i x_i 2^i$. The human ticker-order bitstring is therefore the reverse of a displayed Qiskit count key. The NPZ contains **numeric angles and Unicode metadata only** (no object-pickle required).

## Reproducibility and integrity

The runner verifies before training:

1. The S1 dataset fingerprint matches the S3 signed source fingerprint.
2. The S4 manifest references exactly the same S1 source and S3 coefficient SHA256.
3. The S4 exact optimum bitstrings and costs match fresh exact enumeration of the S3 QUBO.
4. Qiskit-indexed Ising energies match S3 QUBO energies, for every basis state.

Then it records seeds, budget per restart, initial/best angles, objective traces, ideal probabilities for *every* bitstring, a separate ideal-shot count sample, scenario parameters and package versions. `--tag` allows distinct experimental subsets not to overwrite the full run.

**Important:** Source hashes provide consistency within the local experiment; the CSVs themselves are not immutable signing certificates. For formal publication, archive the locked manifest and inputs separately before S6 physical runs.

## Usage

From repository root, after running S3 and S4 on the same U8 data:

```powershell
pip install -r requirements-s5.txt
python scripts/run_s5.py --universe U8 --depths 1,2 --restarts 3 --budget 96 --shots 4096 --seed 20261111
```

Optional quick pilot:

```powershell
python scripts/run_s5.py --universe U8 --scenarios L3_T0.001 --depths 1,2 --restarts 2 --budget 48 --shots 2048 --tag pilot
```

Notebook: `notebooks/05_S5_qaoa_simulation.ipynb` (uses `--tag notebook` via Python API). Full runner outputs under `results/S5/` include `*_s5_summary.csv`, `*_s5_restarts.csv`, `*_s5_convergence.csv`, `*_s5_probabilities.csv`, `*_s5_ideal_shots.csv`, `*_s5_angle_sensitivity.csv`, `*_s5_best_angles.npz` and `*_s5_manifest.json`.

## S6 handoff

The saved `gamma/beta` arrays and the exact S3 Hamiltonian can be loaded to create Qiskit circuits with `to_qiskit_circuit(..., measure=True)`. S6 will transpile on a selected backend, record the physical layout and native gate counts, then send pre-registered jobs and store raw QPU counts and job identifiers. Qiskit export is **optional** for the NumPy S5 simulator and must be verified on an actual Qiskit installation before hardware submission.

## Limitations

Noiseless expectation tuning need not optimize the finite-shot or noisy-hardware objective; p=2 may outperform p=1 or may not. QAOA probability of finding an exact optimum is generally less than one, even if the expected objective approaches the ground state. We cannot infer out-of-sample financial gains from one historical decision snapshot. The small eight-qubit benchmark is deliberately easy classically; the study does not imply quantum advantage.
