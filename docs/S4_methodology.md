# S4 — Classical optimization benchmarks

**Stage:** S4 of the QPO Master Research Workflow. **Purpose:** provide a repeatable classical reference for S5 quantum QAOA. **Scope:** a cash-aware, 1/N fixed-block ETF model. S4 does **not** use real quantum hardware or forward realized returns.

## 1. Inputs and provenance

S4 consumes the **validated S3** QUBO coefficient archive (`results/S3/U8_DATE_hamiltonians.npz`), its `*_s3_manifest.json`, and the matching S1 rolling-input file. It checks SHA256 of the S1 input, decision date, ticker order, previous-holdings bitstring, and S3 scenario validation reports. It recomputes and checks the S2 portfolio objectives against the S3 QUBO for **all 2^N states**. The point-in-time S1 `mu`, `sigma`, `rf` are the only financial inputs. It never reads evaluation-only forward returns.

For default U8, the `N=8` binary ETF holdings are translated into `w_i=x_i/8`; the residual cash weight is `1-sum(x)/8`. Every one of the 256 bitstrings is feasible. S4 uses the same objective as S2/S3:

$$
C(x)=-\frac{1}{N}(\mu-r_f\mathbf 1)^\top x
+\frac{\lambda}{N^2}x^\top\Sigma x
+\frac{\tau}{N}\sum_i|x_i-x_i^{\mathrm{prev}}|=x^\top Qx+c.
$$

`lambda` and `tau` follow the S3 saved scenario manifest. All costs use monthly decimal return units. The constant `-rf` from the full negative-return objective was omitted consistently in S2/S3/S4; `c`, the trade-cost constant, **is** retained.

## 2. Three classical algorithms

### Exact enumeration (oracle)

Enumerate `0...0` to `1...1` and compute the QUBO energy for every bitstring. Return minimum/maximum objective, the full set of *tied* optimal bitstrings, and exact solution attributes (ETF count, cash weight, expected return, volatility, turnover). A fixed absolute numerical tolerance defaults to `1e-12` monthly objective units. This provides mathematical ground truth for U8 (256 candidates), U10 (1,024) and U12 (4,096), **not** a claim of computational difficulty or quantum advantage.

### Simulated annealing (SA)

Run repeated Metropolis searches using **single-bit ETF flips**. At each candidate, a cost increase `delta>0` is accepted with probability `exp(-delta/T)`; a non-increasing move is accepted. Decrease temperature geometrically from `0.5*scale` to `0.001*scale`, where:

$$
\mathrm{scale}=\max_i\left(|Q_{ii}|+2\sum_{j\ne i}|Q_{ij}|\right).
$$

The scale is based **only on Q coefficients**, not on the exact optimum or an exhaustive search of objective values. One-bit flips use the incremental identity

$$
\Delta_i C=(1-2x_i)\left[Q_{ii}+2\sum_{j\ne i}Q_{ij}x_j\right].
$$

Default `96` candidate evaluations include the random initial state. The output is the **best visited state**, not the final Markov-chain state. Default `40` independently seeded trials per scenario measure optimizer variability.

### Uniform random search

Sample `96` independent random bitstrings **with replacement** per trial. Since all bitstrings are financially feasible under the residual-cash model, there is no feasibility filtering. The candidate count and number of trials match SA. Random sampling makes no use of QUBO structure or oracle information. For `m` exact optimal bitstrings in a state space of `2^N`, the theoretical probability to see at least one optimum in `B` independent random samples is:

$$
P_{\mathrm{random}}(\mathrm{hit\ by\ B})=1-\left(1-\frac{m}{2^N}\right)^B.
$$

**Budget caveat:** candidate evaluations are **not** matched floating-point operations. SA uses O(N) flip energy updates, while random search evaluates a full QUBO. Wall-clock timings are machine-dependent diagnostics, not controlled evidence of asymptotic algorithmic speed.

## 3. Result and uncertainty definitions

- **Exact-optimal hit:** best visited portfolio equals any exact minimum-energy bitstring; ties are included.
- **Objective gap:** `C(best found) - C(exact)`, lower is better, minimum zero.
- **Normalized gap:** objective gap divided by `C(max)-C(min)` for that scenario. This is a nonnegative gap, **not** an offset-sensitive approximation ratio. If the entire objective is flat, the normalized gap is defined as zero.
- **Near-optimal hit:** normalized gap at most 1% (an **illustrative, predeclared** threshold; this is not a claim of economic materiality).
- **Cash allocation error and turnover error:** absolute difference between the best-found portfolio value and the nearest **exact-optimal** portfolio's value for each metric, respecting tied optima.
- **Hit probability:** successful independent optimizer trials divided by trial count; Wilson 95% CI. The CI captures trial-to-trial stochastic optimization outcomes on a **single** historical decision snapshot, not cross-date market uncertainty and not physical shot uncertainty.
- **Convergence:** mean and median best-so-far objective gap and hit fraction by candidate evaluation count.

A uniform baseline hit rate is strongly dependent on the candidate budget. Do not compare S4 trial-based hit rates directly with S5 single-shot quantum probabilities without accounting for the number of shots and classical evaluations. If using best-of-many QAOA shots, disclose that classical post-processing searched the observed candidates.

## 4. Run instructions

From the repository root on your machine, using your S1-generated financial data and successful S3 outputs:

```powershell
python scripts/run_s3.py --universe U8
python scripts/run_s4.py --universe U8
python scripts/run_s4.py --universe U8 --trials 40 --budget 96 --seed 20261111
```

If you previously ran S3 for a particular date or holdings vector, pass the same `--date` to S4. S4 reads prior holdings from the validated S3 artifact; if you provide `--previous`, it must match the saved value exactly. If S1 data have changed since S3, rerun S3 to rebuild consistent coefficients before S4.

For optional larger **classical** instances, run S3 and S4 separately using `--universe U10` or `U12`. The fixed ETF block becomes 1/N, changing allocation granularity, so U8/U10/U12 are not strictly matched financial problems. Avoid interpreting these as evidence of quantum scaling.

The script generates five files in `results/S4/`:

1. `U8_DATE_exact_optima.csv` — every true minimizing portfolio and its financial metrics.
2. `U8_DATE_benchmark_summary.csv` — trial hit rates, Wilson CIs, gap statistics and exact enumeration timing.
3. `U8_DATE_benchmark_trials.csv` — per-trial seeds, best bitstrings, cash/turnover and gaps.
4. `U8_DATE_convergence.csv` — best-so-far gap and success fraction by evaluation count.
5. `U8_DATE_s4_manifest.json` — algorithm parameters, input checksums and methodological limitations.

The notebook `notebooks/04_S4_classical_optimization.ipynb` explains and visualizes a chosen scenario. Tests are self-contained synthetic fixtures; no synthetic results are represented as historical market observations.

## 5. S5 quantum handoff

Each S5 scenario should use the **same** saved S3 Hamiltonian, decision date, previous holdings and financial objective. Report exact optimal bitstrings and S4 classical performance alongside quantum measured bitstring distributions. For valid comparisons, lock and disclose shots, parameter evaluations, chosen portfolio selection rule, random seeds, and cost/gate budgets. Exact classical enumeration is already overwhelmingly efficient at N=8; our paper will claim **benchmarking**, not speedup.
