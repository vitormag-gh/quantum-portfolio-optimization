# S3 — QUBO and Ising transformation

**Status:** Implemented and verified on synthetic numerical fixtures. Actual market-derived S1 rolling inputs remain on the researcher's machine and must be tested locally.

## 1. Financial objective carried over from S2

With `N` ETFs, one investment block equals `1/N`; selected ETF allocation is `w_i=x_i/N`; residual risk-free cash is `1-sum(x)/N`.

All quantities use **monthly** units. Let:

- `mu[i]`: expected ETF monthly arithmetic return at the decision date;
- `rf`: known decision-time estimate of the monthly risk-free cash return;
- `Sigma[i,j]`: estimated monthly covariance;
- `lam >= 0`: risk-aversion parameter;
- `tau >= 0`: proportional one-way cost per dollar of ETF notional bought or sold;
- `p[i]`: previous binary ETF holding, fixed for a scenario;
- `x[i]`: future target binary ETF holding.

Minimize:

$$
C(x) = -\frac{1}{N}(\mu-r_f\mathbf 1)^\top x
+ \frac{\lambda}{N^2}x^\top\Sigma x
+ \frac{\tau}{N}\sum_{i=1}^{N}|x_i-p_i|.
$$

The full negative expected return has an additional constant `-rf`, omitted in both S2 and S3; it does not affect the optimizer. No cardinality penalty is needed: all bitstrings correspond to financially feasible, fully funded portfolios under the fixed-block convention.

## 2. Transaction-cost linearization and QUBO

For binary `x_i`, `p_i`:

$$
|x_i-p_i|=p_i+(1-2p_i)x_i.
$$

The exact S2 cost is:

$$
C(x)=x^\top Qx+c,
$$

$$
Q=\frac{\lambda}{N^2}\Sigma + \operatorname{diag}\left[-\frac{\mu-r_f\mathbf 1}{N}+\frac{\tau}{N}(\mathbf 1-2p)\right],
\quad c=\frac{\tau}{N}\sum_i p_i.
$$

**Symmetric-matrix convention:** `x.T @ Q @ x` counts each pair `(i,j)` twice for `i!=j`. If a paper writes the QUBO polynomial as `sum_i a_i x_i + sum_{i<j} b_ij x_i x_j`, then `a_i=Q_ii` and `b_ij=2 Q_ij`. This avoids a common factor-of-two error.

`c` is retained. For an all-cash target `x=0`, the target has zero ETF risk and excess return, but still incurs liquidation cost `c` if previously invested.

## 3. Ising transformation

Pauli-Z's eigenvalue on computational basis state `|x_i>` is `z_i=1-2x_i`, so `x_i=(I-Z_i)/2`.

$$
H_C = c_I I + \sum_i h_i Z_i + \sum_{i<j} J_{ij} Z_iZ_j,
$$

$$
c_I = c + \frac{\operatorname{tr}(Q)+\mathbf 1^\top Q\mathbf 1}{4},
\qquad h_i=-\frac12 \sum_j Q_{ij},
\qquad J_{ij}=\frac12 Q_{ij}\ (i<j).
$$

In code, `J` is stored as a symmetric **zero-diagonal** matrix for convenience; evaluate `sum_{i<j}` once or use `z.T @ J @ z / 2`. Include `c_I` when validating energies. When building the *cost-layer unitary*, the identity term produces only a global phase and can be omitted without changing measurement probabilities.

The dense covariance term may create up to `N*(N-1)/2` **logical** `ZZ` couplings (28 for U8). This count does **not** predict native routed two-qubit gate counts or SWAP overhead; those must be measured after transpilation in S6.

## 4. Bit ordering and Qiskit interoperability

The S1/S2/S3 human bitstring `10100000` means ticker positions 0 and 2 are selected. We map ticker index `i` to Qiskit qubit index `i`; Qiskit prints single-register bitstrings with qubit 0 on the right, so the displayed key is `00000101`.

- Keep **ticker index i ↔ qubit i** fixed throughout.
- For Qiskit `SparsePauliOp`, Pauli labels use rightmost character for qubit 0.
- For `Sampler` counts with a single classical register where classical bit `i` measures qubit `i`, reverse the displayed key to get S1 ticker order.
- If changing classical-register mappings or concatenating registers, decode the mapping explicitly instead of blindly reversing the key.

`to_qiskit_sparse_pauli_op()` exports either the full Hamiltonian (with identity) or the cost terms without the irrelevant identity constant. Qiskit is an **optional** dependency for S3; the numerical proofs do not require it.

## 5. Complete binary-state equivalence

For every scenario `(lambda,tau)`, `validate_all_basis_energies()` computes **every** bitstring in U8 (256 states) and checks:

1. `S2 C(x)` as calculated by `portfolio_statistics()`;
2. `QUBO C(x)=x.T @ Q @ x + c`;
3. `Ising E(x)=<x|H_C|x>` in the computational basis;
4. numerical equality within an explicit tolerance (`1e-11` by default);
5. equality of the set of minimizing bitstrings, including ties.

This is an exhaustive check of **discrete energies**, **not** an exhaustive search over continuous QAOA circuit angles `(gamma,beta)`. S4 will formally benchmark optimization algorithms and S5 will optimize circuit angles.

## 6. Execution and outputs

Run S1 first to create the financial inputs in `data/processed`.

```powershell
python scripts/run_s3.py --universe U8
python scripts/run_s3.py --universe U8 --date 2020-02-29 --previous 10101010
python scripts/run_s3.py --universe U8 --lambdas 0,3,10 --taus 0,0.001,0.005
```

Run `notebooks/03_S3_qubo_ising.ipynb` for the interactive, stepwise derivation and diagnostic comparison plot.

Artifacts are saved under `results/S3/`:

- `U8_DATE_basis_energies.csv`: all states, financial cost, QUBO energy, Ising energy, cash and gross turnover for every scenario;
- `U8_DATE_hamiltonians.npz`: reproducible numerical `Q`, constants, `h`, `J` and identity offsets; all stored arrays have numeric/Unicode dtypes, loadable with `allow_pickle=False`;
- `U8_DATE_s3_manifest.json`: input SHA256, tickers, scenario parameters, equivalence errors, logical ZZ counts, ties, exact reference minima and assumptions.

The files contain **no historical price archive** and **no IBM credentials**. They are mathematical derivations from the local S1 estimates.

## 7. Tests and next-stage interface

Run:

```powershell
python -m pytest -q tests/test_qubo_ising.py tests/test_run_s3.py
```

Unit/integration tests include U2/U8/U10/U12 synthetic positive-semidefinite covariances, all-cash liquidation, buys/holds/sells, exact minimizer sets, and human-versus-Qiskit bit ordering. Results generated from synthetic fixtures are **not market results**.

S4 will use these energies as exact benchmarks for classical optimization. S5 will use the Ising `Z` and `ZZ` coefficients for QAOA circuit construction; ensure explicit, recorded energy scaling and `gamma` angle conventions (real financial energy coefficients are often numerically small). S6 will perform real-hardware transpilation and execution audits.
