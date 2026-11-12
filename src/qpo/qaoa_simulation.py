"""S5 — Reproducible, *ideal statevector* QAOA for the S3 Ising portfolio model.

Two-layer optimization: classical COBYLA tunes gamma/beta; the quantum-style
statevector samples binary ETF holdings. No QPU calls, device noise, or claims
of quantum advantage. The optional Qiskit circuit builder is for S6 handoff.

Circuit convention (for each layer):
   |+>^n -> exp(-i gamma_k * (H-offset I)/scale)
          -> exp(-i beta_k * sum_i X_i).
Angles are theta=[gamma_1,...,gamma_p,beta_1,...,beta_p].
Cost normalization `scale=sum(|h|)+sum_{i<j}|J_ij|` uses only the Ising
coefficients, NOT an exact optimum or hidden forward market information.
This normalization preserves cost ranking, but is crucial because monthly
portfolio objective coefficients are around 1e-3 and COBYLA uses order-one
trust-region steps. Results always report original monthly financial units.

Qiskit convention: ticker i == qubit i; array index=sum(2**i*x_i).
Therefore the human-facing ticker-order string is reversed when displayed
as a Qiskit count key. The offset only produces a global phase and is omitted
from circuit gates.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

from .qubo_ising import IsingModel


@dataclass(frozen=True)
class QAOAProblem:
    ising: IsingModel
    energy_by_index: np.ndarray
    states_by_index: np.ndarray
    scale: float

    @property
    def n(self) -> int:
        return self.ising.n

    @property
    def energies(self) -> np.ndarray:
        return self.energy_by_index

    def __post_init__(self):
        m=1<<self.ising.n
        if self.energy_by_index.shape!=(m,) or self.states_by_index.shape!=(m,self.ising.n):
            raise ValueError('QAOAProblem dimensions mismatch')
        if self.scale<=0 or not np.isfinite(self.scale) or not np.isfinite(self.energy_by_index).all():
            raise ValueError('Invalid Hamiltonian scale or energy vector')


@dataclass(frozen=True)
class QAOARun:
    depth: int
    seed: int
    initial_angles: np.ndarray
    angles: np.ndarray
    expected_objective: float
    success: bool
    message: str
    function_evaluations: int
    trace_evaluation: np.ndarray
    trace_expected_cost: np.ndarray
    trace_best_so_far: np.ndarray


def make_problem(model: IsingModel, *, maximum_bits: int=16) -> QAOAProblem:
    """Build cost vector ordered by Qiskit statevector indices, not S1 labels."""
    n=model.n
    if not (1<=n<=maximum_bits):
        raise ValueError(f'Ideal statevector capped at {maximum_bits} qubits')
    indices=np.arange(1<<n,dtype=np.uint32)
    bits=((indices[:,None] >> np.arange(n,dtype=np.uint32))&1).astype(np.int8)
    z=1.-2.*bits
    # Coupling matrix is symmetric; 1/2 avoids counting each ZZ pair twice.
    energies=model.offset + z@model.fields + 0.5*np.einsum('bi,ij,bj->b',z,model.couplings,z,optimize=True)
    upper=np.triu(model.couplings,1)
    scale=float(np.abs(model.fields).sum()+np.abs(upper).sum())
    if scale<=1e-30: scale=1.0
    return QAOAProblem(model,np.asarray(energies,dtype=float),bits,scale)


def ticker_bits_from_index(index:int,n:int)->str:
    if not 0<=index<(1<<n):
        raise ValueError('Bit index out of range')
    return ''.join(str((index>>i)&1) for i in range(n))


def index_from_ticker_bits(bits:str)->int:
    if not bits or set(bits)-{'0','1'}:
        raise ValueError('Expected string of binary ETF holdings')
    return sum((int(b)<<i) for i,b in enumerate(bits))


def validate_angles(angles, depth:int)->np.ndarray:
    a=np.asarray(angles,dtype=float)
    if depth<1 or a.shape!=(2*depth,) or not np.isfinite(a).all():
        raise ValueError('Expected finite gamma[0:p] and beta[0:p]')
    return a


def ideal_statevector(problem:QAOAProblem,angles,*,depth:int)->np.ndarray:
    """Exactly simulate diagonal Z/ZZ phase then X mixers, using NumPy only."""
    a=validate_angles(angles,depth)
    p=problem.n
    vector=np.full(1<<p,1/np.sqrt(1<<p),dtype=complex)
    normalized=(problem.energies-problem.ising.offset)/problem.scale
    for layer in range(depth):
        gamma=float(a[layer]); beta=float(a[depth+layer])
        vector*=np.exp(-1j*gamma*normalized)
        cs=np.cos(beta); sn=np.sin(beta)
        for qubit in range(p):
            stride=1<<qubit
            block=vector.reshape(-1,2,stride)
            zero=block[:,0,:].copy(); one=block[:,1,:].copy()
            block[:,0,:]=cs*zero-1j*sn*one
            block[:,1,:]=cs*one-1j*sn*zero
    return vector


def ideal_probabilities(problem:QAOAProblem,angles,*,depth:int)->np.ndarray:
    psi=ideal_statevector(problem,angles,depth=depth)
    probs=np.abs(psi)**2
    return probs/probs.sum()


def expected_cost(problem:QAOAProblem,angles,*,depth:int)->float:
    probs=ideal_probabilities(problem,angles,depth=depth)
    return float(probs @ problem.energies)


def normalized_expectation(problem:QAOAProblem,angles,*,depth:int)->float:
    probs=ideal_probabilities(problem,angles,depth=depth)
    return float(probs @ ((problem.energies-problem.ising.offset)/problem.scale))


def angle_bounds(depth:int)->list[tuple[float,float]]:
    # Normalized Hamiltonian has no guaranteed exact gamma period: the interval
    # below is an explicit *search-domain choice*, not a mathematical identity.
    return [(-2*np.pi,2*np.pi)]*depth + [(0.,np.pi)]*depth


def initial_angles(depth:int, seed:int, restart:int)->np.ndarray:
    if depth<1 or restart<0:
        raise ValueError('depth >=1, restart >=0')
    if restart==0:
        # Deterministic baseline with small positive gamma and nonzero mixer.
        return np.r_[np.linspace(.35,.85,depth),np.linspace(.9,.4,depth)]
    rng=np.random.default_rng(int(seed))
    return np.r_[rng.uniform(-np.pi,np.pi,size=depth),rng.uniform(.1,np.pi-.1,size=depth)]


def optimize_cobyla(problem:QAOAProblem, *, depth:int=1, budget:int=96,
                    seed:int=0,restart:int=0, tol:float=1e-4)->QAOARun:
    """Optimize exact noiseless expectation with bounded, derivative-free COBYLA.

    Function evaluations are circuit *expectation* evaluations, not shots or
    QPU jobs. The best evaluated in-domain point is retained, even if COBYLA
    ends at a worse point or reaches the prescribed evaluation budget.
    """
    if depth<1 or int(budget)!=budget or budget<2 or not np.isfinite(tol) or tol<=0:
        raise ValueError('Invalid depth, evaluation budget, or tolerance')
    start=initial_angles(depth,seed,restart)
    trace=[];best=np.inf;best_angles=start.copy();call=0
    bounds=angle_bounds(depth)
    def fun(a):
        nonlocal best,best_angles,call
        call+=1
        score=normalized_expectation(problem,a,depth=depth)
        if np.all([lo-1e-9<=v<=hi+1e-9 for v,(lo,hi) in zip(a,bounds)]):
            if score<best:
                best=score;best_angles=np.asarray(a,dtype=float).copy()
        trace.append((call,score*problem.scale+problem.ising.offset,
                      best*problem.scale+problem.ising.offset))
        return score
    result=minimize(fun,start,method='COBYLA',bounds=bounds,
                    options={'maxiter':int(budget),'rhobeg':.5,'tol':tol,'catol':1e-7})
    # Some older SciPy implementations may evaluate slightly outside boundaries;
    # returns the best valid point, keeping the experiment auditable.
    if not np.isfinite(best):
        raise RuntimeError('COBYLA did not evaluate any in-bounds parameter vector')
    tr=np.asarray(trace,dtype=float)
    return QAOARun(depth,int(seed),start,best_angles,
                   expected_cost(problem,best_angles,depth=depth),
                   bool(result.success),str(result.message),len(tr),
                   tr[:,0].astype(int),tr[:,1],tr[:,2])


def sample_ideal_counts(problem:QAOAProblem,angles,*,depth:int,shots:int,seed:int)->np.ndarray:
    """Ideal finite-shot measurements, indexed by Qiskit little-endian integers.

    Does NOT simulate readout/gate noise. Returns length 2**N count vector.
    """
    if int(shots)!=shots or shots<1:
        raise ValueError('shots must be a positive integer')
    return np.random.default_rng(int(seed)).multinomial(int(shots),ideal_probabilities(problem,angles,depth=depth))


def to_qiskit_circuit(problem:QAOAProblem,angles,*,depth:int,measure:bool=False):
    """Generate Qiskit circuit for later S6 simulation/hardware benchmarking.

    U_C = exp(-i gamma (H-offset)/scale) implemented by RZ(2 gamma h/scale)
    and RZZ(2 gamma J/scale). U_B by RX(2 beta). Offset is global phase only.
    """
    try:
        from qiskit import QuantumCircuit
    except ImportError as exc:
        raise ImportError('To export a circuit, install qiskit (pip install qiskit)') from exc
    a=validate_angles(angles,depth)
    qc=QuantumCircuit(problem.n)
    qc.h(range(problem.n))
    for layer in range(depth):
        gamma=float(a[layer]);beta=float(a[depth+layer]);scale=problem.scale
        for i,h in enumerate(problem.ising.fields):
            if abs(h)>1e-15:qc.rz(2*gamma*float(h)/scale,i)
        for i in range(problem.n):
            for j in range(i+1,problem.n):
                coeff=float(problem.ising.couplings[i,j])
                if abs(coeff)>1e-15: qc.rzz(2*gamma*coeff/scale,i,j)
        for i in range(problem.n):qc.rx(2*beta,i)
    if measure:
        qc.measure_all()
    return qc
