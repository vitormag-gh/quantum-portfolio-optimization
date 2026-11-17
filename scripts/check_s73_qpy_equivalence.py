#!/usr/bin/env python3
"""Check that the saved S7.3 1×/3×/5× folded QPY circuits have the
same ideal output probability distribution for each QAOA depth.

Run inside your EXISTING project, where Qiskit is installed:

    python scripts/check_s73_qpy_equivalence.py --project-root .

No IBM connection or hardware submission. Compact active physical qubits before
simulation; otherwise a transpiled processor-wide ISA circuit may be too large.
"""
import argparse
from pathlib import Path
import numpy as np

SKIP = {'measure', 'barrier', 'delay'}

def compact_state(path, max_active_qubits=16):
    from qiskit import QuantumCircuit, qpy
    from qiskit.quantum_info import Statevector
    with path.open('rb') as f:
        qpy_circuit = qpy.load(f)[0]
    active = sorted({qpy_circuit.find_bit(q).index
                     for ci in qpy_circuit.data if ci.operation.name not in SKIP
                     for q in ci.qubits})
    if not active:
        raise RuntimeError('No active gates found in '+str(path))
    if len(active)>max_active_qubits:
        raise RuntimeError(f'{len(active)} active qubits exceed --max-active-qubits {max_active_qubits}; aborting, not approximating')
    positions = {i:j for j,i in enumerate(active)}
    compact = QuantumCircuit(len(active))
    compact.global_phase = qpy_circuit.global_phase
    for ci in qpy_circuit.data:
        if ci.operation.name in SKIP:
            continue
        if ci.clbits or getattr(ci.operation,'condition',None) is not None:
            raise RuntimeError('Nonunitary or classically conditioned gate encountered')
        qargs = [compact.qubits[positions[qpy_circuit.find_bit(q).index]] for q in ci.qubits]
        compact.append(ci.operation, qargs)
    return active, Statevector.from_instruction(compact).data

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-root',default='.',type=Path)
    ap.add_argument('--max-active-qubits',default=16,type=int)
    a=ap.parse_args()
    folder=a.project_root/'results'/'S7_3'/'qpy'
    for depth in [1,4]:
        vecs={}
        for fold in [1,3,5]:
            p=folder/f'L3_T0.001_p{depth}_fold{fold}.qpy'
            active,vec=compact_state(p,max_active_qubits=a.max_active_qubits)
            vecs[fold]=(active,vec)
            print(f'p={depth}, fold={fold}: {len(active)} active physical qubits, {len(vec)} ideal amplitudes')
        ref_active,ref=vecs[1]
        for fold in [3,5]:
            active,vec=vecs[fold]
            if active!=ref_active:
                raise AssertionError(f'p={depth} fold={fold} changes active qubit subset')
            err=float(np.max(np.abs(np.abs(ref)**2-np.abs(vec)**2)))
            print(f'  p={depth} 1× versus {fold}×: max probability discrepancy = {err:.3e}')
            if err>1e-9:
                raise AssertionError(f'Folded circuit changes ideal probability distribution at p={depth}, fold={fold}')
    print('PASS: folded circuits preserve ideal distributions at p=1 and p=4')

if __name__=='__main__':
    main()
