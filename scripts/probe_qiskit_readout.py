#!/usr/bin/env python3
"""Offline local Qiskit selftest: prove count ordering through a nontrivial layout.

No IBM credentials, QPU jobs or web access needed. Requires Qiskit.
This validates the local installed SDK/compiler semantics but cannot inspect
historical ISA circuits because only hashes, not QASM source, were archived.
"""
from __future__ import annotations
import sys
from qiskit import QuantumCircuit, transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector


def main():
    desired_ticker_bits='10100000' # first ETF and third ETF on
    qc=QuantumCircuit(8)
    for logical,bit in enumerate(desired_ticker_bits):
        if bit=='1':qc.x(logical)
    qc.measure_all()
    coupling=[(i,i+1) for i in range(7)] + [(7,0)]
    backend=GenericBackendV2(num_qubits=8,coupling_map=coupling,
                             basis_gates=['rz','sx','x','cz'],seed=42)
    forced=[3,5,2,7,0,6,4,1]
    isa=transpile(qc,backend=backend,initial_layout=forced,optimization_level=1,seed_transpiler=42)
    state=Statevector.from_instruction(isa.remove_final_measurements(inplace=False))
    best=max(enumerate(state.probabilities()),key=lambda t:t[1])[0]
    if state.probabilities()[best] < 1-1e-9:
        raise AssertionError('Expected deterministic computational-basis state')
    classic=[0]*8
    for op in isa.data:
        if op.operation.name!='measure':continue
        physical=isa.find_bit(op.qubits[0]).index
        cb=isa.find_bit(op.clbits[0]).index
        classic[cb]=(best >> physical)&1
    if len([op for op in isa.data if op.operation.name=='measure'])!=8:
        raise AssertionError('Expected eight measurements')
    qiskit_key=''.join(map(str,reversed(classic)))
    decoded=qiskit_key[::-1]
    print('Forced logical-to-physical layout:',forced)
    print('Expected ticker bits:          ',desired_ticker_bits)
    print('Compiled observed count key:   ',qiskit_key)
    print('Decoded ticker-order bits:     ',decoded)
    if decoded!=desired_ticker_bits:raise AssertionError('Physical mapping/readout decoding failed')
    print('PASS: SDK mapping c_i <- logical q_i preserved with a nontrivial physical layout.')

if __name__=='__main__':main()
