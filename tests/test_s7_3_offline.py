"""Offline S7.3 verification; never accesses IBM Quantum."""
import importlib.util, json, sys, types, tempfile
from pathlib import Path
import unittest

SRC=Path(__file__).resolve().parents[1]/'scripts'/'run_s7_3.py'
spec=importlib.util.spec_from_file_location('s73',SRC)
s73=importlib.util.module_from_spec(spec);spec.loader.exec_module(s73)

class FakeOp:
    def __init__(self,name,n):self.name=name;self.n=n
    def inverse(self):return FakeOp(self.name,self.n)
class FakeInstruction:
    def __init__(self,operation,qubits,clbits): self.operation=operation;self.qubits=qubits;self.clbits=clbits
class FakeReg:
    def __init__(self,kind,n):self.bits=[(kind,i) for i in range(n)]
class FakeCircuit:
    def __init__(self,*regs,name=None):
        self.qregs=[r for r in regs if r.bits[0][0]=='q'];self.cregs=[r for r in regs if r.bits[0][0]=='c']
        self.qubits=[x for r in self.qregs for x in r.bits];self.clbits=[x for r in self.cregs for x in r.bits]
        self.data=[];self.global_phase=0;self.metadata={}
    def append(self,op,qubits,clbits):self.data.append(FakeInstruction(op,qubits,clbits))
    def find_bit(self,bit):return types.SimpleNamespace(index=(self.qubits if bit[0]=='q' else self.clbits).index(bit))
    @property
    def num_qubits(self):return len(self.qubits)
    @property
    def num_clbits(self):return len(self.clbits)

class Tests(unittest.TestCase):
    def test_estimate_five_minute_scale(self):
        self.assertAlmostEqual(s73.estimate_ru(),5.26112,places=3)
    def test_shots(self):
        self.assertEqual(3*2*3*12*4096,884736)
    def test_frozen_order(self):
        plan={'variants':[{'depth':d,'fold_factor':f} for d in (1,4) for f in (1,3,5)]}
        one=s73.execution_list(plan,1);two=s73.execution_list(plan,1)
        self.assertEqual(one,two)
        self.assertEqual(len(one),72)
        self.assertEqual({(d,f):sum(v['depth']==d and v['fold_factor']==f for v in one) for d in (1,4) for f in (1,3,5)},
                         {(d,f):12 for d in (1,4) for f in (1,3,5)})
    def test_fold_preserves_measurement_and_gate_count(self):
        fake=types.SimpleNamespace(QuantumCircuit=FakeCircuit)
        old=sys.modules.get('qiskit');sys.modules['qiskit']=fake
        try:
            q=FakeReg('q',8);c=FakeReg('c',8);base=FakeCircuit(q,c)
            base.append(FakeOp('h',1),[q.bits[0]],[])
            base.append(FakeOp('ecr',2),[q.bits[0],q.bits[1]],[])
            base.append(FakeOp('ecr',2),[q.bits[0],q.bits[1]],[])
            base.append(FakeOp('measure',1),[q.bits[0]],[c.bits[0]])
            for factor in (1,3,5):
                folded=s73.fold_qpy(base,factor)
                self.assertEqual(s73.native_count(folded),2*factor)
                self.assertEqual(folded.data[-1].operation.name,'measure')
                self.assertEqual(folded.data[-1].clbits,[c.bits[0]])
        finally:
            if old is None:sys.modules.pop('qiskit',None)
            else:sys.modules['qiskit']=old
    def test_unsupported_gates_refused(self):
        fake=types.SimpleNamespace(QuantumCircuit=FakeCircuit)
        old=sys.modules.get('qiskit');sys.modules['qiskit']=fake
        try:
            q=FakeReg('q',8);c=FakeReg('c',8);base=FakeCircuit(q,c)
            base.append(FakeOp('iswap',2),[q.bits[0],q.bits[1]],[])
            with self.assertRaises(RuntimeError):s73.fold_qpy(base,3)
        finally:
            if old is None:sys.modules.pop('qiskit',None)
            else:sys.modules['qiskit']=old
    def test_receipt_status_no_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);root.joinpath('results/S7_3/receipts').mkdir(parents=True)
            s73.write_json(root/'results/S7_3/receipts/block_01.json',{'status':'UNRESOLVED','block':1})
            done,unresolved,pending=s73.status(root,{})
            self.assertEqual([k for k,_ in unresolved],[1]);self.assertEqual(pending,[2,3])

if __name__=='__main__':unittest.main()
