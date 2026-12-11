"""Core tests use a tiny synthetic fixture, never presented as AwA2 results."""
import unittest,sys,pathlib
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from naive_bayes import likelihood,update,gains,entropy
from q_learning import new_q,METHODS
from inference import Game,episode
from environment import Simulator

class Core(unittest.TestCase):
    def setUp(self): self.m=np.array([[0,0,1],[1,0,0],[1,1,1]])
    def test_posterior(self):
        p=np.ones(3)/3; l=likelihood(self.m,.1); q=update(p,l[:,0],1); self.assertAlmostEqual(q.sum(),1); self.assertGreater(q[1],q[0]); np.testing.assert_allclose(update(q,l[:,1],2),q)
    def test_gains(self): self.assertTrue(np.all(gains(np.ones(3)/3,likelihood(self.m,.1))>=-1e-10))
    def test_all_methods(self):
        for method in METHODS:
            q=new_q(); r=episode(self.m,method,.1,3,q,0,self.m[0],np.random.default_rng(1),method not in ('M0','M1'),1)
            self.assertLessEqual(r['questions'],3); self.assertEqual(len({j for j,a in r['trace']}),r['questions']); self.assertTrue(np.isfinite(q).all())
    def test_simulator(self):
        s=Simulator(self.m,0,0,42); y,a=s.sample(); np.testing.assert_array_equal(a,self.m[y])
if __name__=='__main__': unittest.main()
