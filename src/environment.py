"""Independent simulated question-answer episodes for known animal classes."""
import numpy as np

class Simulator:
    def __init__(self,matrix,flip,unknown,seed):
        self.matrix=matrix; self.flip=flip; self.unknown=unknown; self.rng=np.random.default_rng(seed)
    def sample(self):
        # Pre-generate responses to every question for paired method comparisons.
        target=int(self.rng.integers(len(self.matrix)))
        a=self.matrix[target].copy()
        a ^= (self.rng.random(len(a))<self.flip).astype(int)
        a[self.rng.random(len(a))<self.unknown]=2
        return target,a
