"""Random and greedy acquisition baselines."""
import numpy as np

def choose(method,p,gain,available,rng,threshold=.95):
    if not len(available) or p.max()>=threshold: return -1
    if method=='M0': return int(rng.choice(available))
    return int(available[np.argmax(gain[available])])
