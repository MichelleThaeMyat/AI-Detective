"""Compact Q-learning over ranked question actions, not exponential masks."""
import numpy as np
from naive_bayes import entropy

K=5  # Actions 0..4 select a rank among available questions; action 5 stops.
METHODS=('M0','M1','M2','M3','M4','M5')

def state(method,p,step,budget,unknown_count):
    # M2 sees only progress; M3/M4 also see confidence and entropy; M5 sees unknown frequency.
    t=min(4,step*5//budget)
    if method=='M2': return (t,0,0,0)
    conf=min(4,int(p.max()*5)); ent=min(4,int(entropy(p)*5))
    u=min(2,int(3*unknown_count/max(1,step))) if method=='M5' else 0
    return (t,conf,ent,u)

def new_q(): return np.zeros((5,5,5,3,K+1),dtype=np.float64)

def ranked(gain,available):
    return available[np.argsort(-gain[available],kind='stable')][:K]

def choose(q,s,candidates,rng,epsilon=0):
    valid=np.r_[np.arange(len(candidates)),K].astype(int)
    if rng.random()<epsilon: return int(rng.choice(valid))
    v=q[s][valid]; return int(valid[np.argmax(v)])

def learn(q,s,a,r,next_s,next_n,alpha,gamma,terminal):
    # Bootstrap only over available ranked actions and stop; terminal value is zero.
    valid=np.r_[np.arange(next_n),K].astype(int)
    target=r if terminal else r+gamma*np.max(q[next_s][valid])
    q[s][a]+=alpha*(target-q[s][a])
