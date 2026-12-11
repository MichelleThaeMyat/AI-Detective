"""Shared training and interactive inference logic."""
import numpy as np
from naive_bayes import likelihood, update, gains, entropy
from q_learning import K,state,ranked,choose,learn
from baselines import choose as baseline_choose

class Game:
    def __init__(self,matrix,method,noise,budget=20,q=None,seed=0,threshold=.95):
        self.method=method; self.q=q; self.budget=budget; self.threshold=threshold
        # M5 models the configured answer noise; other methods assume 2% flips.
        self.lik=likelihood(matrix,noise if method=='M5' else .02)
        self.p=np.ones(len(matrix))/len(matrix); self.available=np.arange(matrix.shape[1]); self.history=[]
        self.rng=np.random.default_rng(seed); self.done=False
    def context(self):
        g=gains(self.p,self.lik); s=state(self.method,self.p,len(self.history),self.budget,sum(a==2 for _,a in self.history))
        return s,ranked(g,self.available),g
    def action(self,epsilon=0):
        s,c,g=self.context()
        if len(self.history)>=self.budget or not len(c): return -1,K,s
        if self.method in ('M0','M1'): return baseline_choose(self.method,self.p,g,self.available,self.rng,self.threshold),K,s
        a=choose(self.q,s,c,self.rng,epsilon); return (-1 if a==K else int(c[a])),a,s
    def answer(self,j,a):
        if self.done or j not in self.available or a not in (0,1,2): raise ValueError('Invalid question or answer')
        self.p=update(self.p,self.lik[:,j],a); self.available=self.available[self.available!=j]; self.history.append((j,a))
    def guess(self): return int(np.argmax(self.p))

def episode(matrix,method,noise,budget,q,target,answers,rng,training=False,epsilon=0,alpha=.1,gamma=.95,beta=.5,cost=.025):
    game=Game(matrix,method,noise,budget,q,seed=int(rng.integers(2**31)))
    total=0.; base_total=0.; shaped=method in ('M4','M5')
    while True:
        h=entropy(game.p); j,a,s=game.action(epsilon if training else 0)
        if j<0:
            r=1. if game.guess()==target else -1.
            bonus=beta*h if shaped else 0.
            if training: learn(q,s,K,r+bonus,s,0,alpha,gamma,True)
            total+=r+bonus; base_total+=r; break
        game.answer(j,int(answers[j])); r=-cost
        # Potential Phi=-beta*H; terminal potential is zero, including forced stops.
        bonus=beta*(h-gamma*entropy(game.p)) if shaped else 0.
        ns,c,_=game.context()
        forced=len(game.history)>=budget or not len(c)
        if training:
            if forced:
                terminal_reward=1. if game.guess()==target else -1.
                if shaped: terminal_reward+=beta*entropy(game.p)
                learn(q,s,a,r+bonus+gamma*terminal_reward,ns,0,alpha,gamma,True)
            else: learn(q,s,a,r+bonus,ns,len(c),alpha,gamma,False)
        total+=r+bonus; base_total+=r
        if forced:
            rr=1. if game.guess()==target else -1.; total+=rr+(beta*entropy(game.p) if shaped else 0.); base_total+=rr; break
    top=np.argsort(-game.p,kind='stable')[:3]
    return {'correct':int(game.guess()==target),'top3':int(target in top),'questions':len(game.history),'base_reward':base_total,'confidence':float(game.p.max()),'target':target,'guess':game.guess(),'trace':game.history}
