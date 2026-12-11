"""Multiclass Bernoulli evidence model with explicit response noise."""
import numpy as np

def load_data(path):
    import json
    with open(path) as f: d=json.load(f)
    return d['animals'],d['attributes'],np.asarray(d['matrix'],dtype=int)

def likelihood(matrix, noise):
    # Symmetric answer flips, with clipping to avoid impossible evidence.
    e=float(np.clip(noise,.01,.49)); return e+(1-2*e)*matrix

def update(p, yes_likelihood, answer):
    # Unknown answers carry no evidence; they still cost one question.
    if answer==2: return p.copy()
    w=p*(yes_likelihood if answer==1 else 1-yes_likelihood)
    return w/w.sum()

def entropy(p):
    return float(-np.sum(p*np.log2(np.maximum(p,1e-300)))/np.log2(len(p)))

def gains(p, likelihoods):
    # Expected reduction in normalized posterior entropy for each question.
    yes=p[:,None]*likelihoods; no=p[:,None]*(1-likelihoods)
    py=yes.sum(axis=0); pn=no.sum(axis=0)
    hy=-np.sum(yes*np.log2(np.maximum(yes/py,1e-300)),axis=0)/np.log2(len(p))
    hn=-np.sum(no*np.log2(np.maximum(no/pn,1e-300)),axis=0)/np.log2(len(p))
    return entropy(p)-hy-hn
