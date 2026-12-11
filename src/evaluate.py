"""Evaluate fixed policies on independently generated response episodes."""
import numpy as np
from inference import episode

def evaluate(matrix,method,noise,budget,q,test,seed):
    rng=np.random.default_rng(seed); rows=[episode(matrix,method,noise,budget,q,y,a,rng) for y,a in test]
    keys=('correct','top3','questions','base_reward','confidence')
    report={k:float(np.mean([r[k] for r in rows])) for k in keys}
    report['episodes']=len(rows); report['accuracy']=report.pop('correct'); report['top3_accuracy']=report.pop('top3')
    return report,[r for r in rows if not r['correct']][:100]
