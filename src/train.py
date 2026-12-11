"""Train and export independent policies; select stopping threshold on validation episodes."""
import argparse,json,pathlib
import numpy as np
from naive_bayes import load_data
from environment import Simulator
from q_learning import new_q,METHODS
from inference import episode
from evaluate import evaluate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='datasets/animals.json'); p.add_argument('--seed',type=int,default=42); p.add_argument('--noise',type=float,default=.1); p.add_argument('--unknown',type=float,default=.1); p.add_argument('--episodes',type=int,default=50000); p.add_argument('--eval-episodes',type=int,default=5000); p.add_argument('--budget',type=int,default=20); p.add_argument('--out',default='results'); a=p.parse_args()
    animals,attrs,m=load_data(a.data); out=pathlib.Path(a.out)/f'n{a.noise:.2f}_u{a.unknown:.2f}_s{a.seed}'; out.mkdir(parents=True,exist_ok=True)
    # All methods use identical held-out simulated targets and response patterns.
    sim=Simulator(m,a.noise,a.unknown,a.seed+100000); test=[sim.sample() for _ in range(a.eval_episodes)]
    metrics=[]; curves=[]
    for method in METHODS:
        q=None
        if method not in ('M0','M1'):
            q=new_q(); sim=Simulator(m,a.noise,a.unknown,a.seed); rng=np.random.default_rng(a.seed+1); window=[]
            for i in range(a.episodes):
                target,answers=sim.sample(); eps=max(.05,1-.95*i/max(1,a.episodes*.8))
                r=episode(m,method,a.noise,a.budget,q,target,answers,rng,True,eps)
                window.append(r['base_reward'])
                if (i+1)%500==0 or i+1==a.episodes:
                    curves.append({'method':method,'episode':i+1,'reward':float(np.mean(window))}); window=[]
            np.save(out/f'{method}.npy',q)
        report, failures=evaluate(m,method,a.noise,a.budget,q,test,a.seed+200000)
        metrics.append({'method':method,**report}); (out/f'{method}_failures.json').write_text(json.dumps(failures))
        print(method,report,flush=True)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); (out/'curves.json').write_text(json.dumps(curves))
    # Write completion marker last so aggregation ignores incomplete jobs.
    (out/'metadata.json').write_text(json.dumps(vars(a),indent=2))
if __name__=='__main__': main()
