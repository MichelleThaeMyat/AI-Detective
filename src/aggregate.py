"""Aggregate completed experiment seeds and plot accuracy/question trade-offs."""
import argparse,json,pathlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',default='results'); p.add_argument('--out',default='analysis'); p.add_argument('--expected',type=int,default=120); a=p.parse_args(); out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
    jobs=sorted(pathlib.Path(a.results).glob('*/metadata.json'))
    if len(jobs)!=a.expected: raise SystemExit(f'Expected {a.expected} completed jobs; found {len(jobs)}')
    rows=[]; curves=[]; failures=[]
    for marker in jobs:
        meta=json.loads(marker.read_text()); tags={k:meta[k] for k in ('seed','noise','unknown')}
        for r in json.loads((marker.parent/'metrics.json').read_text()): rows.append({**tags,**r})
        for r in json.loads((marker.parent/'curves.json').read_text()): curves.append({**tags,**r})
        for f in marker.parent.glob('*_failures.json'):
            for r in json.loads(f.read_text()): failures.append({**tags,'method':f.stem.split('_')[0],**r})
    d=pd.DataFrame(rows); d.to_csv(out/'all_metrics.csv',index=False); pd.DataFrame(curves).to_csv(out/'learning_curves.csv',index=False); pd.DataFrame(failures).to_csv(out/'failure_cases.csv',index=False)
    cols=['accuracy','top3_accuracy','questions','base_reward','confidence']; s=d.groupby(['noise','unknown','method'])[cols].agg(['mean','std']); s.columns=['_'.join(c) for c in s.columns]; s.reset_index().to_csv(out/'summary.csv',index=False)
    pivot=d.pivot(index=['noise','unknown','seed'],columns='method',values=['accuracy','questions','base_reward']); pairs=[]
    for metric in ['accuracy','questions','base_reward']:
        for baseline in ['M0','M1','M2','M3','M4']:
            diff=(pivot[metric]['M5']-pivot[metric][baseline]).rename('difference').reset_index(); diff['metric']=metric; diff['baseline']=baseline; pairs.append(diff)
    pd.concat(pairs).to_csv(out/'paired_differences.csv',index=False)
    for u,g in d.groupby('unknown'):
        for metric in ('accuracy','questions','base_reward'):
            fig,ax=plt.subplots();
            for method,h in g.groupby('method'):
                stats=h.groupby('noise')[metric].agg(['mean','std']); ax.errorbar(stats.index,stats['mean'],yerr=stats['std'].fillna(0),label=method,marker='o')
            ax.set(xlabel='Answer flip probability',ylabel=metric,title=f'Unknown probability {u:.0%}'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{metric}_unknown_{u:.2f}.png',dpi=150); plt.close(fig)
    print(f'Aggregated {len(jobs)} jobs into {out}')
if __name__=='__main__': main()
