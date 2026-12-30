"""L2O başlangıcını ayrı sentetik pompa görevlerinde sınar."""
import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from model import TRAIN,BOUNDS,objectives,weighted_score
from algorithms.cmaes import cmaes
from algorithms.l2o import predict
from experiment import write_csv

def main():
    p=argparse.ArgumentParser();p.add_argument('--learned',default='results_example/learned.json');p.add_argument('--out',required=True);p.add_argument('--tasks',type=int,default=6);p.add_argument('--runs',type=int,default=5);p.add_argument('--budget',type=int,default=120);a=p.parse_args()
    if min(a.tasks,a.runs)<1 or a.budget<8: p.error('Geçersiz deney ayarı')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);learned=json.loads(Path(a.learned).read_text(encoding='utf-8')); rng=np.random.default_rng(2701);rows=[];summary=[];lo,hi=BOUNDS.T
    for i in range(a.tasks):
        plant=replace(TRAIN.plant,tau=float(rng.uniform(30,80)),delay=.5,qmax=float(rng.uniform(95,130)),threshold=float(rng.uniform(33,37)),slew=float(rng.uniform(.07,.14)))
        s=replace(TRAIN,name=f'heldout_{i}',plant=plant,target1=float(rng.uniform(65,100)),target2=float(rng.uniform(65,100)),disturbance_factor=float(rng.uniform(.85,1.)))
        d=[];c=[];w=[]
        for j in range(a.runs):
            seed=1000+j; cost=lambda x:weighted_score(objectives(x,s))
            _,cold,fe,_=cmaes(cost,lo,hi,evaluations=a.budget,seed=seed);_,warm,fe2,_=cmaes(cost,lo,hi,evaluations=a.budget,seed=seed,initial=predict(s,learned));assert fe==fe2==a.budget
            c.append(cold);w.append(warm);d.append(warm-cold);rows.append(dict(task=s.name,seed=seed,FEs=a.budget,cold_J=cold,warm_J=warm,delta=warm-cold,tau=plant.tau,delay=plant.delay,qmax=plant.qmax,target1=s.target1,target2=s.target2,disturbance=s.disturbance_factor))
        summary.append(dict(task=s.name,mean_cold=np.mean(c),mean_warm=np.mean(w),mean_delta=np.mean(d),warm_wins=int(np.sum(np.array(d)<0)),runs=a.runs))
    write_csv(out/'generalization_runs.csv',rows);write_csv(out/'generalization_summary.csv',summary);(out/'settings.json').write_text(json.dumps(dict(tasks=a.tasks,runs=a.runs,budget=a.budget,task_seed=2701,first_run_seed=1000,delay_s=TRAIN.plant.delay,dt_s=TRAIN.plant.dt,offline_FEs=learned['offline_FEs'],model_version=learned['model_version']),indent=2),encoding='utf-8');print('Tamamlandı:',out.resolve());print('Görev ortalaması daha düşük warm-start:',sum(r['mean_delta']<0 for r in summary),'/',len(summary))
if __name__=='__main__':main()
