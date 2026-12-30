"""Öğrenilmiş başlangıç; sentetik pompa görevlerinden ridge regresyon."""
import numpy as np
from dataclasses import replace
from model import TRAIN,BOUNDS,objectives,weighted_score
from algorithms.cmaes import cmaes

def features(s):
    p=s.plant; return np.array([p.tau/60,p.delay/.5,p.qmax/112,s.target1/90,s.target2/90,s.disturbance_factor,p.threshold/35,p.slew/.1])

def train_warmstart(tasks=24,budget=240,seed=901):
    if tasks<8 or budget<16: raise ValueError('Eğitim bütçesi yetersiz')
    rng=np.random.default_rng(seed); X=[]; Y=[]; records=[]; lo,hi=BOUNDS.T
    for i in range(tasks):
        p=replace(TRAIN.plant,tau=float(rng.uniform(30,80)),delay=.5,qmax=float(rng.uniform(95,130)),threshold=float(rng.uniform(33,37)),slew=float(rng.uniform(.07,.14)))
        s=replace(TRAIN,name=f'train_{i}',plant=p,target1=float(rng.uniform(65,100)),target2=float(rng.uniform(65,100)),disturbance_factor=float(rng.uniform(.85,1.)))
        x,j,_,_=cmaes(lambda a:weighted_score(objectives(a,s)),lo,hi,evaluations=budget,seed=seed+i)
        f=features(s); X.append(f); Y.append((x-lo)/(hi-lo)); records.append(dict(task=i,features=f.tolist(),pid=x.tolist(),J=j))
    X=np.asarray(X); Y=np.asarray(Y); mean=X.mean(0); std=np.maximum(X.std(0),.01); A=np.column_stack((np.ones(tasks),(X-mean)/std)); reg=np.eye(A.shape[1])*.5; reg[0,0]=0
    coef=np.linalg.solve(A.T@A+reg,A.T@Y)
    return dict(model_version='delay_0.5_v1',mean=mean.tolist(),std=std.tolist(),coef=coef.tolist(),tasks=tasks,budget=budget,offline_FEs=tasks*budget,seed=seed,records=records)

def predict(s,model):
    if model.get('model_version') != 'delay_0.5_v1': raise ValueError('Öğrenilmiş model güncel sürüme ait değil; yeniden eğitim gerekli.')
    z=(features(s)-model['mean'])/np.asarray(model['std']); y=np.r_[1,z]@np.asarray(model['coef']); lo,hi=BOUNDS.T
    return lo+np.clip(y,0,1)*(hi-lo)
