"""Ortak FEs bütçesiyle deney ve karşılaştırma."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'
import argparse,json,time
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon,rankdata
from model import TRAIN,VALIDATION,BASELINE,BOUNDS,simulate,metrics,weighted_score
from algorithms.engines import Evaluator,de_numpy,nsga_numpy
from algorithms.cmaes import cmaes
from algorithms.bayesian import bayesian
from algorithms.l2o import train_warmstart,predict
from experiment import write_csv,scenario_from_dict

METHODS=['DE','NSGA-II','CMA-ES','Bayesçi','L2O + CMA-ES']

def one(method,seed,budget,scenario,learned,progress=None):
    if method=='DE':
        x,ev=de_numpy(seed,budget,scenario,population=10,progress=progress); return x,ev,None
    if method=='NSGA-II':
        xs,fs,ev=nsga_numpy(seed,budget,scenario,population=10,progress=progress); ix=int(np.argmin([weighted_score(f) for f in fs])); return xs[ix],ev,(xs,fs,ix)
    ev=Evaluator(budget,scenario,progress); cost=lambda x:weighted_score(ev.evaluate(x)); lo,hi=BOUNDS.T
    if method=='Bayesçi': x,_,_,_=bayesian(cost,lo,hi,evaluations=budget,seed=seed)
    elif method in ('CMA-ES','L2O + CMA-ES'): x,_,_,_=cmaes(cost,lo,hi,evaluations=budget,seed=seed,initial=predict(scenario,learned) if method.startswith('L2O') else None)
    else: raise ValueError('Bilinmeyen yöntem: '+method)
    return x,ev,None

def row(s,name,x,seed,elapsed,fe):
    m=metrics(simulate(x,s)); return dict(scenario=s.name,method=name,seed=seed,FEs=fe,seconds=elapsed,Kp=x[0],Ki=x[1],Kd=x[2],J=weighted_score([m['f1'],m['f2']]),**m)

def run(out,runs,budget,seed,tasks,train_budget,train=TRAIN,model_path=None):
    if runs<1 or budget<20 or budget%10: raise ValueError('Bütçe 10 katı ve en az 20 olmalı')
    out=Path(out); out.mkdir(parents=True,exist_ok=False); simulate(BASELINE,train)
    training_start=time.perf_counter()
    if model_path: learned=json.loads(Path(model_path).read_text(encoding='utf-8'))
    else:
        print('L2O eğitim verisi oluşturuluyor...',flush=True); learned=train_warmstart(tasks,train_budget)
    predict(train,learned)  # uyumsuz kayıtları deney başlamadan reddet
    training_seconds=time.perf_counter()-training_start
    (out/'learned.json').write_text(json.dumps(learned,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=[]; hist={m:[] for m in METHODS}; first={}; first_front=None; total=runs*len(METHODS)*budget
    for i in range(runs):
        rseed=seed+i
        for j,name in enumerate(METHODS):
            offset=(i*len(METHODS)+j)*budget
            def progress(e):
                if e['fes']==1 or e['fes']==budget or e['fes']%max(1,budget//10)==0: print('@BATCH '+json.dumps(dict(done=offset+e['fes'],total=total,run=i+1,method=name,best=e['best'])),flush=True)
            start=time.perf_counter(); x,ev,front=one(name,rseed,budget,train,learned,progress); elapsed=time.perf_counter()-start
            if ev.calls!=budget: raise RuntimeError('FEs uyuşmazlığı')
            hist[name].append(ev.history)
            if i==0:
                first[name]=x
                if front is not None: first_front=front
            for s in [train,VALIDATION]: rows.append(row(s,name,x,rseed,elapsed,ev.calls))
            write_csv(out/'all_runs.csv',rows); print(f'{i+1}/{runs} {name}: J={rows[-2]["J"]:.6f}',flush=True)
    summary=[]; stats=[]
    for s in [train,VALIDATION]:
        for name in METHODS:
            subset=[r for r in rows if r['scenario']==s.name and r['method']==name]; result=dict(scenario=s.name,method=name,n=runs)
            for k in ['J','MAE','TV_Hz','seconds']:
                v=np.array([r[k] for r in subset]); result.update({k+'_mean':v.mean(),k+'_sd':v.std(ddof=1) if runs>1 else '',k+'_median':np.median(v),k+'_min':v.min(),k+'_max':v.max()})
            summary.append(result)
        ref=np.array([r['J'] for r in rows if r['scenario']==s.name and r['method']=='DE']); group=[]
        for name in METHODS[1:]:
            v=np.array([r['J'] for r in rows if r['scenario']==s.name and r['method']==name]); d=v-ref
            p=float(wilcoxon(d).pvalue) if runs>=5 and np.any(d) else (1. if runs>=5 else None)
            nz=d[d!=0]; ranks=rankdata(np.abs(nz)); effect=float(np.sum(np.sign(nz)*ranks)/ranks.sum()) if len(nz) else 0.
            group.append(dict(scenario=s.name,comparison=name+' vs DE',n=runs,p=p,holm_p=None,rank_biserial=effect,median_delta=float(np.median(d))))
        prev=0.
        for k,r in enumerate(sorted([r for r in group if r['p'] is not None],key=lambda a:a['p'])):
            prev=max(prev,min(1.,(len(group)-k)*r['p'])); r['holm_p']=prev
        stats.extend(group)
        cold=np.array([r['J'] for r in rows if r['scenario']==s.name and r['method']=='CMA-ES']); warm=np.array([r['J'] for r in rows if r['scenario']==s.name and r['method']=='L2O + CMA-ES']); d=warm-cold
        nz=d[d!=0]; ranks=rankdata(np.abs(nz)); effect=float(np.sum(np.sign(nz)*ranks)/ranks.sum()) if len(nz) else 0.
        p=float(wilcoxon(d).pvalue) if runs>=5 and len(nz) else (1. if runs>=5 else None)
        stats.append(dict(scenario=s.name,comparison='L2O + CMA-ES vs CMA-ES (ayrı hipotez)',n=runs,p=p,holm_p=None,rank_biserial=effect,median_delta=float(np.median(d))))
    write_csv(out/'summary.csv',summary); write_csv(out/'wilcoxon.csv',stats)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained'); conv=[]
    for name,values in hist.items():
        a=np.asarray(values); mean=a.mean(0); sd=a.std(0); ax.plot(np.arange(1,budget+1),mean,label=name); ax.fill_between(np.arange(1,budget+1),np.maximum(mean-sd,0),mean+sd,alpha=.12)
        conv.extend(dict(method=name,FEs=i+1,mean_J=m,sd_J=d) for i,(m,d) in enumerate(zip(mean,sd)))
    ax.set(xlabel='FEs',ylabel='Ortalama en iyi görülen J',title='Yakınsama • eğitim (±1 popülasyon std.)'); ax.legend(); ax.grid(alpha=.2); fig.savefig(out/'mean_convergence.png',dpi=140); plt.close(fig); write_csv(out/'mean_convergence.csv',conv)
    for s in [train,VALIDATION]:
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained'); ax.boxplot([[r['J'] for r in rows if r['scenario']==s.name and r['method']==m] for m in METHODS]); ax.set_xticks(range(1,len(METHODS)+1),METHODS); ax.set(ylabel='J (düşük iyi)',title=s.name+' • seçili PID'); ax.tick_params(axis='x',labelrotation=15); ax.grid(alpha=.2); fig.savefig(out/(s.name+'_boxplot.png'),dpi=140); plt.close(fig)
    # İlk koşu mevcut Sonuçlar sekmesine aktarılır.
    mr=[]
    for s in [train,VALIDATION]:
        fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True,layout='constrained')
        for j,(m,x) in enumerate({'Başlangıç PID':BASELINE,**first}.items()):
            d=simulate(x,s); mr.append(row(s,m,x,seed,0,0 if j==0 else budget)); ax[0].plot(d[:,0]/60,d[:,2],label=m); ax[1].plot(d[:,0]/60,d[:,4],label=m)
            np.savetxt(out/f'{s.name}_{j}.csv',d,delimiter=',',header='time_s,setpoint_m3h,true_flow_m3h,measured_flow_m3h,frequency_hz',comments='')
        ax[0].plot(d[:,0]/60,d[:,1],'k--',label='Hedef'); ax[0].legend(fontsize=8); ax[0].set_ylabel('Debi (m³/h)'); ax[1].set(xlabel='Zaman (dk)',ylabel='Frekans (Hz)'); fig.savefig(out/f'{s.name}.png',dpi=140); plt.close(fig)
    write_csv(out/'metrics.csv',mr)
    xs,fs,ix=first_front; write_csv(out/'pareto.csv',[dict(Kp=x[0],Ki=x[1],Kd=x[2],f1=f[0],f2=f[1],J=weighted_score(f),selected=int(i==ix)) for i,(x,f) in enumerate(zip(xs,fs))])
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained'); ax.scatter(fs[:,0],fs[:,1],label='NSGA-II'); ax.scatter(*fs[ix],marker='*',s=140,label='Seçili'); ax.set(xlabel='MAE / 90',ylabel='TV / 100',title='İlk koşu Pareto cephesi'); ax.legend(); fig.savefig(out/'pareto.png',dpi=140); plt.close(fig)
    (out/'settings.json').write_text(json.dumps(dict(seed=seed,budget=budget,runs=runs,train=asdict(train),validation=asdict(VALIDATION),multi_method='NSGA-II',offline_FEs=learned['offline_FEs'],training_seconds=training_seconds,learned_reused=bool(model_path),methods=METHODS,version='2.2',note='Simülasyon; metrics.csv ilk tohum, all_runs.csv tüm koşular; doğrulama optimizasyonda kullanılmadı.'),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Tamamlandı:',out.resolve(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--runs',type=int,default=30); p.add_argument('--budget',type=int,default=120); p.add_argument('--seed',type=int,default=42); p.add_argument('--tasks',type=int,default=24); p.add_argument('--train-budget',type=int,default=240); p.add_argument('--out',required=True); p.add_argument('--scenario-json',type=Path); p.add_argument('--learned',type=Path); a=p.parse_args()
    s=replace(scenario_from_dict(json.loads(a.scenario_json.read_text(encoding='utf-8'))),name=TRAIN.name) if a.scenario_json else TRAIN
    run(a.out,a.runs,a.budget,a.seed,a.tasks,a.train_budget,s,a.learned)
