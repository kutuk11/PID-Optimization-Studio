"""Deney çalıştırma ve sonuç kaydı."""
import argparse, csv, json
from pathlib import Path
from dataclasses import asdict, replace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from algorithms.engines import Evaluator, de_reference, de_numpy, nsga_reference, nsga_numpy, sample_reference
from model import Plant, Scenario, BOUNDS, BASELINE, TRAIN, VALIDATION, simulate, metrics, objectives, weighted_score

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def scenario_from_dict(raw):
    raw=dict(raw); raw["plant"]=Plant(**raw["plant"]); return Scenario(**raw)

def progress_report(stage):
    def emit(event):
        print('@PROGRESS '+json.dumps(dict(stage=stage, **event), allow_nan=False), flush=True)
    return emit


def main():
    p=argparse.ArgumentParser(); p.add_argument('--budget',type=int,default=1800); p.add_argument('--seed',type=int,default=42); p.add_argument('--out',default='results'); p.add_argument('--multi',choices=['numpy','nsga2','random'],default='numpy'); p.add_argument('--scenario-json',type=Path); p.add_argument('--de-engine',choices=['scipy','numpy'],default='numpy'); p.add_argument('--population',type=int,default=60); p.add_argument('--factor',type=float,default=.7); p.add_argument('--de-cr',type=float,default=.9); p.add_argument('--nsga-cr',type=float,default=.9); p.add_argument('--eta-c',type=float,default=20.); p.add_argument('--eta-m',type=float,default=20.); p.add_argument('--mutation',type=float,default=1/3); p.add_argument('--progress',action='store_true'); a=p.parse_args()
    if not 5 <= a.population <= 500 or a.budget < 2*a.population or a.budget%a.population:
        p.error('MaxFEs en az iki popülasyon ve popülasyonun tam katı olmalı (NP 5–500)')
    if not (0 < a.factor <= 2 and 0 <= a.de_cr <= 1 and 0 <= a.nsga_cr <= 1 and 0 <= a.mutation <= 1 and 0 < a.eta_c <= 100 and 0 < a.eta_m <= 100):
        p.error('Geçersiz operatör ayarları')
    de_opts=dict(population=a.population,factor=a.factor,crossover=a.de_cr,progress=progress_report('de') if a.progress else None)
    nsga_opts=dict(population=a.population,crossover=a.nsga_cr,eta_c=a.eta_c,eta_m=a.eta_m,mutation=a.mutation,progress=progress_report('multi') if a.progress else None)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    train=TRAIN
    if a.scenario_json:
        train=replace(scenario_from_dict(json.loads(a.scenario_json.read_text(encoding='utf-8'))),name=TRAIN.name)
        simulate(BASELINE,train)  # model validation before optimization
    de_method='DE (SciPy)' if a.de_engine=='scipy' else 'DE (NumPy)'
    de,dev=(de_reference if a.de_engine=='scipy' else de_numpy)(a.seed,a.budget,train,**de_opts)
    if dev.calls != a.budget: raise RuntimeError('DE değerlendirme bütçesi tamamlanmadı')
    if a.multi == 'numpy':
        method='NSGA-II (NumPy)'; xs,fs,mev=nsga_numpy(a.seed,a.budget,train,**nsga_opts)
    elif a.multi == 'nsga2':
        method='NSGA-II (pymoo)'; xs,fs,mev=nsga_reference(a.seed,a.budget,train,**nsga_opts)
    else:
        method='Rastgele örnekleme (NSGA-II değil)'; xs,fs,mev=sample_reference(a.seed,a.budget,train,progress=nsga_opts['progress'])
    if mev.calls != a.budget: raise RuntimeError('Çok amaçlı değerlendirme bütçesi tamamlanmadı')
    if a.progress: print('@PROGRESS '+json.dumps(dict(stage='final_front',front=fs.tolist())),flush=True)
    ix=int(np.argmin([weighted_score(f) for f in fs])); selected=xs[ix]
    methods={'Başlangıç PID':BASELINE,de_method:de,method:selected}
    rows=[]
    for scenario in [train,VALIDATION]:
        fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True,layout='constrained')
        for j,(name,x) in enumerate(methods.items()):
            d=simulate(x,scenario); m=metrics(d); rows.append(dict(scenario=scenario.name,method=name,Kp=x[0],Ki=x[1],Kd=x[2],J=weighted_score([m['f1'],m['f2']]),**m))
            np.savetxt(out/f'{scenario.name}_{j}.csv',d,delimiter=',',header='time_s,setpoint_m3h,true_flow_m3h,measured_flow_m3h,frequency_hz',comments='',fmt='%.8g')
            line,=ax[0].plot(d[:,0]/60,d[:,2],label=name); ax[0].plot(d[:,0]/60,d[:,3],':',color=line.get_color(),alpha=.55); ax[1].plot(d[:,0]/60,d[:,4],label=name)
        ax[0].plot(d[:,0]/60,d[:,1],'k--',label='Hedef'); ax[0].set_ylabel('Debi (m³/h)'); ax[1].set_ylabel('Frekans (Hz)'); ax[1].set_xlabel('Zaman (dk)'); ax[0].legend(fontsize=8); ax[0].set_title(f'{scenario.name} • SIMÜLASYON (noktalı: ölçülen debi)'); ax[1].set_ylim(scenario.plant.fmin-1,scenario.plant.fmax+1)
        for v in ax: v.grid(alpha=.2)
        fig.savefig(out/f'{scenario.name}.png',dpi=150); plt.close(fig)
    write_csv(out/'metrics.csv',rows)
    write_csv(out/'pareto.csv',[dict(Kp=x[0],Ki=x[1],Kd=x[2],f1=f[0],f2=f[1],J=weighted_score(f),selected=int(i==ix)) for i,(x,f) in enumerate(zip(xs,fs))])
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained'); ax.scatter(fs[:,0],fs[:,1],label=method); ax.scatter(*fs[ix],marker='*',s=160,label='Ağırlıklı tercih'); ax.scatter(*objectives(de,train),marker='D',label='DE'); ax.scatter(*objectives(BASELINE,train),marker='x',label='Başlangıç'); ax.set(xlabel='f1 = MAE / 90',ylabel='f2 = toplam frekans değişimi / 100 Hz',title='Baskın olmayan çözümler • simülasyon'); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.savefig(out/'pareto.png',dpi=150); plt.close(fig)
    write_csv(out/'convergence.csv',[dict(FEs=i+1,de_best_J=d,multi_best_J=m) for i,(d,m) in enumerate(zip(dev.history,mev.history))])
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained'); ax.semilogy(np.arange(1,dev.calls+1),np.maximum(dev.history,1e-15),label=de_method); ax.semilogy(np.arange(1,mev.calls+1),np.maximum(mev.history,1e-15),label=method); ax.set(xlabel='FEs',ylabel='Görülen en iyi ağırlıklı J',title='Yakınsama • tek koşu'); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.savefig(out/'convergence.png',dpi=150); plt.close(fig)
    (out/'settings.json').write_text(json.dumps(dict(seed=a.seed,budget=a.budget,population=a.population,de_settings=dict(F=a.factor,CR=a.de_cr),nsga_settings=dict(crossover=a.nsga_cr,eta_c=a.eta_c,eta_m=a.eta_m,mutation=a.mutation),de_FEs=dev.calls,de_method=de_method,multi_FEs=mev.calls,multi_method=method,train=asdict(train),validation=asdict(VALIDATION),bounds=BOUNDS.tolist(),weights=[.9,.1],note='Tek koşu; simülasyon, nihai istatistiksel deney değil.'),ensure_ascii=False,indent=2),encoding='utf-8')
    print(de_method, '| FEs:',dev.calls,'| Çok amaçlı FEs:',mev.calls,'|',method)
    for r in rows: print(r['scenario'],r['method'], 'MAE=%.3f TV=%.3f J=%.4f'%(r['MAE'],r['TV_Hz'],r['J']))
    print('Çıktı:',out.resolve())
if __name__=='__main__': main()
