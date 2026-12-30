"""Pozitif ağırlıklı CMA-ES, normalize edilmiş uzay."""
import numpy as np

def cmaes(cost, lower, upper, *, evaluations=1800, population_size=8, sigma=.25, seed=42, initial=None):
    lo,hi=np.asarray(lower,float),np.asarray(upper,float); n=len(lo); lam=population_size; mu=lam//2
    if n<1 or np.any(hi<=lo) or lam<4 or evaluations<lam or sigma<=0: raise ValueError('Geçersiz CMA-ES ayarı')
    rng=np.random.default_rng(seed); m=np.full(n,.5) if initial is None else np.clip((np.asarray(initial)-lo)/(hi-lo),0,1)
    w=np.log(mu+.5)-np.log(np.arange(1,mu+1)); w/=w.sum(); meff=1/(w@w)
    cc=(4+meff/n)/(n+4+2*meff/n); cs=(meff+2)/(n+meff+5); c1=2/((n+1.3)**2+meff)
    cmu=min(1-c1,2*(meff-2+1/meff)/((n+2)**2+meff)); ds=1+2*max(0,np.sqrt((meff-1)/(n+1))-1)+cs
    chi=np.sqrt(n)*(1-1/(4*n)+1/(21*n*n)); C=np.eye(n); pc=np.zeros(n); ps=np.zeros(n)
    best=None; value=np.inf; calls=gen=0; history=[]
    while calls<evaluations:
        eig,B=np.linalg.eigh((C+C.T)/2); eig=np.maximum(eig,1e-12); A=B*np.sqrt(eig); inv=(B/np.sqrt(eig))@B.T
        count=min(lam,evaluations-calls); raw=m+sigma*(rng.standard_normal((count,n))@A.T)
        # Sınırları yansıt; güncellemede gerçek adımları kullan.
        x=1-np.abs(np.mod(raw,2)-1); scores=np.array([float(cost(lo+v*(hi-lo))) for v in x]); calls+=count
        order=np.argsort(scores); i=order[0]
        if scores[i]<value: value=float(scores[i]); best=lo+x[i]*(hi-lo)
        history.append(value)
        if count<lam: break
        y=(x[order[:mu]]-m)/sigma; yw=w@y; m+=sigma*yw; gen+=1
        ps=(1-cs)*ps+np.sqrt(cs*(2-cs)*meff)*(inv@yw)
        h=float(np.linalg.norm(ps)/np.sqrt(1-(1-cs)**(2*gen))/chi<1.4+2/(n+1))
        pc=(1-cc)*pc+h*np.sqrt(cc*(2-cc)*meff)*yw
        C=(1-c1-cmu+c1*(1-h)*cc*(2-cc))*C+c1*np.outer(pc,pc)+cmu*((y.T*w)@y); C=(C+C.T)/2
        sigma=float(np.clip(sigma*np.exp((cs/ds)*(np.linalg.norm(ps)/chi-1)),1e-6,2.))
    return best,value,calls,np.asarray(history)
