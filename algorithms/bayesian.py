"""Gauss süreci + Expected Improvement; sınırlı GP belleği."""
import numpy as np
from scipy.linalg import cholesky,cho_solve,solve_triangular
from scipy.special import ndtr
from scipy.spatial.distance import cdist

def kernel(a,b,length=.20):
    r=np.sqrt(5)*cdist(a,b)/length; return (1+r+r*r/3)*np.exp(-r)

def bayesian(cost,lower,upper,*,evaluations=120,seed=42,initial_points=12,candidates=384,memory=96,length=.20):
    lo,hi=np.asarray(lower,float),np.asarray(upper,float); d=len(lo)
    if evaluations<2 or np.any(hi<=lo) or initial_points<2 or memory<4 or candidates<2 or length<=0: raise ValueError('Geçersiz BO ayarı')
    rng=np.random.default_rng(seed); X=[]; Y=[]; history=[]
    for k in range(evaluations):
        if k<initial_points: x=rng.random(d)
        else:
            allx=np.asarray(X); ally=np.asarray(Y); ib=int(np.argmin(ally)); best=allx[ib]
            # Eski iyi noktalar + yakın geçmiş.
            ids=list(dict.fromkeys([ib]+list(np.argsort(ally)[:memory//3])+list(range(max(0,k-memory*2//3),k))))[:memory]
            a=allx[ids]; b=ally[ids]; mean=b.mean(); scale=max(b.std(),1e-9); z=(b-mean)/scale
            L=cholesky(kernel(a,a,length)+np.eye(len(a))*1e-6,lower=True); alpha=cho_solve((L,True),z)
            pool=np.vstack((rng.random((candidates//2,d)),np.clip(best+rng.normal(0,.08,(candidates-candidates//2,d)),0,1)))
            K=kernel(a,pool,length); mu=K.T@alpha; v=solve_triangular(L,K,lower=True)
            sd=np.sqrt(np.maximum(1-np.sum(v*v,axis=0),1e-12)); improve=(ally[ib]-mean)/scale-mu-.01; zz=improve/sd
            ei=improve*ndtr(zz)+sd*np.exp(-.5*zz*zz)/np.sqrt(2*np.pi); ei[np.min(cdist(pool,allx),axis=1)<1e-9]=-np.inf
            x=pool[int(np.argmax(ei))]
        X.append(x); Y.append(float(cost(lo+x*(hi-lo)))); history.append(min(Y))
    i=int(np.argmin(Y)); return lo+X[i]*(hi-lo),Y[i],len(Y),np.array(history)
