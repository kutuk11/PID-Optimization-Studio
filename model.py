"""Akademik pompa modeli; saha firmware'i veya doğrulanmış dijital ikiz değildir."""
from dataclasses import dataclass, asdict
import numpy as np
try:
    from numba import njit
except Exception:
    def njit(func): return func

BOUNDS = np.array([[0., .4], [0., .003], [0., 5.]])
BASELINE = np.array([.10, .0025, 0.])  # saha ayarlarının standart PID'ye aktarılmış temsili başlangıcı

@dataclass(frozen=True)
class Plant:
    dt: float = .5
    duration: float = 3600.
    fmin: float = 30.
    fmax: float = 50.
    threshold: float = 35.
    qmax: float = 112.
    tau: float = 45.
    delay: float = .5
    slew: float = .10
    derivative_tau: float = 10.
    bias: float = 35.
    initial_hz: float = 35.

@dataclass(frozen=True)
class Scenario:
    name: str
    plant: Plant
    target1: float = 90.
    target2: float = 90.
    change_s: float = 1800.
    disturbance_s: float = 2700.
    disturbance_factor: float = 1.

TRAIN = Scenario('nominal_egitim', Plant())
VALIDATION = Scenario('ayri_dogrulama', Plant(tau=60.), 90., 75., 1800., 2700., .90)

@njit
def _simulate(gains, dt, duration, fmin, fmax, threshold, qmax, tau, delay, slew, derivative_tau, bias, initial_hz, target1, target2, change_s, disturbance_s, disturbance_factor):
    n = int(round(duration/dt)); d = int(round(delay/dt))
    data = np.zeros((n+1, 5))  # time, target, true flow, measured flow, applied frequency
    kp,ki,kd = gains
    f=initial_hz; q=0.; integral=0.; prev_y=0.; dyf=0.
    a=1.-np.exp(-dt/tau); ad=1.-np.exp(-dt/derivative_tau)
    for k in range(n+1):
        t=k*dt; r=target1 if t<change_s else target2
        y=data[k-d,2] if d>0 and k>=d else (q if d==0 else 0.)
        data[k,0]=t; data[k,1]=r; data[k,2]=q; data[k,3]=y; data[k,4]=f
        if k==n: break
        e=r-y
        dyf += ad*((y-prev_y)/dt-dyf)
        prev_y=y
        proposed=integral+ki*e*dt
        raw=bias+kp*e+proposed-kd*dyf
        lo=max(fmin,f-slew*dt); hi=min(fmax,f+slew*dt)
        # Koşullu integral: doygunluğu veya hız sınırını kötüleştiren integrali dondur.
        if not ((raw>hi and e>0.) or (raw<lo and e<0.)):
            integral=proposed
        raw=bias+kp*e+integral-kd*dyf
        f=min(hi,max(lo,raw))
        factor=1. if t<disturbance_s else disturbance_factor
        qss=qmax*max(0.,f-threshold)/(fmax-threshold)*factor
        q+=a*(qss-q)
    return data

def simulate(gains, scenario=TRAIN):
    g=np.asarray(gains,dtype=float)
    if g.shape!=(3,) or not np.all(np.isfinite(g)) or np.any(g<0): raise ValueError('Kp, Ki, Kd: üç sonlu, negatif olmayan sayı gerekli.')
    p=scenario.plant
    if not np.isfinite(list(asdict(p).values())).all() or not np.isfinite([scenario.target1,scenario.target2,scenario.change_s,scenario.disturbance_s,scenario.disturbance_factor]).all(): raise ValueError('Model parametreleri sonlu olmalı.')
    if not (p.dt>0 and p.duration>=p.dt and p.tau>0 and p.derivative_tau>0 and 0<=p.fmin<=p.initial_hz<=p.fmax and p.fmin<=p.threshold<p.fmax and p.delay>=0 and p.slew>0 and p.qmax>0 and scenario.target1>=0 and scenario.target2>=0 and scenario.disturbance_factor>=0): raise ValueError('Geçersiz model parametresi')
    if not np.isclose(p.delay/p.dt,round(p.delay/p.dt)) or not np.isclose(p.duration/p.dt,round(p.duration/p.dt)): raise ValueError('Gecikme ve süre dt katı olmalı.')
    return _simulate(g,p.dt,p.duration,p.fmin,p.fmax,p.threshold,p.qmax,p.tau,p.delay,p.slew,p.derivative_tau,p.bias,p.initial_hz,scenario.target1,scenario.target2,scenario.change_s,scenario.disturbance_s,scenario.disturbance_factor)

def metrics(data):
    t,r,q,y,f=data.T; dt=t[1]-t[0]
    iae=float(np.sum((np.abs(r-q)[:-1]+np.abs(r-q)[1:])*.5)*dt)
    tv=float(np.abs(np.diff(f)).sum())
    mae=iae/(t[-1]-t[0]); tail=t>=t[-1]-300.
    settling=None
    if np.all(r==r[0]):
        bad=np.flatnonzero(np.abs(r-q)>.02*r[0]); first=0 if len(bad)==0 else bad[-1]+1
        if first<len(t) and t[-1]-t[first]>=300: settling=float(t[first])
    return dict(IAE=iae, MAE=mae, TV_Hz=tv, max_above_target=float(max(0.,np.max(q-r))), final_300s_MAE=float(np.mean(np.abs(r[tail]-q[tail]))), settling_s=settling, f1=mae/90., f2=tv/100.)

def objectives(gains,scenario=TRAIN):
    m=metrics(simulate(gains,scenario)); return np.array([m['f1'],m['f2']])

def weighted_score(f): return float(.9*f[0]+.1*f[1])
