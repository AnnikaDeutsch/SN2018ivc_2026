"""Feasibility test (2026-10-05): can the ~200 d radio SED evolve into the 1365 d SED?

Fits all radio data 190-1370 d (incl. Mutie et al. 2022 1217 d points: light-curve-style fit)
with 2 components (SSA or FFA each), each with F_p and nu_p at t_ref = 600 d evolving as
power laws F_p ~ t^a, nu_p ~ t^b, with b <= 0 (turnover only moves down). 120-start least squares.

Usage: python sed_evolution_200_to_1365.py <ALMA_SYS> <shared|sep>
  ALMA_SYS: fractional calibration error added in quadrature to ALMA points (e.g. 0.10)
  shared:   one p for both components; sep: p per component (when p is free)
Results are documented in CLAUDE_radio_SOP.md ("Feasibility: 200 d -> 1365 d").
"""
import numpy as np, pandas as pd, itertools
from scipy.optimize import least_squares
def ssa(nu, F, nup, p):
    x = nu / nup; return 1.582 * F * x**2.5 * (-np.expm1(-x**(-(p + 4) / 2)))
def ffa(nu, F, nuff, p):
    x = nu / nuff; return F * x**(-(p - 1) / 2) * np.exp(-x**-2.1)
K={"S":ssa,"F":ffa}
TREF=600.0
d=pd.read_csv('/Users/adeutsch/SN2018ivc_2026/data/radio_18ivc_data.csv')
w=d[(d.phase>=190)&(d.phase<=1370)].sort_values('phase')
nu,f,e,t=w.freq.values,w.flux.values,w.flux_err.values,w.phase.values
import sys
ALMA_SYS=float(sys.argv[1]); PSEP=sys.argv[2]=='sep'
alma=w.telescope.values=='ALMA'
e=np.where(alma,np.hypot(e,ALMA_SYS*f),e)
print("N =",len(nu))
def unpack(th,n,fixp):
    if fixp is None and PSEP: p,th=np.array(th[0:n]),th[n:]
    elif fixp is None: p,th=th[0],th[1:]
    else: p=fixp
    logF=th[0:n]; lognu=np.cumsum(th[n:2*n]); a=th[2*n:3*n]; b=th[3*n:4*n]
    return p,10**logF,10**lognu,a,b
def model(th,types,nu,t,fixp):
    n=len(types); p,F,nup,a,b=unpack(th,n,fixp); tr=t/TREF
    pp=np.broadcast_to(p,(n,))
    return sum(K[ty](nu,F[i]*tr**a[i],nup[i]*tr**b[i],pp[i]) for i,ty in enumerate(types))
def bnds(n,fixp):
    lo=[-3]*n+[np.log10(0.3)]+[0]*(n-1)+[-10]*n+[-5]*n
    hi=[3]*n+[np.log10(500)]+[3]*(n-1)+[10]*n+[0]*n
    if fixp is None: lo=[1.5]*(n if PSEP else 1)+lo; hi=[5]*(n if PSEP else 1)+hi
    return np.array(lo),np.array(hi)
def fit(types,fixp,nstart=120,seed=0):
    rng=np.random.default_rng(seed); n=len(types); lo,hi=bnds(n,fixp); best=None
    for _ in range(nstart):
        lognu=np.sort(rng.uniform(np.log10(2),np.log10(200),n))
        th=np.r_[rng.uniform(-0.5,1,n),lognu[0],np.diff(lognu),rng.uniform(-1,3,n),rng.uniform(-2,0,n)]
        if fixp is None: th=np.r_[rng.uniform(2,3.5,n if PSEP else 1),th]
        th=np.clip(th,lo+1e-6,hi-1e-6)
        r=least_squares(lambda x:(model(x,types,nu,t,fixp)-f)/e,th,bounds=(lo,hi))
        if best is None or r.cost<best.cost: best=r
    return best
for fixp in [None, 3.0]:
    for types in ["SS","SF","FS","FF"]:
        r=fit(types,fixp); n=2; p,F,nup,a,b=unpack(r.x,n,fixp)
        k=len(r.x); res=(model(r.x,types,nu,t,fixp)-f)/e
        print(f"p={'free' if fixp is None else fixp} {types}: chi2={2*r.cost:.1f}/{len(nu)-k}  p={np.round(p,2)} F600={np.round(F,2)} nu600={np.round(nup,1)} a={np.round(a,2)} b={np.round(b,2)}")
    worst=np.argsort(-np.abs(res))[:4]
print(w.assign(res=res).iloc[np.argsort(-np.abs(res))[:6]].to_string())
