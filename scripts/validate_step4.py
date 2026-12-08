import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
"""Step-4 Monte-Carlo checks: bootstrap coverage, individual session curves, per-subject lines."""
import time, warnings, numpy as np, pandas as pd
warnings.simplefilter("ignore")
from pns_glm.synthetic import Truth, simulate
from pns_glm.models import ModelSpec, fit_axis
from pns_glm.lines import axis_lines, subject_lines
from pns_glm.subject_curves import fit_all_sessions
tr=Truth()   # dG_min 30, SR_min 250 -> G50(tau)=30+250*tau
# --- A: bootstrap coverage, population GLM
cov={'dG_min':[], 'SR_min':[], 'g50_at_0.3':[]}; widths=[]
t0=time.time(); R=30
for seed in range(R):
    d=simulate(25, taus_us=(120,250,370,500), truth=tr, seed=seed)
    f=fit_axis(d, ModelSpec(), 'X')
    r=axis_lines(d,f,n_boot=150,seed=seed)
    p=r['params']; c=r['curve']; 
    cov['dG_min'].append(p['dG_min_boot_lo']<=30<=p['dG_min_boot_hi'])
    cov['SR_min'].append(p['SR_min_boot_lo']<=250<=p['SR_min_boot_hi'])
    row=c.iloc[(c.tau_ms-0.3).abs().argmin()]
    cov['g50_at_0.3'].append(row.boot_lo<=30+250*row.tau_ms<=row.boot_hi)
print('A bootstrap coverage (30 reps x 150 boot, 25 subj):',{k:round(np.mean(v),2) for k,v in cov.items()}, f'{time.time()-t0:.0f}s')
# --- B: individual session curves
rows=[]
for seed in range(20):
    d=simulate(10, taus_us=(120,250,370,500), truth=Truth(sigma_u=0.0), seed=100+seed)
    t=fit_all_sessions(d); t['true']=30+250*t.tau_ms; rows.append(t)
t=pd.concat(rows)
print('B per-session statuses:',t.status.value_counts().to_dict())
ok=t[t.status.isin(['ok'])]
print('  ok sessions:',len(ok),'bias',round((ok.G50-ok.true).mean(),2),'rmse',round(np.sqrt(((ok.G50-ok.true)**2).mean()),2),
      'CI coverage',round(((ok.G50_lo<=ok.true)&(ok.true<=ok.G50_hi)).mean(),2))
sp=t[t.status=='separated']
print('  separated sessions:',len(sp),'true inside bracket',round(((sp.bracket_lo<=sp.true)&(sp.true<=sp.bracket_hi)).mean(),2),
      'CI cov',round(((sp.G50_lo.fillna(-1e9)<=sp.true)&(sp.true<=sp.G50_hi.fillna(1e9))).mean(),2),'rmse',round(np.sqrt(((sp.G50-sp.true)**2).mean()),2))
# --- C: mixed model subject lines
d=simulate(30, taus_us=(120,250,370,500), truth=Truth(sigma_u=0.8), seed=5)
spec=ModelSpec(random_intercept=True); f=fit_axis(d,spec,'X')
c,p=subject_lines(d,f)
print('C methods:',p.method.value_counts().to_dict(), 'sigma_hat',round(f.sigma,2))
m=p[p.method=='mixed'].set_index('subject'); s=p[p.method=='separate'].set_index('subject')
u=d.groupby('subject').true_u.first()
true_dg=30-u/0.15   # intercept of subject line: G50(0) = dG_min - u/steepness
print('  corr(dG_min mixed, truth)=',round(np.corrcoef(m.dG_min_mTm,true_dg[m.index])[0,1],3),
      ' corr(separate, truth)=',round(np.corrcoef(s.dG_min_mTm.fillna(s.dG_min_mTm.mean()),true_dg[s.index])[0,1],3),
      ' rmse mixed',round(np.sqrt(((m.dG_min_mTm-true_dg[m.index])**2).mean()),1),'rmse separate',round(np.sqrt(((s.dG_min_mTm-true_dg[s.index])**2).mean()),1))
