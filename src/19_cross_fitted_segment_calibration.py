#!/usr/bin/env python3
"""Test segment-aware multipliers without using held-out fold labels."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'reports/features_temporal/validation_features.csv')
oof=pd.read_csv(ROOT/'reports/ds13/cross_fitted_hurdle_oof.csv')
df=df.merge(oof[['outlet_id','sku_id','cross_fitted_blend_prediction']],on=['outlet_id','sku_id'],validate='one_to_one')
y=df.units_per_month.to_numpy(float); p=df.cross_fitted_blend_prediction.to_numpy(float)
gkf=GroupKFold(5); splits=list(gkf.split(df,y,df.outlet_id.astype(str)))
fold_id=np.full(len(df),-1,int)
for i,(_,v) in enumerate(splits): fold_id[v]=i

def m(a,q):
 q=np.clip(q,0,None)
 return (np.mean(np.abs(np.log1p(q)-np.log1p(a))),np.abs(q-a).sum()/max(a.sum(),1e-12),np.mean(np.abs(q-a)<=.3*np.maximum(a,1e-8)))
def score(a,q,base):
 x=m(a,q); b=m(a,base)
 return x[0]/max(b[0],1e-9)+x[1]/max(b[1],1e-9)+(1-x[2])/max(1-b[2],1e-9)

results=[]
for segment in ['is_new_outlet_90d','group','type']:
 vals=df[segment].fillna('__MISSING__').astype(str).to_numpy()
 cross=np.zeros(len(df)); chosen=[]
 for f in range(5):
  fit=fold_id!=f; hold=fold_id==f
  base_score=score(y[fit],p[fit],p[fit])
  best=(base_score,None,None)
  # For new outlet flag, apply a single factor only to flagged rows.
  if segment=='is_new_outlet_90d':
   masks=[vals=='1']; names=['new_outlet']
  else:
   unique=pd.Series(vals[fit]).value_counts()
   names=[k for k,v in unique.items() if v>=100]
   masks=[vals==k for k in names]
  for name,mask in zip(names,masks):
   if (mask&fit).sum()<80: continue
   for factor in np.round(np.arange(.80,2.51,.05),2):
    q=p[fit].copy(); q[mask[fit]]*=factor
    s=score(y[fit],q,p[fit])
    if s<best[0]: best=(s,name,float(factor))
  _,name,factor=best
  q=p[hold].copy()
  if factor is not None:
   if segment=='is_new_outlet_90d': mask=vals[hold]=='1'
   else: mask=vals[hold]==name
   q[mask]*=factor
  cross[hold]=q
  chosen.append((name,factor))
  results.append({'segment':segment,'fold':f+1,'selected_value':name,'factor':factor if factor is not None else 1.0})
 mm=m(y,cross)
 results.append({'segment':segment,'fold':'OVERALL','selected_value':str(chosen),'factor':np.nan,'log_mae':mm[0],'wape':mm[1],'within_30pct':mm[2]})
 pd.DataFrame({'outlet_id':df.outlet_id,'sku_id':df.sku_id,'actual':y,'base':p,'calibrated':cross}).to_csv(ROOT/'reports/final_research'/f'segment_calibration_{segment}.csv',index=False)
summary=[]
for seg in ['is_new_outlet_90d','group','type']:
 f=pd.read_csv(ROOT/'reports/final_research'/f'segment_calibration_{seg}.csv')
 mm=m(f.actual.to_numpy(),f.calibrated.to_numpy())
 summary.append({'segment_strategy':seg,'log_mae':mm[0],'wape':mm[1],'within_30pct':mm[2],'mean_prediction':f.calibrated.mean()})
pd.DataFrame(results).to_csv(ROOT/'reports/final_research'/'segment_calibration_fold_choices.csv',index=False)
pd.DataFrame(summary).to_csv(ROOT/'reports/final_research'/'segment_calibration_summary.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False))
print(pd.DataFrame(results).to_string(index=False))
