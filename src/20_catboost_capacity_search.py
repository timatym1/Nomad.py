#!/usr/bin/env python3
"""Small predeclared CatBoost capacity search on identical grouped folds."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
ROOT=Path(__file__).resolve().parents[1]; FEAT=ROOT/'reports/features_temporal'; OUT=ROOT/'reports/final_research'; OUT.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(FEAT/'validation_features.csv'); man=json.load(open(FEAT/'feature_manifest.json'))
cols=man['feature_columns']; cats=man['categorical_columns']; nums=[c for c in cols if c not in cats]
y=df.units_per_month.to_numpy(float); groups=df.outlet_id.astype(str).to_numpy(); splits=list(GroupKFold(5).split(df,y,groups))
oof=pd.read_csv(ROOT/'reports/ds13/cross_fitted_hurdle_oof.csv')
base=df[['outlet_id','sku_id']].merge(oof[['outlet_id','sku_id','cross_fitted_blend_prediction']],on=['outlet_id','sku_id'],validate='one_to_one').cross_fitted_blend_prediction.to_numpy(float)
def met(a,p):
 p=np.clip(p,0,None); return {'log_mae':np.abs(np.log1p(p)-np.log1p(a)).mean(),'wape':np.abs(p-a).sum()/a.sum(),'within_30pct':(np.abs(p-a)<=.3*np.maximum(a,1e-8)).mean(),'mean_prediction':p.mean()}
configs={'depth5_iter250':(5,250,5),'depth7_iter250':(7,250,7),'depth6_iter350':(6,350,5)}
preds={k:np.zeros(len(df)) for k in configs}; folds=[]
for fold,(ti,vi) in enumerate(splits,1):
 a=df.iloc[ti][cols].copy(); b=df.iloc[vi][cols].copy()
 for c in cats: a[c]=a[c].fillna('__MISSING__').astype(str); b[c]=b[c].fillna('__MISSING__').astype(str)
 for c in nums: a[c]=pd.to_numeric(a[c],errors='coerce'); b[c]=pd.to_numeric(b[c],errors='coerce')
 med=a[nums].median().fillna(0); a[nums]=a[nums].fillna(med); b[nums]=b[nums].fillna(med)
 for name,(depth,iters,l2) in configs.items():
  model=CatBoostRegressor(iterations=iters,depth=depth,learning_rate=.035,loss_function='RMSE',l2_leaf_reg=l2,random_seed=900+fold,verbose=False,allow_writing_files=False,thread_count=-1)
  model.fit(a,np.log1p(y[ti]),cat_features=cats,verbose=False)
  preds[name][vi]=np.expm1(model.predict(b)).clip(0,None)
  folds.append({'fold':fold,'model':name,**met(y[vi],preds[name][vi])})
 print(f'fold {fold}/5',flush=True)
# cross-fitted blend weights selected on 4 folds, tested on heldout fold
fid=np.full(len(df),-1)
for f,(_,vi) in enumerate(splits):fid[vi]=f
summary=[]
for name,p in preds.items():
 cp=np.zeros(len(df)); ws=[]
 for f in range(5):
  fit=fid!=f; hold=fid==f; best=None
  bm=met(y[fit],base[fit])
  for w in np.linspace(0,1,21):
   q=(1-w)*base[fit]+w*p[fit]; m=met(y[fit],q)
   s=m['log_mae']/bm['log_mae']+m['wape']/bm['wape']+(1-m['within_30pct'])/(1-bm['within_30pct'])
   if best is None or s<best[0]:best=(s,float(w))
  ws.append(best[1]); cp[hold]=(1-best[1])*base[hold]+best[1]*p[hold]
 summary.append({'model':name,'weights':','.join(f'{w:.2f}' for w in ws),**met(y,cp)})
 pd.DataFrame({'outlet_id':df.outlet_id,'sku_id':df.sku_id,'actual':y,'prediction':p,'blend_prediction':cp}).to_csv(OUT/f'{name}_oof.csv',index=False)
pd.DataFrame(folds).to_csv(OUT/'catboost_capacity_fold_metrics.csv',index=False)
pd.DataFrame(summary).to_csv(OUT/'catboost_capacity_summary.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False))
