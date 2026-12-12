from pathlib import Path
import json, numpy as np, pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
ROOT=Path('.')

def prep(df,cols,cats,med=None):
 x=df[cols].copy()
 for c in cats:x[c]=x[c].fillna('__MISSING__').astype(str)
 nums=[c for c in cols if c not in cats]
 for c in nums:x[c]=pd.to_numeric(x[c],errors='coerce')
 if med is None:med=x[nums].median()
 x[nums]=x[nums].fillna(med)
 return x,med

def score(y,p):
 p=np.clip(p,0,None)
 return {'log_mae':float(np.mean(abs(np.log1p(p)-np.log1p(y)))), 'wape':float(abs(y-p).sum()/y.sum()), 'within_30pct':float((abs(y-p)<=.3*np.maximum(y,1)).mean()),'pred_mean':float(p.mean())}
base=pd.read_csv('reports/features/validation_features.csv')
temp=pd.read_csv('reports/features_temporal/validation_features.csv')
manifest0=json.load(open('reports/features/feature_manifest.json')); manifest1=json.load(open('reports/features_temporal/feature_manifest.json'))
splits=list(GroupKFold(5).split(base,base.units_per_month,base.outlet_id))
results=[]; preds={}
for nm,df,man in [('original',base,manifest0),('temporal',temp,manifest1)]:
 y=df.units_per_month.to_numpy(float); oof=np.zeros(len(df)); best=[]
 for fold,(ti,vi) in enumerate(splits,1):
  tr,va=df.iloc[ti],df.iloc[vi]; Xtr,med=prep(tr,man['feature_columns'],man['categorical_columns']); Xva,_=prep(va,man['feature_columns'],man['categorical_columns'],med)
  m=CatBoostRegressor(iterations=250,depth=6,learning_rate=.035,loss_function='RMSE',eval_metric='MAE',random_seed=42,l2_leaf_reg=5,verbose=False,allow_writing_files=False,thread_count=4)
  m.fit(Xtr,np.log1p(tr.units_per_month.to_numpy(float)),cat_features=man['categorical_columns'],eval_set=(Xva,np.log1p(va.units_per_month.to_numpy(float))),early_stopping_rounds=60,verbose=False)
  oof[vi]=np.expm1(m.predict(Xva)).clip(0,None); best.append(m.get_best_iteration())
  print(nm,fold,'best',m.get_best_iteration(),flush=True)
 met=score(y,oof); results.append({'features':nm,'feature_count':len(man['feature_columns']),'mean_best_iteration':float(np.mean(best)),**met})
 preds[nm]=oof
 pd.DataFrame({'outlet_id':df.outlet_id,'sku_id':df.sku_id,'group':df.group,'is_new_outlet_90d':df.is_new_outlet_90d,'actual':y,'prediction':oof}).to_csv(f'reports/model_improvement/oof_{nm}_logrmse.csv',index=False)
summary=pd.DataFrame(results); summary.to_csv('reports/model_improvement/fair_feature_comparison.csv',index=False)
print(summary.to_string(index=False))
# Segment metrics for temporal candidate.
df=temp; y=df.units_per_month.to_numpy(float); p=preds['temporal']; rows=[]
for seg,mask in [('all',np.ones(len(df),bool)),('new_outlets',df.is_new_outlet_90d.eq(1).to_numpy()),('existing_outlets',df.is_new_outlet_90d.eq(0).to_numpy()),('KA',df.is_key_account.eq(1).to_numpy()),('non_KA',df.is_key_account.eq(0).to_numpy())]:
 if mask.sum(): rows.append({'segment':seg,'n':int(mask.sum()),**score(y[mask],p[mask])})
pd.DataFrame(rows).to_csv('reports/model_improvement/temporal_segment_metrics.csv',index=False)
