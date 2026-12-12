#!/usr/bin/env python3
"""DS-12 final forecast: cross-fitted 60/40 CatBoost RMSE/MAE blend."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
ROOT=Path(__file__).resolve().parents[1]
FEAT=ROOT/'reports/features_temporal'; DATA=ROOT/'data'; OUT=ROOT/'submission'; OUT.mkdir(exist_ok=True)
train=pd.read_csv(FEAT/'validation_features.csv')
test=pd.read_csv(FEAT/'test_features.csv').sort_values('pair_row_id').reset_index(drop=True)
test_pairs=pd.read_csv(DATA/'test_pairs.csv').reset_index(drop=True)
manifest=json.loads((FEAT/'feature_manifest.json').read_text())
cols=manifest['feature_columns']; cats=manifest['categorical_columns']; nums=[c for c in cols if c not in cats]
assert len(train)==2000 and len(test)==4000
assert test[['outlet_id','sku_id']].equals(test_pairs[['outlet_id','sku_id']])
assert not manifest.get('validation_target_used_in_features',True)
Xtr=train[cols].copy(); Xte=test[cols].copy()
for x in (Xtr,Xte):
    for c in cats: x[c]=x[c].fillna('__MISSING__').astype(str)
    for c in nums: x[c]=pd.to_numeric(x[c],errors='coerce')
med=Xtr[nums].median().fillna(0.0)
Xtr[nums]=Xtr[nums].fillna(med); Xte[nums]=Xte[nums].fillna(med)
y=train.units_per_month.to_numpy(float)
models=[]; preds=[]
for name,loss,iters in [('rmse', 'RMSE',240),('mae','MAE',245)]:
    m=CatBoostRegressor(iterations=iters,depth=6,learning_rate=.035,loss_function=loss,
        eval_metric='MAE',random_seed=42,l2_leaf_reg=5,verbose=False,
        allow_writing_files=False,thread_count=-1)
    m.fit(Xtr,np.log1p(y),cat_features=cats,verbose=False)
    p=np.expm1(m.predict(Xte)).clip(0,None)
    if not np.isfinite(p).all(): raise ValueError(f'{name} produced invalid predictions')
    m.save_model(str(OUT/f'catboost_{name}_final.cbm'))
    preds.append(p); models.append({'name':name,'iterations':iters,'loss':loss})
# 0.60/0.40 is the median of five fold-specific training-only selected weights.
blend=.60*preds[0]+.40*preds[1]
forecast=test[['outlet_id','sku_id']].copy(); forecast['units_per_month']=blend
path=OUT/'forecast.csv'; forecast.to_csv(path,index=False,float_format='%.8f')
check=pd.read_csv(path)
assert len(check)==4000 and not check.duplicated(['outlet_id','sku_id']).any()
assert check[['outlet_id','sku_id']].equals(test_pairs[['outlet_id','sku_id']])
assert np.isfinite(check.units_per_month).all() and (check.units_per_month>=0).all()
summary={'stage':'DS-12 final cross-fitted blend','models':models,'blend_weights':{'rmse':.60,'mae':.40},
 'training_rows':len(train),'test_rows':len(test),'feature_count':len(cols),'categorical_features':len(cats),
 'prediction_summary':{'min':float(check.units_per_month.min()),'median':float(check.units_per_month.median()),
 'mean':float(check.units_per_month.mean()),'p95':float(check.units_per_month.quantile(.95)),
 'max':float(check.units_per_month.max())},'test_order_matches_source':True,
 'validation_target_used_in_features':False}
(OUT/'forecast_diagnostics_ds12.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
