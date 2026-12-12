#!/usr/bin/env python3
"""DS-13 final forecast: 75% DS-12 RMSE/MAE blend + 25% hurdle model."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from submission_contract import sha256_file

ROOT=Path(__file__).resolve().parents[1]
FEAT=ROOT/'reports/features_temporal'; DATA=ROOT/'data'; OUT=ROOT/'submission'; OUT.mkdir(exist_ok=True)
train=pd.read_csv(FEAT/'validation_features.csv')
test=pd.read_csv(FEAT/'test_features.csv').sort_values('pair_row_id').reset_index(drop=True)
test_pairs=pd.read_csv(DATA/'test_pairs.csv').reset_index(drop=True)
manifest=json.loads((FEAT/'feature_manifest.json').read_text(encoding='utf-8'))
cols=manifest['feature_columns']; cats=manifest['categorical_columns']; nums=[c for c in cols if c not in cats]
assert len(train)==2000 and len(test)==4000
assert test[['outlet_id','sku_id']].equals(test_pairs[['outlet_id','sku_id']])
assert not manifest.get('validation_target_used_in_features',True)
Xtr=train[cols].copy(); Xte=test[cols].copy()
for frame in (Xtr,Xte):
    for c in cats: frame[c]=frame[c].fillna('__MISSING__').astype(str)
    for c in nums: frame[c]=pd.to_numeric(frame[c],errors='coerce')
med=Xtr[nums].median().fillna(0.0)
Xtr[nums]=Xtr[nums].fillna(med); Xte[nums]=Xte[nums].fillna(med)
y=train.units_per_month.to_numpy(float)

# Incumbent DS-12 ensemble.
base_preds=[]; model_meta=[]
for name,loss,iters in [('rmse','RMSE',240),('mae','MAE',245)]:
    model=CatBoostRegressor(iterations=iters,depth=6,learning_rate=.035,loss_function=loss,
        eval_metric='MAE',random_seed=42,l2_leaf_reg=5,verbose=False,
        allow_writing_files=False,thread_count=-1)
    model.fit(Xtr,np.log1p(y),cat_features=cats,verbose=False)
    pred=np.expm1(model.predict(Xte)).clip(0,None)
    if not np.isfinite(pred).all(): raise ValueError(f'{name} produced invalid predictions')
    model.save_model(str(OUT/f'catboost_{name}_final.cbm'))
    base_preds.append(pred); model_meta.append({'name':name,'iterations':iters,'loss':loss})
base=.60*base_preds[0]+.40*base_preds[1]

# Hurdle component: P(demand > 0) * conditional positive demand.
clf=CatBoostClassifier(iterations=180,depth=5,learning_rate=.035,loss_function='Logloss',
    eval_metric='AUC',l2_leaf_reg=7,random_seed=42,verbose=False,
    allow_writing_files=False,thread_count=-1,auto_class_weights='Balanced')
clf.fit(Xtr,(y>0).astype(int),cat_features=cats,verbose=False)
positive=np.flatnonzero(y>0)
pos_reg=CatBoostRegressor(iterations=240,depth=6,learning_rate=.035,loss_function='RMSE',
    l2_leaf_reg=5,random_seed=43,verbose=False,allow_writing_files=False,thread_count=-1)
pos_reg.fit(Xtr.iloc[positive],np.log1p(y[positive]),cat_features=cats,verbose=False)
p_positive=clf.predict_proba(Xte)[:,1]
conditional=np.expm1(pos_reg.predict(Xte)).clip(0,None)
hurdle=p_positive*conditional

# 25% hurdle blend weight was selected independently for each held-out fold
# using only the other four folds; all five folds selected 0.25.
final=.75*base+.25*hurdle
forecast=test[['outlet_id','sku_id']].copy(); forecast['units_per_month']=final
path=OUT/'forecast.csv'
# Preserve DS-12 forecast for exact rollback.
old=OUT/'forecast.csv'
backup=OUT/'forecast_ds12_backup.csv'
if old.exists() and not backup.exists(): shutil.copy2(old,backup)
forecast.to_csv(path,index=False,float_format='%.8f')
check=pd.read_csv(path)
assert len(check)==4000 and not check.duplicated(['outlet_id','sku_id']).any()
assert check[['outlet_id','sku_id']].equals(test_pairs[['outlet_id','sku_id']])
assert np.isfinite(check.units_per_month).all() and (check.units_per_month>=0).all()
summary={'stage':'DS-13 final cross-fitted DS12+hurdle blend','base_model':'60% CatBoost log-RMSE + 40% CatBoost log-MAE',
 'hurdle_model':'P(target>0) * positive-only CatBoost log-RMSE','final_weights':{'ds12_base':.75,'hurdle':.25},
 'hurdle_classifier_iterations':180,'positive_regressor_iterations':240,
 'training_rows':len(train),'positive_training_rows':len(positive),'zero_training_rows':int((y==0).sum()),
 'test_rows':len(test),'feature_count':len(cols),'categorical_features':len(cats),
 'prediction_summary':{'min':float(check.units_per_month.min()),'median':float(check.units_per_month.median()),
 'mean':float(check.units_per_month.mean()),'p95':float(check.units_per_month.quantile(.95)),
 'max':float(check.units_per_month.max())},'test_order_matches_source':True,
 'validation_target_used_in_features':False,'rollback_file':backup.name}
# Save every model artifact before publishing diagnostics as the completed-run marker.
clf.save_model(str(OUT/'catboost_hurdle_classifier_final.cbm'))
pos_reg.save_model(str(OUT/'catboost_positive_demand_final.cbm'))
summary['forecast_sha256'] = sha256_file(path)
(OUT/'forecast_diagnostics_ds13.json').write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
)
print(json.dumps(summary,ensure_ascii=False,indent=2))
