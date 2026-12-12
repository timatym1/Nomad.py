#!/usr/bin/env python3
"""Cross-fitted calibration and residual/segment diagnostics for final model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor, Ridge
from catboost import CatBoostRegressor, CatBoostClassifier

ROOT=Path(__file__).resolve().parents[1]
FEAT=ROOT/'reports/features_temporal'; OUT=ROOT/'reports/final_research'; OUT.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(FEAT/'validation_features.csv')
manifest=json.loads((FEAT/'feature_manifest.json').read_text(encoding='utf-8'))
y=df.units_per_month.to_numpy(float)
oof=pd.read_csv(ROOT/'reports/ds13/cross_fitted_hurdle_oof.csv')
df=df.merge(oof[['outlet_id','sku_id','cross_fitted_blend_prediction']],on=['outlet_id','sku_id'],validate='one_to_one')
p=df.cross_fitted_blend_prediction.to_numpy(float)
groups=df.outlet_id.astype(str).to_numpy(); splits=list(GroupKFold(5).split(df,y,groups))
fold_id=np.full(len(df),-1,int)
for f,(_,vi) in enumerate(splits): fold_id[vi]=f

def metrics(a,q):
 a=np.asarray(a,float); q=np.clip(np.asarray(q,float),0,None)
 return {'log_mae':float(np.mean(np.abs(np.log1p(q)-np.log1p(a)))),
         'wape':float(np.abs(q-a).sum()/max(np.abs(a).sum(),1e-12)),
         'within_30pct':float(np.mean(np.abs(q-a)<=.3*np.maximum(a,1e-8))),
         'mean_prediction':float(q.mean())}

# Each calibrator is trained on four folds and applied only to the held-out fold.
calibrators={k:np.zeros(len(df)) for k in ['isotonic_log','ridge_log','huber_log','group_ridge_log']}
for f in range(5):
 fit=fold_id!=f; hold=fold_id==f
 x=np.log1p(p[fit]).reshape(-1,1); z=np.log1p(y[fit]); xv=np.log1p(p[hold]).reshape(-1,1)
 iso=IsotonicRegression(out_of_bounds='clip').fit(x.ravel(),z)
 calibrators['isotonic_log'][hold]=np.expm1(iso.predict(xv.ravel())).clip(0,None)
 for name,model in [('ridge_log',Ridge(alpha=10.0)),('huber_log',HuberRegressor(epsilon=1.35,alpha=.05,max_iter=500))]:
  model.fit(x,z); calibrators[name][hold]=np.expm1(model.predict(xv)).clip(0,None)
 # Group-specific ridge, shrunk to global ridge for sparse group support.
 glob=Ridge(alpha=10.0).fit(x,z)
 train_group=df.loc[fit,'group'].fillna('__MISSING__').astype(str).to_numpy()
 valid_group=df.loc[hold,'group'].fillna('__MISSING__').astype(str).to_numpy()
 group_pred=np.expm1(glob.predict(xv)).clip(0,None)
 for g in np.unique(valid_group):
  m=train_group==g; v=valid_group==g
  if m.sum()>=100:
   gm=Ridge(alpha=15.0).fit(x[m],z[m])
   local=np.expm1(gm.predict(xv[v])).clip(0,None)
   group_pred[v]=.65*local+.35*group_pred[v]
 calibrators['group_ridge_log'][hold]=group_pred

rows=[{'model':'DS13 incumbent',**metrics(y,p)}]
for name,q in calibrators.items(): rows.append({'model':name,**metrics(y,q)})
pd.DataFrame(rows).to_csv(OUT/'cross_fitted_calibration_comparison.csv',index=False)

# Error segmentation; WAPE is omitted where target sum is zero.
seg_rows=[]
for col in ['group','type','is_key_account','is_new_outlet_90d','pair_has_positive_history']:
 if col not in df: continue
 vals=df[col].fillna('__MISSING__').astype(str)
 for value,idx in vals.groupby(vals).groups.items():
  ix=np.asarray(list(idx),int); m=metrics(y[ix],p[ix])
  seg_rows.append({'segment':col,'value':value,'n':len(ix),'target_mean':float(y[ix].mean()),
                   'prediction_mean':float(p[ix].mean()),'zero_rate':float((y[ix]==0).mean()),**m})
pd.DataFrame(seg_rows).to_csv(OUT/'segment_error_analysis.csv',index=False)

# Target band report with meaningful zero-target diagnostics.
bins=pd.cut(y,[-1e-9,0,5,15,50,10000],labels=['zero','(0,5]','(5,15]','(15,50]','50+'])
band_rows=[]
for band,idx in pd.Series(np.arange(len(df))).groupby(bins,observed=True):
 ix=np.asarray(list(idx),int); m=metrics(y[ix],p[ix])
 band_rows.append({'target_band':str(band),'n':len(ix),'target_mean':float(y[ix].mean()),'prediction_mean':float(p[ix].mean()),
                   'log_mae':m['log_mae'],'within_30pct':m['within_30pct'],
                   'wape': (float(np.abs(p[ix]-y[ix]).sum()/y[ix].sum()) if y[ix].sum()>0 else np.nan)})
pd.DataFrame(band_rows).to_csv(OUT/'target_band_error_analysis.csv',index=False)

# Feature importance from final fitted DS-13 models.
manifest=json.loads((FEAT/'feature_manifest.json').read_text(encoding='utf-8'))
features=manifest['feature_columns']; cats=manifest['categorical_columns']; nums=[c for c in features if c not in cats]
X=df[features].copy()
for c in cats: X[c]=X[c].fillna('__MISSING__').astype(str)
for c in nums:
 X[c]=pd.to_numeric(X[c],errors='coerce'); X[c]=X[c].fillna(X[c].median() if X[c].notna().any() else 0)
importance_rows=[]
for name,file in [('rmse','catboost_rmse_final.cbm'),('mae','catboost_mae_final.cbm'),('positive_regressor','catboost_positive_demand_final.cbm'),('positive_classifier','catboost_hurdle_classifier_final.cbm')]:
 model=CatBoostClassifier() if 'classifier' in name else CatBoostRegressor()
 model.load_model(ROOT/'submission'/file)
 imp=model.get_feature_importance()
 for feat,val in zip(features,imp): importance_rows.append({'model':name,'feature':feat,'importance':float(val)})
imp=pd.DataFrame(importance_rows)
imp.to_csv(OUT/'feature_importance_all_models.csv',index=False)
imp.groupby('feature',as_index=False).importance.mean().sort_values('importance',ascending=False).head(30).to_csv(OUT/'top30_feature_importance.csv',index=False)

print('Calibration comparison:')
print(pd.DataFrame(rows).to_string(index=False))
print('\nTarget bands:')
print(pd.DataFrame(band_rows).to_string(index=False))
print('\nTop segments by Log-MAE:')
print(pd.DataFrame(seg_rows).sort_values('log_mae',ascending=False).head(15).to_string(index=False))
print('\nTop features:')
print(imp.groupby('feature',as_index=False).importance.mean().sort_values('importance',ascending=False).head(15).to_string(index=False))
