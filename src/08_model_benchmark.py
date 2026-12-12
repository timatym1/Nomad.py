#!/usr/bin/env python3
"""DS-08: compare CatBoost, LightGBM, XGBoost and HistGradientBoosting on identical grouped folds."""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

def metrics(y,p):
 p=np.clip(np.asarray(p,float),0,None); y=np.asarray(y,float)
 return {'log_mae':float(np.mean(np.abs(np.log1p(p)-np.log1p(y)))), 'wape':float(np.abs(y-p).sum()/max(y.sum(),1e-9)), 'within_30pct':float((np.abs(y-p)<=.3*np.maximum(y,1)).mean()), 'prediction_mean':float(p.mean())}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--features',default='reports/features'); ap.add_argument('--out',default='reports/model_benchmark'); ap.add_argument('--folds',type=int,default=5); args=ap.parse_args()
 fd,out=Path(args.features),Path(args.out); out.mkdir(parents=True,exist_ok=True)
 df=pd.read_csv(fd/'validation_features.csv'); man=json.loads((fd/'feature_manifest.json').read_text()); cols=man['feature_columns']; cats=man['categorical_columns']; nums=[c for c in cols if c not in cats]; y=df.units_per_month.to_numpy(float); groups=df.outlet_id.to_numpy()
 models=['CatBoost','LightGBM','XGBoost','HistGradientBoosting']; oofs={m:np.full(len(df),np.nan) for m in models}; fold_rows=[]
 splitter=GroupKFold(n_splits=args.folds)
 for fold,(ti,vi) in enumerate(splitter.split(df,y,groups),1):
  tr,va=df.iloc[ti],df.iloc[vi]; Xtr=tr[cols].copy(); Xva=va[cols].copy()
  for c in cats: Xtr[c]=Xtr[c].fillna('__MISSING__').astype(str); Xva[c]=Xva[c].fillna('__MISSING__').astype(str)
  for c in nums: Xtr[c]=pd.to_numeric(Xtr[c],errors='coerce'); Xva[c]=pd.to_numeric(Xva[c],errors='coerce')
  med=Xtr[nums].median(); Xtr[nums]=Xtr[nums].fillna(med); Xva[nums]=Xva[nums].fillna(med)
  yt=np.log1p(tr.units_per_month.to_numpy(float)); yv=va.units_per_month.to_numpy(float)
  # CatBoost
  cb=CatBoostRegressor(iterations=450,depth=6,learning_rate=.035,loss_function='MAE',eval_metric='MAE',random_seed=42,l2_leaf_reg=5,verbose=False,allow_writing_files=False,thread_count=-1)
  cb.fit(Xtr,yt,cat_features=cats,eval_set=(Xva,np.log1p(yv)),early_stopping_rounds=120,verbose=False)
  preds={'CatBoost':np.expm1(cb.predict(Xva)).clip(0,None)}
  # LightGBM: categorical columns encoded consistently within fold.
  Xt_l=Xtr.copy(); Xv_l=Xva.copy()
  for c in cats:
   vals=pd.Index(pd.concat([Xt_l[c],Xv_l[c]]).astype(str).unique()); Xt_l[c]=pd.Categorical(Xt_l[c],categories=vals).codes; Xv_l[c]=pd.Categorical(Xv_l[c],categories=vals).codes
  lg=LGBMRegressor(n_estimators=350,learning_rate=.035,num_leaves=15,max_depth=-1,min_child_samples=20,reg_lambda=5,random_state=42,verbosity=-1,n_jobs=-1)
  lg.fit(Xt_l,yt); preds['LightGBM']=np.expm1(lg.predict(Xv_l)).clip(0,None)
  # One-hot models, fit encoder on training fold only; unknown categories ignored.
  pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cats),('num','passthrough',nums)],remainder='drop')
  Ztr=pre.fit_transform(Xtr); Zva=pre.transform(Xva)
  xg=XGBRegressor(n_estimators=300,max_depth=4,learning_rate=.035,subsample=.85,colsample_bytree=.85,min_child_weight=5,reg_lambda=8,objective='reg:absoluteerror',random_state=42,n_jobs=-1,verbosity=0)
  xg.fit(Ztr,yt); preds['XGBoost']=np.expm1(xg.predict(Zva)).clip(0,None)
  hg=HistGradientBoostingRegressor(max_iter=220,learning_rate=.05,max_leaf_nodes=15,l2_regularization=5,random_state=42)
  hg.fit(Ztr,yt); preds['HistGradientBoosting']=np.expm1(hg.predict(Zva)).clip(0,None)
  for name,p in preds.items():
   oofs[name][vi]=p; fold_rows.append({'fold':fold,'model':name,'n':len(vi),**metrics(yv,p)})
  print(f'fold {fold}/{args.folds} complete')
 summary=[]
 for name,p in oofs.items():
  if np.isnan(p).any(): raise RuntimeError(f'missing OOF predictions: {name}')
  summary.append({'model':name,**metrics(y,p)})
 result=pd.DataFrame(summary).sort_values('log_mae'); pd.DataFrame(fold_rows).to_csv(out/'fold_model_metrics.csv',index=False); result.to_csv(out/'benchmark_summary.csv',index=False)
 pred_df=df[['outlet_id','sku_id','group','type','is_key_account','is_new_outlet_90d','units_per_month']].copy()
 for name,p in oofs.items(): pred_df[name+'_oof']=p
 pred_df.to_csv(out/'oof_predictions_all_models.csv',index=False)
 report=['# DS-08 — Model Benchmark','',f'- GroupKFold: {args.folds} folds grouped by outlet_id','- Target: log1p(units_per_month)','- Same validation rows and folds for every algorithm.','','## Overall OOF metrics','',result.to_markdown(index=False),'','## Decision','',f"Best by Log-MAE: **{result.iloc[0]['model']}**. Treat this as a model-selection result on the available validation set, not a guarantee of hidden-test performance.",'']
 (out/'benchmark_report.md').write_text('\n'.join(report),encoding='utf-8')
 print(result.to_string(index=False))
if __name__=='__main__': main()
