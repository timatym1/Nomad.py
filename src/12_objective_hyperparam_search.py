#!/usr/bin/env python3
"""DS-12: leakage-safe CatBoost objective and hyperparameter search."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports'/'optimization'
OUT.mkdir(parents=True,exist_ok=True)

def score(y,p):
    y=np.asarray(y,float); p=np.maximum(np.asarray(p,float),0)
    return {'log_mae':np.mean(np.abs(np.log1p(p)-np.log1p(y))),
            'wape':np.abs(y-p).sum()/max(y.sum(),1e-12),
            'within_30pct':np.mean(np.abs(y-p)<=.3*np.maximum(y,1)),
            'mae_units':np.mean(np.abs(y-p)), 'pred_mean':p.mean()}

def prepare(df,cols,cats,med=None):
    X=df[cols].copy()
    for c in cats: X[c]=X[c].fillna('__MISSING__').astype(str)
    nums=[c for c in cols if c not in cats]
    for c in nums: X[c]=pd.to_numeric(X[c],errors='coerce')
    if med is None: med=X[nums].median()
    X[nums]=X[nums].fillna(med)
    return X,med

val=pd.read_csv(ROOT/'reports/features_temporal/validation_features.csv')
manifest=json.loads((ROOT/'reports/features_temporal/feature_manifest.json').read_text())
cols=manifest['feature_columns']; cats=manifest['categorical_columns']
y=val.units_per_month.to_numpy(float)
splits=list(GroupKFold(5).split(val,y,val.outlet_id))
# Small, predeclared search. All candidates see identical outlet-grouped folds.
configs=[
 ('rmse_d6_250', 'RMSE',6,5,0.035,250),
 ('mae_d6_250',  'MAE', 6,5,0.035,250),
]
rows=[]; oof_all={}
for name,loss,depth,l2,lr,iters in configs:
    oof=np.full(len(val),np.nan); foldrows=[]; bests=[]
    for fold,(ti,vi) in enumerate(splits,1):
        tr,va=val.iloc[ti],val.iloc[vi]
        Xtr,med=prepare(tr,cols,cats); Xva,_=prepare(va,cols,cats,med)
        m=CatBoostRegressor(iterations=iters,depth=depth,learning_rate=lr,
            loss_function=loss,eval_metric='MAE',random_seed=42,l2_leaf_reg=l2,
            random_strength=1,verbose=False,allow_writing_files=False,thread_count=4)
        m.fit(Xtr,np.log1p(tr.units_per_month.to_numpy(float)),cat_features=cats,
              eval_set=(Xva,np.log1p(va.units_per_month.to_numpy(float))),
              early_stopping_rounds=70,verbose=False)
        p=np.expm1(m.predict(Xva)).clip(0,None); oof[vi]=p
        b=int(m.get_best_iteration()); bests.append(b)
        foldrows.append({'config':name,'fold':fold,'best_iteration':b,**score(va.units_per_month,p)})
        print(name,'fold',fold,'best',b,flush=True)
    met=score(y,oof); rows.append({'config':name,'loss':loss,'depth':depth,'l2':l2,'learning_rate':lr,'mean_best_iteration':np.mean(bests),**met})
    oof_all[name]=oof
    pd.DataFrame({'outlet_id':val.outlet_id,'sku_id':val.sku_id,'actual':y,'prediction':oof}).to_csv(OUT/f'oof_{name}.csv',index=False)
    pd.DataFrame(foldrows).to_csv(OUT/f'folds_{name}.csv',index=False)
summary=pd.DataFrame(rows).sort_values(['log_mae','wape'],ascending=[True,True])
summary.to_csv(OUT/'search_summary.csv',index=False)
# Conservative selection: a candidate must beat the incumbent in all three primary metrics.
incumbent={'log_mae':0.563688,'wape':0.610024,'within_30pct':0.307}
summary['beats_ds11_all_metrics']=(summary.log_mae<incumbent['log_mae'])&(summary.wape<incumbent['wape'])&(summary.within_30pct>incumbent['within_30pct'])
summary.to_csv(OUT/'search_summary.csv',index=False)
report=['# DS-12 — Objective and hyperparameter search','',
        'All candidates were evaluated on identical GroupKFold(5) splits grouped by outlet_id. Imputation medians were fitted inside each training fold. Target was log1p(units_per_month).', '',
        '## Results','',summary.to_markdown(index=False),'',
        '## Selection rule','A candidate is eligible only if it improves Log-MAE, WAPE and within-30% simultaneously against DS-11. Otherwise retain DS-11 temporal CatBoost.','',
        f"Eligible candidates: {int(summary.beats_ds11_all_metrics.sum())} / {len(summary)}."]
(OUT/'optimization_report.md').write_text('\n'.join(report),encoding='utf-8')
print('\nSUMMARY\n',summary.to_string(index=False))
