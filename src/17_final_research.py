#!/usr/bin/env python3
"""Final model research: robust losses and temporal LightGBM under grouped OOF."""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / 'reports' / 'features_temporal'
OUT = ROOT / 'reports' / 'final_research'
OUT.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(FEAT / 'validation_features.csv')
test = pd.read_csv(FEAT / 'test_features.csv')
manifest = json.loads((FEAT / 'feature_manifest.json').read_text(encoding='utf-8'))
features = manifest['feature_columns']
cats = manifest['categorical_columns']
nums = [c for c in features if c not in cats]
y = train['units_per_month'].astype(float).to_numpy()
groups = train['outlet_id'].astype(str).to_numpy()
splits = list(GroupKFold(n_splits=5).split(train, y, groups))

inc = pd.read_csv(ROOT / 'reports' / 'ds13' / 'cross_fitted_hurdle_oof.csv')
inc = train[['outlet_id','sku_id','units_per_month']].merge(
    inc[['outlet_id','sku_id','cross_fitted_blend_prediction']],
    on=['outlet_id','sku_id'], how='left', validate='one_to_one')
incumbent = inc['cross_fitted_blend_prediction'].to_numpy(float)
assert np.isfinite(incumbent).all() and len(incumbent) == len(y)


def metrics(a, p):
    a = np.asarray(a, float); p = np.clip(np.asarray(p, float), 0, None)
    return {
        'log_mae': float(np.mean(np.abs(np.log1p(p)-np.log1p(a)))),
        'wape': float(np.abs(p-a).sum()/max(np.abs(a).sum(), 1e-12)),
        'within_30pct': float(np.mean(np.abs(p-a) <= .30*np.maximum(a, 1e-8))),
        'prediction_mean': float(p.mean()),
    }


def prep_cat(tr, va):
    a=tr[features].copy(); b=va[features].copy()
    for c in cats:
        a[c]=a[c].fillna('__MISSING__').astype(str)
        b[c]=b[c].fillna('__MISSING__').astype(str)
    for c in nums:
        a[c]=pd.to_numeric(a[c],errors='coerce')
        b[c]=pd.to_numeric(b[c],errors='coerce')
    med=a[nums].median().fillna(0)
    a[nums]=a[nums].fillna(med); b[nums]=b[nums].fillna(med)
    return a,b


def prep_lgb(tr, va):
    a=tr[features].copy(); b=va[features].copy()
    for c in nums:
        a[c]=pd.to_numeric(a[c],errors='coerce')
        b[c]=pd.to_numeric(b[c],errors='coerce')
        med=a[c].median()
        if pd.isna(med): med=0.0
        a[c]=a[c].fillna(med); b[c]=b[c].fillna(med)
    for c in cats:
        av=a[c].fillna('__MISSING__').astype(str)
        bv=b[c].fillna('__MISSING__').astype(str)
        levels=pd.Index(av.unique())
        a[c]=pd.Categorical(av,categories=levels)
        b[c]=pd.Categorical(bv,categories=levels)
    return a,b

# Candidates are intentionally compact. This is a final model-class/loss check,
# not an unbounded hyperparameter sweep on a small validation set.
candidates = {
    'catboost_huber_log': ('cat', {'iterations':260,'depth':6,'learning_rate':.035,'loss_function':'Huber:delta=1.0','l2_leaf_reg':5}),
    'catboost_quantile_log': ('cat', {'iterations':260,'depth':6,'learning_rate':.035,'loss_function':'Quantile:alpha=0.5','l2_leaf_reg':5}),
    'catboost_mae_log': ('cat', {'iterations':260,'depth':6,'learning_rate':.035,'loss_function':'MAE','l2_leaf_reg':5}),
    'lightgbm_l1_log': ('lgb', {'n_estimators':350,'learning_rate':.025,'num_leaves':15,'max_depth':-1,'min_child_samples':35,'subsample':.85,'colsample_bytree':.85,'reg_lambda':8,'objective':'regression_l1'}),
    'lightgbm_huber_log': ('lgb', {'n_estimators':350,'learning_rate':.025,'num_leaves':15,'max_depth':-1,'min_child_samples':35,'subsample':.85,'colsample_bytree':.85,'reg_lambda':8,'objective':'huber','alpha':.9}),
}

preds={k:np.zeros(len(train),float) for k in candidates}
fold_rows=[]
for fold,(ti,vi) in enumerate(splits,1):
    tr=train.iloc[ti]; va=train.iloc[vi]; yt=y[ti]
    for name,(kind,params) in candidates.items():
        if kind=='cat':
            Xtr,Xva=prep_cat(tr,va)
            model=CatBoostRegressor(**params, random_seed=700+fold, verbose=False,
                allow_writing_files=False, thread_count=-1)
            model.fit(Xtr,np.log1p(yt),cat_features=cats,verbose=False)
            pv=np.expm1(model.predict(Xva))
        else:
            Xtr,Xva=prep_lgb(tr,va)
            model=LGBMRegressor(**params, random_state=700+fold, n_jobs=-1, verbosity=-1)
            model.fit(Xtr,np.log1p(yt),categorical_feature=cats)
            pv=np.expm1(model.predict(Xva))
        preds[name][vi]=np.clip(pv,0,None)
        fold_rows.append({'fold':fold,'model':name,**metrics(y[vi],preds[name][vi])})
    print(f'Fold {fold}/5 completed',flush=True)

# Cross-fitted blend weights: choose on four folds, score only on the held-out fold.
fold_id=np.full(len(train),-1,int)
for f,(_,vi) in enumerate(splits): fold_id[vi]=f
blend_summary=[]; blend_fold_rows=[]; blend_oof={}
for name,p in preds.items():
    cp=np.zeros(len(y)); ws=[]
    for f in range(5):
        fit=fold_id!=f; hold=fold_id==f
        incumbent_fit=metrics(y[fit],incumbent[fit])
        best=None
        for w in np.linspace(0,1,21):
            candidate=(1-w)*incumbent[fit]+w*p[fit]
            m=metrics(y[fit],candidate)
            score=(m['log_mae']/max(incumbent_fit['log_mae'],1e-9)
                  +m['wape']/max(incumbent_fit['wape'],1e-9)
                  +(1-m['within_30pct'])/max(1-incumbent_fit['within_30pct'],1e-9))/3
            if best is None or score<best[0]: best=(score,float(w))
        w=best[1]; ws.append(w)
        cp[hold]=(1-w)*incumbent[hold]+w*p[hold]
        blend_fold_rows.append({'model':name,'fold':f+1,'candidate_weight':w,'selection_score':best[0],**{f'holdout_{k}':v for k,v in metrics(y[hold],cp[hold]).items()}})
    blend_oof[name]=cp
    blend_summary.append({'model':name,'weights':','.join(f'{w:.2f}' for w in ws),**metrics(y,cp)})

# Include incumbent and standalone model rows for transparent comparison.
summary=[{'model':'DS13_incumbent','weights':'baseline',**metrics(y,incumbent)}]
for name,p in preds.items(): summary.append({'model':name,'weights':'standalone',**metrics(y,p)})
summary.extend(blend_summary)
summary_df=pd.DataFrame(summary).sort_values(['log_mae','wape'],ascending=True)
summary_df.to_csv(OUT/'model_comparison.csv',index=False)
pd.DataFrame(fold_rows).to_csv(OUT/'candidate_fold_metrics.csv',index=False)
pd.DataFrame(blend_fold_rows).to_csv(OUT/'cross_fitted_blend_folds.csv',index=False)

# Best eligible cross-fitted blend: must improve all 3 primary metrics vs incumbent.
inc_m=metrics(y,incumbent)
eligible=[]
for row in blend_summary:
    if (row['log_mae'] < inc_m['log_mae'] and row['wape'] < inc_m['wape'] and row['within_30pct'] > inc_m['within_30pct']):
        eligible.append(row)
if eligible:
    winner=min(eligible,key=lambda r:(r['log_mae'],r['wape'],-r['within_30pct']))
    winner_name=winner['model']; winner_pred=blend_oof[winner_name]
    decision='promote'
else:
    winner_name='DS13_incumbent'; winner_pred=incumbent; winner=inc_m; decision='retain_ds13'

pd.DataFrame({'outlet_id':train.outlet_id,'sku_id':train.sku_id,'actual':y,
              'ds13_incumbent':incumbent,'selected_oof_prediction':winner_pred}).to_csv(OUT/'selected_oof_predictions.csv',index=False)

report=['# Final research — model selection and forecast','',
'## Objective','',
'Predict average monthly shipments (`units_per_month`) for Jan–Feb 2027 for all 4,000 test outlet-SKU pairs. The target is shipments into outlets, not consumer sell-out.','',
'## Evaluation protocol','',
'- Five-fold GroupKFold grouped by outlet_id; all candidates use identical folds.',
'- Fold-local numeric imputation; categorical vocabularies for LightGBM are fitted on training fold only.',
'- Candidate predictions are made out-of-fold.',
'- Blend weights are selected on four folds and applied to the fifth; no held-out fold labels are used for its blend weight.',
'- Promotion requires simultaneous improvement in Log-MAE, WAPE and Within ±30% over DS-13.','',
'## Model comparison','',
'| Model | Weight strategy | Log-MAE ↓ | WAPE ↓ | Within ±30% ↑ | Mean prediction |','|---|---|---:|---:|---:|---:|']
for _,r in summary_df.iterrows():
    report.append(f"| {r['model']} | {r['weights']} | {r['log_mae']:.6f} | {r['wape']:.4%} | {r['within_30pct']:.2%} | {r['prediction_mean']:.3f} |")
report += ['', '## Promotion decision','',
 f"Decision: **{decision}**.",
 f"Selected model: **{winner_name}**.",
 f"DS-13 incumbent: Log-MAE {inc_m['log_mae']:.6f}; WAPE {inc_m['wape']:.4%}; Within ±30% {inc_m['within_30pct']:.2%}.",
 f"Selected OOF: Log-MAE {metrics(y,winner_pred)['log_mae']:.6f}; WAPE {metrics(y,winner_pred)['wape']:.4%}; Within ±30% {metrics(y,winner_pred)['within_30pct']:.2%}.", '',
 'No candidate is promoted unless all three metrics improve under cross-fitted evaluation. OOF metrics are internal estimates, not hidden-test results.','']
(OUT/'FINAL_RESEARCH_REPORT.md').write_text('\n'.join(report),encoding='utf-8')
print('\n=== MODEL COMPARISON ===')
print(summary_df.to_string(index=False))
print('\n=== DECISION ===',decision,winner_name)
