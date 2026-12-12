#!/usr/bin/env python3
"""DS-13 advanced demand experiments with leakage-safe outlet-group OOF evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = ROOT / 'reports/features_temporal'
OPT_DIR = ROOT / 'reports/optimization'
OUT_DIR = ROOT / 'reports/ds13'
OUT_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(FEATURE_DIR / 'validation_features.csv')
manifest = json.loads((FEATURE_DIR / 'feature_manifest.json').read_text(encoding='utf-8'))
features = manifest['feature_columns']
cats = manifest['categorical_columns']
nums = [c for c in features if c not in cats]
y = train['units_per_month'].to_numpy(dtype=float)
groups = train['outlet_id'].astype(str).to_numpy()
splits = list(GroupKFold(n_splits=5).split(train, y, groups))
base = pd.read_csv(OPT_DIR / 'oof_cross_fitted_blend.csv')
base = train[['outlet_id','sku_id','units_per_month']].merge(base, on=['outlet_id','sku_id'], validate='one_to_one')
base_pred = base['prediction'].to_numpy(float)

def metrics(actual, pred):
    pred = np.clip(np.asarray(pred, float), 0, None)
    actual = np.asarray(actual, float)
    return {
        'log_mae': float(np.mean(np.abs(np.log1p(pred)-np.log1p(actual)))),
        'wape': float(np.abs(pred-actual).sum()/max(actual.sum(), 1e-12)),
        'within_30pct': float(np.mean(np.abs(pred-actual) <= 0.30*np.maximum(actual, 1e-8))),
        'prediction_mean': float(pred.mean()),
    }

def prep(train_idx, valid_idx):
    a = train.iloc[train_idx][features].copy()
    b = train.iloc[valid_idx][features].copy()
    for frame in (a,b):
        for c in cats: frame[c] = frame[c].fillna('__MISSING__').astype(str)
        for c in nums: frame[c] = pd.to_numeric(frame[c], errors='coerce')
    med = a[nums].median().fillna(0.0)
    a[nums] = a[nums].fillna(med)
    b[nums] = b[nums].fillna(med)
    return a,b

pred_hurdle = np.zeros(len(train), dtype=float)
pred_raw = np.zeros(len(train), dtype=float)
fold_rows=[]
for fold,(tr_idx,va_idx) in enumerate(splits, start=1):
    Xtr,Xva = prep(tr_idx,va_idx)
    ytr = y[tr_idx]
    # Hurdle: probability of any demand, then conditional positive volume.
    clf = CatBoostClassifier(iterations=180, depth=5, learning_rate=.035,
        loss_function='Logloss', eval_metric='AUC', l2_leaf_reg=7,
        random_seed=42+fold, verbose=False, allow_writing_files=False, thread_count=-1,
        auto_class_weights='Balanced')
    clf.fit(Xtr, (ytr>0).astype(int), cat_features=cats, verbose=False)
    p_positive = clf.predict_proba(Xva)[:,1]
    pos_idx = np.flatnonzero(ytr>0)
    reg = CatBoostRegressor(iterations=240, depth=6, learning_rate=.035,
        loss_function='RMSE', l2_leaf_reg=5, random_seed=42+fold,
        verbose=False, allow_writing_files=False, thread_count=-1)
    reg.fit(Xtr.iloc[pos_idx], np.log1p(ytr[pos_idx]), cat_features=cats, verbose=False)
    conditional = np.expm1(reg.predict(Xva)).clip(0,None)
    pred_hurdle[va_idx] = p_positive * conditional
    # Raw-scale RMSE is a focused test of the heavy-tail / WAPE trade-off.
    raw_model = CatBoostRegressor(iterations=240, depth=6, learning_rate=.035,
        loss_function='RMSE', l2_leaf_reg=8, random_seed=142+fold,
        verbose=False, allow_writing_files=False, thread_count=-1)
    raw_model.fit(Xtr, ytr, cat_features=cats, verbose=False)
    pred_raw[va_idx] = raw_model.predict(Xva).clip(0,None)
    fold_rows.append({'fold':fold,'train_rows':len(tr_idx),'valid_rows':len(va_idx),
        'train_zero_rate':float((ytr==0).mean()),'valid_zero_rate':float((y[va_idx]==0).mean()),
        **{f'hurdle_{k}':v for k,v in metrics(y[va_idx],pred_hurdle[va_idx]).items()},
        **{f'raw_{k}':v for k,v in metrics(y[va_idx],pred_raw[va_idx]).items()}})
    print(f'Fold {fold}/5 complete', flush=True)

candidates = {'DS12_incumbent':base_pred,'DS13_hurdle':pred_hurdle,'DS13_raw_RMSE':pred_raw}
summary=[]
for name,p in candidates.items(): summary.append({'model':name,**metrics(y,p)})
# Blend grids are diagnostic only: OOF data is not a separate untouched test set.
blend_rows=[]
for name,p in [('hurdle',pred_hurdle),('raw_rmse',pred_raw)]:
    for w in np.linspace(0,1,21):
        q=(1-w)*base_pred+w*p
        blend_rows.append({'candidate':name,'candidate_weight':float(w),**metrics(y,q)})

pd.DataFrame(fold_rows).to_csv(OUT_DIR/'fold_metrics.csv',index=False)
pd.DataFrame(summary).to_csv(OUT_DIR/'oof_summary.csv',index=False)
pd.DataFrame(blend_rows).to_csv(OUT_DIR/'blend_diagnostics.csv',index=False)
oof=pd.DataFrame({'outlet_id':train.outlet_id,'sku_id':train.sku_id,'actual':y,
    'ds12_prediction':base_pred,'hurdle_prediction':pred_hurdle,'raw_rmse_prediction':pred_raw})
oof.to_csv(OUT_DIR/'oof_predictions.csv',index=False)
# Detailed target bands expose where the incumbent loses accuracy.
bands=pd.cut(y,[-1e-9,0,5,15,50,10000],labels=['zero','(0,5]','(5,15]','(15,50]','50+'])
seg=[]
for band,idx in pd.Series(np.arange(len(y))).groupby(bands,observed=True):
    ix=idx.to_numpy(int)
    for name,p in candidates.items(): seg.append({'target_band':str(band),'n':len(ix),'model':name,**metrics(y[ix],p[ix])})
pd.DataFrame(seg).to_csv(OUT_DIR/'target_band_metrics.csv',index=False)

report = ['# DS-13 — Advanced demand modeling experiments','',
'## Protocol','',
'- 5-fold GroupKFold grouped by `outlet_id`; validation rows from an outlet never appear in that fold training set.',
'- Numeric imputation medians are fitted on each training fold only.',
'- Hurdle model: balanced CatBoost classifier for `target > 0`, multiplied by a positive-only log-target CatBoost regressor.',
'- Raw-RMSE model: CatBoost RMSE trained directly on the original non-negative target to test sensitivity to the heavy tail.',
'- DS-12 cross-fitted OOF predictions are the incumbent comparator.',
'- Blend weights below are exploratory diagnostics on OOF rows, not an unbiased final performance estimate.','',
'## Overall OOF metrics','',
'| Model | Log-MAE ↓ | WAPE ↓ | Within ±30% ↑ | Mean prediction |','|---|---:|---:|---:|---:|']
for r in summary: report.append(f"| {r['model']} | {r['log_mae']:.6f} | {r['wape']:.4%} | {r['within_30pct']:.2%} | {r['prediction_mean']:.3f} |")
report += ['', '## Interpretation','',
'No candidate is promoted solely because it wins one metric. The zero class is rare (only 54/2,000 labels), so hurdle probabilities are inherently difficult to estimate; segment results must be interpreted with sample counts. The raw-scale RMSE experiment tests the heavy-tail trade-off but may sacrifice log accuracy. The blend grid is exploratory and requires nested/cross-fitted weight selection before adoption.','',
'## Target-band diagnostics','',
'See `target_band_metrics.csv` for each model by target band; see `fold_metrics.csv` for fold-level stability.','',
'## Reproduction','',
'```bash','python src/14_ds13_advanced_models.py','```','']
(OUT_DIR/'DS13_report.md').write_text('\n'.join(report),encoding='utf-8')
print(pd.DataFrame(summary).to_string(index=False))
print('Wrote', OUT_DIR)

# Strict cross-fitted blend-weight selection: each held-out fold's weight is
# selected using only the other four folds' OOF predictions.
fold_id=np.full(len(train),-1,dtype=int)
for f,(_,va) in enumerate(splits): fold_id[va]=f
crossfit_rows=[]
for candidate_name,candidate_pred in [('hurdle',pred_hurdle),('raw_rmse',pred_raw)]:
    crossfit_pred=np.zeros(len(train),dtype=float)
    selected=[]
    for f in range(5):
        fit_mask=fold_id!=f; hold_mask=fold_id==f
        best=None
        for w in np.linspace(0,1,21):
            fit_pred=(1-w)*base_pred[fit_mask]+w*candidate_pred[fit_mask]
            m=metrics(y[fit_mask],fit_pred)
            # Normalize the three objectives to the incumbent's training-fold scale.
            incumbent=metrics(y[fit_mask],base_pred[fit_mask])
            score=(m['log_mae']/max(incumbent['log_mae'],1e-9)
                   +m['wape']/max(incumbent['wape'],1e-9)
                   +(1-m['within_30pct'])/max(1-incumbent['within_30pct'],1e-9))/3
            if best is None or score<best[0]: best=(score,float(w))
        w=best[1]
        crossfit_pred[hold_mask]=(1-w)*base_pred[hold_mask]+w*candidate_pred[hold_mask]
        selected.append(w)
        crossfit_rows.append({'candidate':candidate_name,'fold':f+1,'candidate_weight':w,'selection_score':best[0],
            **{f'holdout_{k}':v for k,v in metrics(y[hold_mask],crossfit_pred[hold_mask]).items()}})
    overall=metrics(y,crossfit_pred)
    pd.DataFrame([{'candidate':candidate_name,'weights':','.join(map(str,selected)),**overall}]).to_csv(
        OUT_DIR/f'cross_fitted_{candidate_name}_summary.csv',index=False)
    pd.DataFrame({'outlet_id':train.outlet_id,'sku_id':train.sku_id,'actual':y,
        'ds12_prediction':base_pred,'cross_fitted_blend_prediction':crossfit_pred}).to_csv(
        OUT_DIR/f'cross_fitted_{candidate_name}_oof.csv',index=False)
pd.DataFrame(crossfit_rows).to_csv(OUT_DIR/'cross_fitted_blend_folds.csv',index=False)

# Append strictly cross-fitted blend outcomes to the report.
extra=[]
for candidate_name in ['hurdle','raw_rmse']:
    rr=pd.read_csv(OUT_DIR/f'cross_fitted_{candidate_name}_summary.csv').iloc[0]
    extra.append(f"| DS12 + {candidate_name} (cross-fitted weights {rr['weights']}) | {rr['log_mae']:.6f} | {rr['wape']:.4%} | {rr['within_30pct']:.2%} | {rr['prediction_mean']:.3f} |")
with (OUT_DIR/'DS13_report.md').open('a',encoding='utf-8') as f:
    f.write('\n### Cross-fitted blend checks\n\n| Model | Log-MAE ↓ | WAPE ↓ | Within ±30% ↑ | Mean prediction |\n|---|---:|---:|---:|---:|\n')
    f.write('\n'.join(extra)+'\n\nWeights are selected on the other four folds and applied only to the held-out fold. This is the adoption-grade comparison; the standalone candidates and exploratory grid above are diagnostic.\n')
print('\nCross-fitted blends:')
for name in ['hurdle','raw_rmse']:
    print(pd.read_csv(OUT_DIR/f'cross_fitted_{name}_summary.csv').to_string(index=False))
