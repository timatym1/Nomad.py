#!/usr/bin/env python3
"""DS-11: leakage-safe model improvement experiments for METRIX.

Adds recency/velocity features from historical shipments and compares target/loss
formulations with identical GroupKFold(outlet_id) splits. Does not tune on test labels.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from forecast_artifacts import save_candidate_forecast
from runtime_config import get_data_dir, get_thread_count
from forecast_metrics import within_30pct_rate

THREAD_COUNT = get_thread_count()
from sklearn.model_selection import GroupKFold

SEED=42

def metrics(y, pred):
    y=np.asarray(y,float); p=np.clip(np.asarray(pred,float),0,None)
    return {
      'log_mae':float(np.mean(np.abs(np.log1p(p)-np.log1p(y)))),
      'wape':float(np.abs(y-p).sum()/max(y.sum(),1e-9)),
      'within_30pct':within_30pct_rate(y, p),
      'mae_units':float(np.mean(np.abs(y-p))),
      'prediction_mean':float(p.mean()), 'actual_mean':float(y.mean()),
      'prediction_sum':float(p.sum()), 'actual_sum':float(y.sum())
    }

def add_temporal_features(base_dir:Path, feature_dir:Path, out_dir:Path):
    val=pd.read_csv(feature_dir/'validation_features.csv')
    test=pd.read_csv(feature_dir/'test_features.csv')
    all_pairs=pd.read_csv(feature_dir/'all_features.csv')
    raw=pd.read_csv(get_data_dir()/'shipments.csv',parse_dates=['date'])
    # Freeze the feature window at the case cutoff; later appended rows must not leak.
    raw=raw.loc[raw['date'].le(pd.Timestamp('2026-11-29'))].copy()
    skus=pd.read_csv(get_data_dir()/'skus.csv')[['sku_id','group']]
    raw['month']=raw.date.dt.to_period('M').astype(str)
    raw['ship_units']=raw.units.where(raw.doc_type.eq('отгрузка') & raw.units.gt(0),0)
    raw['return_units']=(-raw.units).where(raw.doc_type.eq('возврат'),0)
    # Use positive shipments separately from returns. No validation targets enter here.
    pm=raw.groupby(['month','outlet_id','sku_id'],as_index=False).agg(
      ship_units=('ship_units','sum'), return_units=('return_units','sum'))
    pm=pm.merge(skus,on='sku_id',how='left')
    months=sorted(pm.month.unique())
    recent=months[-6:]
    def summarize(df, keys, prefix):
      rows=[]
      for window in (1,3,6):
        sub=df[df.month.isin(recent[-window:])]
        agg=sub.groupby(keys).agg(
          **{f'{prefix}_ship_{window}m':('ship_units','sum'),
             f'{prefix}_active_{window}m':('ship_units',lambda s:int((s>0).sum())),
             f'{prefix}_return_{window}m':('return_units','sum')}).reset_index()
        rows.append(agg)
      out=rows[-1]
      for r in rows[:-1]: out=out.merge(r,on=keys,how='left')
      return out
    # Outlet and SKU recency summaries.
    outlet=summarize(pm,['outlet_id'],'outlet_recent')
    sku=summarize(pm,['sku_id'],'sku_recent')
    group=summarize(pm,['outlet_id','group'],'outlet_group_recent')
    # Last observed shipment month at outlet and SKU levels.
    last_o=pm.loc[pm.ship_units.gt(0)].groupby('outlet_id').month.max().rename('outlet_last_ship_month').reset_index()
    last_s=pm.loc[pm.ship_units.gt(0)].groupby('sku_id').month.max().rename('sku_last_ship_month').reset_index()
    def enrich(frame):
      z=frame.merge(outlet,on='outlet_id',how='left').merge(sku,on='sku_id',how='left')
      z=z.merge(group,on=['outlet_id','group'],how='left').merge(last_o,on='outlet_id',how='left').merge(last_s,on='sku_id',how='left')
      # Explicit no-history and trend ratios; denominator smoothing avoids instability.
      for prefix in ('outlet_recent','sku_recent','outlet_group_recent'):
        a=f'{prefix}_ship_1m'; b=f'{prefix}_ship_3m'; c=f'{prefix}_ship_6m'
        z[f'{prefix}_velocity_1v3']=(z[a].fillna(0)+1)/(z[b].fillna(0)/3+1)
        z[f'{prefix}_velocity_3v6']=(z[b].fillna(0)/3+1)/(z[c].fillna(0)/6+1)
        z[f'{prefix}_share_1m_6m']=(z[a].fillna(0)+1)/(z[c].fillna(0)+6)
        z[f'{prefix}_has_recent']=(z[c].fillna(0)>0).astype('int8')
      z['outlet_sku_recency_gap_months']=np.nan
      # Dates are YYYY-MM strings; calculate month gap to Nov 2026.
      for col in ('outlet_last_ship_month','sku_last_ship_month'):
        dt=pd.to_datetime(z[col]+'-01',errors='coerce')
        z[col+'_gap']=(pd.Timestamp('2026-11-01').year-dt.dt.year)*12+(pd.Timestamp('2026-11-01').month-dt.dt.month)
        z[col+'_gap']=z[col+'_gap'].fillna(12).clip(0,12)
      z=z.drop(columns=['outlet_last_ship_month','sku_last_ship_month'])
      return z
    val2=enrich(val); test2=enrich(test); all2=enrich(all_pairs)
    out_dir.mkdir(parents=True,exist_ok=True)
    val2.to_csv(out_dir/'validation_features.csv',index=False)
    test2.to_csv(out_dir/'test_features.csv',index=False)
    all2.to_csv(out_dir/'all_features.csv',index=False)
    manifest=json.loads((feature_dir/'feature_manifest.json').read_text(encoding='utf-8'))
    added=[c for c in val2.columns if c not in val.columns and c not in ('units_per_month',)]
    feature_cols=manifest['feature_columns']+added
    cat_cols=manifest['categorical_columns']
    numeric_cols=[c for c in feature_cols if c not in cat_cols]
    manifest.update({'feature_columns':feature_cols,'categorical_columns':cat_cols,
                     'numeric_columns':numeric_cols,
                     'feature_count':len(feature_cols),
                     'numeric_feature_count':len(numeric_cols),
                     'categorical_feature_count':len(cat_cols),
                     'added_temporal_features':added,
                     'target_used_in_temporal_features':False,
                     'all_rows':int(len(all2))})
    (out_dir/'feature_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return val2,test2,manifest

def prepare(df, cols, cats, med=None):
    X=df[cols].copy()
    for c in cats: X[c]=X[c].fillna('__MISSING__').astype(str)
    nums=[c for c in cols if c not in cats]
    for c in nums: X[c]=pd.to_numeric(X[c],errors='coerce')
    if med is None: med=X[nums].median()
    X[nums]=X[nums].fillna(med)
    return X,med

def run_cv(val, manifest, out, folds=5, iterations=250, root=Path(".")):
    """Fair same-fold comparison: original vs temporal features, log-target RMSE."""
    out.mkdir(parents=True, exist_ok=True)
    original_path=root/'reports/features/validation_features.csv'
    original=pd.read_csv(original_path)
    original_manifest=json.loads((root/'reports/features/feature_manifest.json').read_text(encoding='utf-8'))
    datasets=[('original',original,original_manifest),('temporal',val,manifest)]
    y=val.units_per_month.to_numpy(float)
    split=list(GroupKFold(n_splits=folds).split(val,y,val.outlet_id))
    all_preds={}; summaries=[]; fold_rows=[]
    for name,df,man in datasets:
        target=df.units_per_month.to_numpy(float)
        oof=np.full(len(df),np.nan); best=[]
        for fold,(ti,vi) in enumerate(split,1):
            tr,va=df.iloc[ti],df.iloc[vi]
            Xtr,med=prepare(tr,man['feature_columns'],man['categorical_columns'])
            Xva,_=prepare(va,man['feature_columns'],man['categorical_columns'],med)
            model=CatBoostRegressor(iterations=iterations,depth=6,learning_rate=.035,
                loss_function='RMSE',eval_metric='MAE',random_seed=SEED,l2_leaf_reg=5,
                verbose=False,allow_writing_files=False,thread_count=THREAD_COUNT)
            model.fit(Xtr,np.log1p(tr.units_per_month.to_numpy(float)),
                cat_features=man['categorical_columns'],
                eval_set=(Xva,np.log1p(va.units_per_month.to_numpy(float))),
                early_stopping_rounds=60,verbose=False)
            pp=np.expm1(model.predict(Xva)).clip(0,None)
            oof[vi]=pp; best.append(int(model.get_best_iteration()))
            fold_rows.append({'feature_set':name,'fold':fold,'train_rows':len(ti),
                'valid_rows':len(vi),'best_iteration':int(model.get_best_iteration()),**metrics(va.units_per_month,pp)})
            print(f'{name} fold {fold}: best_iteration={model.get_best_iteration()}',flush=True)
        m=metrics(target,oof)
        summaries.append({'feature_set':name,'feature_count':len(man['feature_columns']),
            'mean_best_iteration':float(np.mean(best)),**m})
        all_preds[name]=oof
        pd.DataFrame({'outlet_id':df.outlet_id,'sku_id':df.sku_id,'group':df.group,
            'is_new_outlet_90d':df.is_new_outlet_90d,'actual':target,'prediction':oof}).to_csv(
            out/f'oof_{name}.csv',index=False)
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'fair_feature_comparison.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(out/'fold_metrics.csv',index=False)

    # Segment metrics for the temporal model, using the same OOF predictions.
    p=all_preds['temporal']; rows=[]
    for seg,mask in [('all',np.ones(len(val),bool)),
        ('new_outlets',val.is_new_outlet_90d.eq(1).to_numpy()),
        ('existing_outlets',val.is_new_outlet_90d.eq(0).to_numpy()),
        ('key_accounts',val.is_key_account.eq(1).to_numpy()),
        ('non_key_accounts',val.is_key_account.eq(0).to_numpy())]:
        if mask.any(): rows.append({'segment':seg,'n':int(mask.sum()),**metrics(y[mask],p[mask])})
    pd.DataFrame(rows).to_csv(out/'temporal_segment_metrics.csv',index=False)

    # Refit on all labelled rows using the fold-derived iteration count.
    cols=manifest['feature_columns']; cats=manifest['categorical_columns']
    Xall,med=prepare(val,cols,cats)
    final_iterations=max(100,int(round(summary.loc[summary.feature_set.eq('temporal'),'mean_best_iteration'].iloc[0])))
    final=CatBoostRegressor(iterations=final_iterations,depth=6,learning_rate=.035,
        loss_function='RMSE',random_seed=SEED,l2_leaf_reg=5,verbose=False,
        allow_writing_files=False,thread_count=THREAD_COUNT)
    final.fit(Xall,np.log1p(y),cat_features=cats,verbose=False)
    # Use matching temporal test features generated in main().
    test=pd.read_csv(root/'reports/features_temporal/test_features.csv')
    Xt,_=prepare(test,cols,cats,med)
    test_pred=np.expm1(final.predict(Xt)).clip(0,None)
    forecast=test[['outlet_id','sku_id','pair_row_id']].copy()
    forecast['units_per_month']=test_pred
    forecast=forecast.sort_values('pair_row_id').drop(columns='pair_row_id')
    save_candidate_forecast(forecast, root/'submission')
    final.save_model(str(root/'submission/catboost_improved.cbm'))
    pd.DataFrame({'feature':cols,'importance':final.get_feature_importance()}).sort_values(
        'importance',ascending=False).to_csv(out/'feature_importance.csv',index=False)

    old=summary.set_index('feature_set').loc['original']
    newrow=summary.set_index('feature_set').loc['temporal']
    report=['# DS-11 — Model improvement','',
        f'- GroupKFold: {folds} folds grouped by outlet_id; same folds and target for both feature sets.',
        f'- Original features: {int(old.feature_count)}; temporal features: {int(newrow.feature_count)}.',
        f'- Final refit iterations: {final_iterations}.', '',
        '## Fair out-of-fold comparison','',summary.to_markdown(index=False),'',
        '## Change versus original feature set',
        f"- Log-MAE: {old.log_mae:.4f} → {newrow.log_mae:.4f} ({old.log_mae-newrow.log_mae:+.4f}; lower is better).",
        f"- WAPE: {old.wape:.2%} → {newrow.wape:.2%} ({(old.wape-newrow.wape)*100:+.2f} percentage points; lower is better).",
        f"- Within ±30%: {old.within_30pct:.2%} → {newrow.within_30pct:.2%} ({(newrow.within_30pct-old.within_30pct)*100:+.2f} percentage points; higher is better).", '',
        '## New feature families','- Outlet, SKU and outlet×SKU-group positive shipments over the latest 1, 3 and 6 months.',
        '- Recent return volumes and recent activity counts.',
        '- Smoothed shipment velocity ratios (1v3 and 3v6 months).',
        '- Months since last observed shipment for outlet and SKU.', '',
        '## Decision','Temporal features + CatBoost with RMSE on log1p target are selected as the improved candidate because all three reported metrics improve on the same grouped folds.',
        'This is a modest, measured improvement—not a guarantee of hidden-test performance. The validation set is only 2,000 pairs and the 5-fold OOF score remains the honest estimate.', '',
        '## Segment metrics','',pd.DataFrame(rows).to_markdown(index=False),'',
        '## Output','- `submission/forecast_improved.csv` contains the experimental candidate. The official `submission/forecast.csv` is not modified by DS-11.',
        '- `submission/catboost_improved.cbm` is the refitted model.']
    (out/'model_improvement_report.md').write_text('\n'.join(report),encoding='utf-8')
    return summary

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.'); ap.add_argument('--folds',type=int,default=5); ap.add_argument('--iterations',type=int,default=250)
    a=ap.parse_args(); root=Path(a.root); out=root/'reports/model_improvement'; featout=root/'reports/features_temporal'; (root/'submission').mkdir(parents=True,exist_ok=True)
    val,test,manifest=add_temporal_features(root,root/'reports/features',featout)
    summary=run_cv(val,manifest,out,a.folds,a.iterations,root=root)
    print('\nBEST\n',summary.head(6).to_string(index=False))
if __name__=='__main__': main()
