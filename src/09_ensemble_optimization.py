#!/usr/bin/env python3
"""DS-09: leakage-aware OOF ensemble analysis and cross-fitted blend selection."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

MODELS = ['CatBoost', 'LightGBM', 'XGBoost', 'HistGradientBoosting']

def score(y, p):
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 0, None)
    return {
        'log_mae': float(np.mean(np.abs(np.log1p(p) - np.log1p(y)))),
        'wape': float(np.abs(y-p).sum() / max(float(y.sum()), 1e-9)),
        'within_30pct': float((np.abs(y-p) <= .3*np.maximum(y, 1)).mean()),
        'prediction_mean': float(p.mean()),
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',default='reports/model_benchmark/oof_predictions_all_models.csv'); ap.add_argument('--out',default='reports/ensemble'); ap.add_argument('--folds',type=int,default=5); ap.add_argument('--step',type=float,default=.05); args=ap.parse_args()
    src=Path(args.input); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(src); y=df.units_per_month.to_numpy(float); groups=df.outlet_id.to_numpy()
    cols={m:m+'_oof' for m in MODELS}
    for m,c in cols.items():
        if c not in df or df[c].isna().any(): raise ValueError(f'Missing/incomplete OOF column: {c}')
    # Recreate the exact deterministic GroupKFold assignment used in DS-08.
    fold_id=np.full(len(df),-1,int)
    for f,(_,vi) in enumerate(GroupKFold(n_splits=args.folds).split(df,y,groups),1): fold_id[vi]=f
    if (fold_id<0).any(): raise RuntimeError('Some rows did not receive a fold')
    pred={m:np.clip(df[cols[m]].to_numpy(float),0,None) for m in MODELS}
    corr=pd.DataFrame({m:pred[m] for m in MODELS}).corr(method='pearson')
    err_corr=pd.DataFrame({m:np.abs(np.log1p(pred[m])-np.log1p(y)) for m in MODELS}).corr(method='pearson')
    corr.to_csv(out/'prediction_correlation.csv'); err_corr.to_csv(out/'absolute_log_error_correlation.csv')
    rows=[]
    for m in MODELS: rows.append({'strategy':m,**score(y,pred[m])})
    grid=np.round(np.arange(0,1+args.step/2,args.step),4)
    pair_specs=[('CatBoost','LightGBM'),('CatBoost','XGBoost'),('CatBoost','HistGradientBoosting')]
    for a,b in pair_specs:
        for w in grid:
            p=w*pred[a]+(1-w)*pred[b]
            rows.append({'strategy':f'{a}_{w:.2f}+{b}_{1-w:.2f}',**score(y,p)})
    pd.DataFrame(rows).sort_values('log_mae').to_csv(out/'blend_grid_metrics.csv',index=False)
    # Cross-fitted tuning: choose weight on the other 4 folds, evaluate only on held-out fold.
    cf_rows=[]; cf_preds={f'{a}+{b}':np.full(len(df),np.nan) for a,b in pair_specs}; selected=[]
    for a,b in pair_specs:
        key=f'{a}+{b}'
        for f in range(1,args.folds+1):
            train=fold_id!=f; valid=fold_id==f
            candidates=[]
            for w in grid:
                p=w*pred[a][train]+(1-w)*pred[b][train]
                candidates.append((score(y[train],p)['log_mae'],float(w)))
            # Deterministic tie-break: prefer the simpler single CatBoost model when tied.
            best_loss,best_w=min(candidates,key=lambda z:(round(z[0],12),-z[1] if a=='CatBoost' else z[1]))
            pv=best_w*pred[a][valid]+(1-best_w)*pred[b][valid]
            cf_preds[key][valid]=pv
            met=score(y[valid],pv)
            cf_rows.append({'pair':key,'fold':f,'train_selected_weight_for_first':best_w,'train_log_mae':best_loss,'n_valid':int(valid.sum()),**met})
            selected.append({'pair':key,'fold':f,'weight_first':best_w})
    cross_summary=[]
    for key,p in cf_preds.items():
        if np.isnan(p).any(): raise RuntimeError(f'Incomplete cross-fitted predictions for {key}')
        cross_summary.append({'strategy':f'Cross-fitted tuned {key}',**score(y,p)})
    cross_summary.append({'strategy':'CatBoost reference',**score(y,pred['CatBoost'])})
    pd.DataFrame(cf_rows).to_csv(out/'cross_fitted_fold_metrics.csv',index=False)
    pd.DataFrame(selected).to_csv(out/'cross_fitted_weights.csv',index=False)
    pd.DataFrame(cross_summary).sort_values('log_mae').to_csv(out/'cross_fitted_summary.csv',index=False)
    # Segment diagnostics only; no segment-specific weights are fitted because subgroup sample sizes may be small.
    seg=[]
    for col in ['group','is_key_account','is_new_outlet_90d']:
        if col not in df: continue
        for value,idx in df.groupby(col,dropna=False).groups.items():
            ix=np.asarray(list(idx),int)
            if len(ix)<1: continue
            seg.append({'segment':col,'value':str(value),'n':len(ix),**score(y[ix],pred['CatBoost'][ix])})
    pd.DataFrame(seg).to_csv(out/'catboost_segment_metrics.csv',index=False)
    base=score(y,pred['CatBoost']); best=min(cross_summary,key=lambda r:r['log_mae'])
    report=['# DS-09 — Ensemble & Advanced Optimization','',f'- Source: `{src.as_posix()}`','- OOF predictions from DS-08; folds reconstructed with GroupKFold by `outlet_id`.','- Fixed blend grid is exploratory; cross-fitted weights are selected on 4 folds and evaluated on the held-out fold.','- Metric: mean absolute error on `log1p(units_per_month)`; predictions clipped at zero.','','## Prediction correlation','',corr.to_markdown(),'','## Absolute log-error correlation','',err_corr.to_markdown(),'','## Best cross-fitted results','',pd.DataFrame(cross_summary).sort_values('log_mae').to_markdown(index=False),'','## Segment diagnostics','', 'Segment metrics are descriptive only. No group/KA-specific model or weights are trained; subgroup sizes and stability do not justify extra parameters.','', '## Decision','']
    if best['strategy']=='CatBoost reference' or best['log_mae']>=base['log_mae']-1e-6:
        report += ['**Keep CatBoost as the production candidate.** No tested cross-fitted blend demonstrates a reliable Log-MAE improvement over the CatBoost reference.']
    else:
        report += [f"Best exploratory candidate: **{best['strategy']}**. It improves on CatBoost in cross-fitted OOF Log-MAE; retain CatBoost as fallback and verify on the final hidden test before deployment."]
    report += ['', '## Caution','', 'OOF blend selection is still model selection on the available validation set. The cross-fitted estimate reduces weight-selection leakage, but does not guarantee hidden-test performance. Fixed-grid scores must not be presented as an unbiased final estimate.','']
    (out/'ensemble_report.md').write_text('\n'.join(report),encoding='utf-8')
    print('BASE CATBOOST',base)
    print('\nCROSS-FITTED SUMMARY')
    print(pd.DataFrame(cross_summary).sort_values('log_mae').to_string(index=False))
    print('\nWEIGHTS')
    print(pd.DataFrame(selected).to_string(index=False))
    print('\nCORRELATION')
    print(corr.to_string())

if __name__=='__main__': main()
