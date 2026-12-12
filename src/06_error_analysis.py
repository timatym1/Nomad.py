#!/usr/bin/env python3
"""DS-06: grouped holdout error analysis and controlled CatBoost tuning."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
from catboost import CatBoostRegressor

SEED = 42

def metrics(y, p):
    y=np.asarray(y,dtype=float); p=np.clip(np.asarray(p,dtype=float),0,None)
    return {
        'n': int(len(y)),
        'log_mae': float(np.mean(np.abs(np.log1p(p)-np.log1p(y)))),
        'wape': float(np.abs(y-p).sum()/max(y.sum(),1e-9)),
        'mae_units': float(mean_absolute_error(y,p)),
        'within_30pct': float((np.abs(y-p)<=0.30*np.maximum(y,1)).mean()),
        'mean_actual': float(np.mean(y)), 'mean_prediction': float(np.mean(p)),
        'sum_actual': float(np.sum(y)), 'sum_prediction': float(np.sum(p)),
    }

def prep(df, cols, cats, medians=None):
    X=df[cols].copy()
    for c in cats: X[c]=X[c].fillna('__MISSING__').astype(str)
    nums=[c for c in cols if c not in cats]
    for c in nums: X[c]=pd.to_numeric(X[c],errors='coerce')
    if medians is None: medians=X[nums].median()
    X[nums]=X[nums].fillna(medians)
    return X, medians

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--features',default='reports/features')
    ap.add_argument('--out',default='reports/error_analysis')
    ap.add_argument('--iterations',type=int,default=1400)
    args=ap.parse_args(); fd=Path(args.features); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    val=pd.read_csv(fd/'validation_features.csv')
    manifest=json.loads((fd/'feature_manifest.json').read_text(encoding='utf-8'))
    cols=manifest['feature_columns']; cats=manifest['categorical_columns']; target='units_per_month'
    tr_i,ho_i=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=SEED).split(val,groups=val.outlet_id))
    tr=val.iloc[tr_i].copy(); ho=val.iloc[ho_i].copy()
    assert set(tr.outlet_id).isdisjoint(set(ho.outlet_id))
    Xtr,med=prep(tr,cols,cats); Xho,_=prep(ho,cols,cats,med)
    ytr=tr[target].to_numpy(float); yho=ho[target].to_numpy(float)
    configs=[('depth4',4,0.04,5.0),('depth6',6,0.035,5.0),('depth8',8,0.025,7.0)]
    tuned=[]; models={}
    for name,depth,lr,l2 in configs:
        model=CatBoostRegressor(iterations=args.iterations,depth=depth,learning_rate=lr,loss_function='MAE',eval_metric='MAE',random_seed=SEED,l2_leaf_reg=l2,verbose=False,allow_writing_files=False,thread_count=-1)
        model.fit(Xtr,np.log1p(ytr),cat_features=cats,eval_set=(Xho,np.log1p(yho)),early_stopping_rounds=120,verbose=False)
        pred=np.expm1(model.predict(Xho)).clip(0,None)
        tuned.append({'model':name,'depth':depth,'learning_rate':lr,'best_iteration':int(model.get_best_iteration()),**metrics(yho,pred)})
        models[name]=(model,pred)
    best= min(tuned,key=lambda z:z['log_mae']); best_name=best['model']; model,pred=models[best_name]
    scored=ho[['outlet_id','sku_id','group','type','is_key_account','is_new_outlet_90d',target]].copy()
    scored['prediction']=pred; scored['error']=scored.prediction-scored[target]
    scored['abs_error']=(scored.error).abs(); scored['log_abs_error']=(np.log1p(scored.prediction)-np.log1p(scored[target])).abs()
    scored['abs_pct_error']=scored.abs_error/np.maximum(scored[target],1)
    scored.to_csv(out/'holdout_predictions_and_errors.csv',index=False)
    # Group metrics with minimum sample count displayed, not silently discarded.
    def grouped(col):
        rows=[]
        for key,g in scored.groupby(col,dropna=False): rows.append({col:str(key),**metrics(g[target],g.prediction)})
        return pd.DataFrame(rows).sort_values('log_mae',ascending=False)
    grouped('group').to_csv(out/'errors_by_group.csv',index=False)
    grouped('sku_id').to_csv(out/'errors_by_sku.csv',index=False)
    grouped('type').to_csv(out/'errors_by_outlet_type.csv',index=False)
    # binary segment report
    seg=[]
    for name,mask in [('KA',scored.is_key_account.eq(1)),('Non-KA',scored.is_key_account.eq(0)),('New outlet <=90d',scored.is_new_outlet_90d.eq(1)),('Existing outlet',scored.is_new_outlet_90d.eq(0))]:
        g=scored[mask]
        if len(g): seg.append({'segment':name,**metrics(g[target],g.prediction)})
    pd.DataFrame(seg).to_csv(out/'errors_by_segment.csv',index=False)
    # feature importance from selected model
    fi=pd.DataFrame({'feature':cols,'importance':model.get_feature_importance()}).sort_values('importance',ascending=False)
    fi.to_csv(out/'feature_importance.csv',index=False)
    # worst rows
    scored.sort_values('log_abs_error',ascending=False).head(100).to_csv(out/'top_100_errors.csv',index=False)
    results={'seed':SEED,'split':'GroupShuffleSplit by outlet_id, 20% holdout','train_rows':len(tr),'holdout_rows':len(ho),'outlet_overlap':len(set(tr.outlet_id)&set(ho.outlet_id)),'tuning':tuned,'selected_model':best_name,'selected_metrics':metrics(yho,pred),'feature_importance_top20':fi.head(20).to_dict(orient='records'),'caveat':'Only 18 KA labels exist across all validation; segment metrics for KA are unstable. Hyperparameters are compared on one fixed holdout and require confirmation with grouped cross-validation.'}
    (out/'error_analysis.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    report=['# DS-06 — Error analysis and controlled model tuning','',f"- Train/holdout: **{len(tr)} / {len(ho)}** rows.",f"- Outlet overlap: **{results['outlet_overlap']}**.",f"- Selected configuration: **{best_name}**.",'','## Model comparison','', '| Model | Depth | Best iteration | Log-MAE | WAPE | Within ±30% |','|---|---:|---:|---:|---:|---:|']
    for r in tuned: report.append(f"| {r['model']} | {r['depth']} | {r['best_iteration']} | {r['log_mae']:.4f} | {r['wape']:.4f} | {r['within_30pct']:.3f} |")
    report += ['', '## Error-analysis files','- `errors_by_group.csv`: качество по товарным группам.','- `errors_by_sku.csv`: качество по каждому SKU.','- `errors_by_outlet_type.csv`: качество по формату точки.','- `errors_by_segment.csv`: KA / non-KA / новые точки.','- `feature_importance.csv`: важность признаков выбранной модели.','- `top_100_errors.csv`: 100 наиболее сложных прогнозов.','', '## Ограничения',results['caveat'],'','Важно: выбор конфигурации на одном holdout может подстроиться под него. Перед финальной фиксацией следует проверить результат на нескольких GroupKFold-разбиениях по outlet_id.']
    (out/'error_analysis_report.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False,indent=2))
    print(f'DS-06 complete: {out.resolve()}')
if __name__=='__main__': main()
