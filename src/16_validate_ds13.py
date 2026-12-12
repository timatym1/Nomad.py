#!/usr/bin/env python3
"""Submission QA checks for DS-13. Run from any working directory."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sub=ROOT/'submission'; data=ROOT/'data'; feat=ROOT/'reports/features_temporal'
forecast=pd.read_csv(sub/'forecast.csv')
test=pd.read_csv(data/'test_pairs.csv')
manifest=json.loads((feat/'feature_manifest.json').read_text(encoding='utf-8'))
diag=json.loads((sub/'forecast_diagnostics_ds13.json').read_text(encoding='utf-8'))
assert forecast.columns.tolist()==['outlet_id','sku_id','units_per_month']
assert len(forecast)==4000==len(test)
assert forecast[['outlet_id','sku_id']].equals(test[['outlet_id','sku_id']])
assert not forecast.duplicated(['outlet_id','sku_id']).any()
assert np.isfinite(forecast.units_per_month).all()
assert (forecast.units_per_month>=0).all()
assert manifest['validation_target_used_in_features'] is False
assert diag['validation_target_used_in_features'] is False
assert diag['final_weights']=={'ds12_base':0.75,'hurdle':0.25}
for name in ['catboost_rmse_final.cbm','catboost_mae_final.cbm','catboost_hurdle_classifier_final.cbm','catboost_positive_demand_final.cbm','forecast_ds12_backup.csv']:
    p=sub/name
    assert p.exists() and p.stat().st_size>0, f'Missing/empty artifact: {p}'
backup=pd.read_csv(sub/'forecast_ds12_backup.csv')
assert len(backup)==4000 and backup[['outlet_id','sku_id']].equals(test[['outlet_id','sku_id']])
print('PASS: schema, 4,000 rows, pair order, uniqueness, finite/nonnegative predictions, leakage flags, model artifacts and DS-12 rollback.')
print('Forecast range:',float(forecast.units_per_month.min()),'to',float(forecast.units_per_month.max()))
