# DS-12 — Cross-fitted CatBoost ensemble optimization

## Objective
Improve the three primary validation metrics simultaneously without selecting a blend weight on the same rows used to report its score.

## Candidate experiments
- DS-11 temporal CatBoost with RMSE on `log1p(target)` (99 features): incumbent.
- CatBoost with MAE on `log1p(target)` (same 99 features and identical GroupKFold folds): alternative error profile.
- CatBoost RMSE depth 5/6 and shortened-iteration candidates were also screened. They did not beat the incumbent on all three primary metrics.

## Cross-fitted weight selection
For each of five GroupKFold splits grouped by `outlet_id`, a blend weight was selected using only the other four folds. The selected weight was then applied to the held-out fold. Fold weights for the RMSE model were 0.65, 0.60, 0.50, 0.60 and 0.50. The median weight (0.60) was used for the final refit.

## Out-of-fold results
| Model | Log-MAE ↓ | WAPE ↓ | Within ±30% ↑ |
|---|---:|---:|---:|
| DS-11 temporal CatBoost RMSE | 0.563688 | 61.0024% | 30.70% |
| CatBoost MAE candidate | 0.564484 | 61.3966% | 31.15% |
| Cross-fitted blend | **0.562002** | **60.9524%** | **31.10%** |

The cross-fitted blend improves all three metrics over DS-11. Changes are modest: Log-MAE improves by 0.001686, WAPE by 0.0500 percentage points, and within-30% by 0.40 percentage points. Do not describe this as a dramatic accuracy breakthrough.

## Final forecast
Two models were refitted on all 2,000 labelled pairs using the 99 temporal features:
- RMSE model: 240 iterations, depth 6, learning rate 0.035, L2=5.
- MAE model: 245 iterations, depth 6, learning rate 0.035, L2=5.
- Final blend: 60% RMSE + 40% MAE.

`submission/forecast.csv` contains 4,000 non-negative predictions in exactly the original `test_pairs.csv` order. No test labels were used. The final predictions are estimates of shipments into outlets, not observed sell-out.

## Remaining limitations
- Validation contains 2,000 pairs and only 18 key-account examples; KA-specific conclusions are uncertain.
- OOF cross-fitting reduces weight-selection optimism but does not guarantee hidden-test improvement.
- The target is shipment volume, which can reflect replenishment timing and inventory rather than consumer sell-out.
- Forecast accuracy cannot be guaranteed; preserve DS-11 forecast as a rollback candidate.

## Reproduction
From project root:
```bash
python src/12_objective_hyperparam_search.py
python src/13_final_blend_forecast.py
```
