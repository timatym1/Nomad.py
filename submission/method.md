# Integrated METRIX solution

## Forecast and optimizer scores
The same DS-13 CatBoost blend produces the official 4,000-row forecast and the full 120,000-row outlet × SKU scoring matrix. The optimizer uses the full-matrix scores for category assignment and new-placement ranking. The official test forecast must match the corresponding full-matrix rows exactly within numerical tolerance.

## Categories
For each SKU, non-key-account outlets are ranked by DS-13 predicted shipment volume and divided into four balanced potential bands P1–P4. Key accounts receive a separate KA category.

## New-placement recommendations
Candidates exclude all outlet-SKU pairs with shipment history and every validation pair. Each recommendation belongs to the outlet's assigned representative, respects the 15-new-placement cap, and passes two-month min_pack feasibility using the exported two-decimal quantity.

## Current and do_not_sell
Current status requires at least two active shipment months and a latest active month less than three months before the historical cutoff. do_not_sell requires at least two active months and a gap of at least three months.

## Validation and limitations
The baseline benchmark is evaluated with outlet-grouped folds; DS-13 model metrics are reported separately. The target is distributor shipment volume, not retail sell-out. Inventory, stock-outs, promotions and actual margin are not available. Revenue estimates use catalogue price and should not be read as guaranteed profit.
