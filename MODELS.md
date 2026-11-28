# Available models

Latest saved model per property and algorithm. Size = training compounds. Metrics: ensemble out-of-fold.

## Regression models

| Name | Task | Model | Transform | Size | R2 | RMSE | MAE | Spearman |
|---|---|---|---|---|---|---|---|---|
| Caco-2 Permeability Efflux | Regression | XGBoost | log10 | 2161 | 0.656 | 0.261 | 0.186 | 0.768 |
| HLM CLint | Regression | XGBoost | log10(x+1) | 3759 | 0.613 | 0.391 | 0.291 | 0.793 |
| LogD | Regression | XGBoost | None | 5039 | 0.880 | 0.412 | 0.292 | 0.938 |
| MPPB | Regression | XGBoost | logit (percent 0-100) | 1302 | 0.694 | 0.869 | 0.640 | 0.830 |

## Classification models

| Name | Task | Model | Transform | Size | ROC AUC | PR AUC | Accuracy | Balanced Acc | MCC | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| KSOL | Classification | XGBoost | None | 5128 | 0.925 | 0.927 | 0.848 | 0.847 | 0.696 | 0.858 |
| Toxicity Value | Classification | Consensus | None | 1013 | 0.757 | 0.768 | 0.690 | 0.690 | 0.380 | 0.681 |
| Toxicity Value | Classification | Gaussian Process | None | 1013 | 0.754 | 0.763 | 0.693 | 0.693 | 0.387 | 0.676 |
| Toxicity Value | Classification | XGBoost | None | 1013 | 0.754 | 0.763 | 0.690 | 0.690 | 0.380 | 0.685 |
