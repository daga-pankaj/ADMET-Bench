# Model card: per-site Chemprop ensemble + enumerator (v1)

Exported 2026-10-08T21:09:02 from `site_chemprop` (3 ensemble members).

Training data: pKahub public experimental pKa (Phase 1 cleaned, cluster split); 24,032 training molecules. Blind benchmark sets removed from training. Training structures are not distributed with the model.

# pKa model comparison

All models scored on the same Phase 1 splits. Blind sets were removed from training (including near-duplicates). Uni-pKa was fine-tuned on DataWarrior/iBonD-type data that overlaps our internal splits, so its internal-test number is optimistic; the blind sets are the fair comparison.

Pairs per set: internal_test 3628, blind_all 525, SAMPL6 24, SAMPL7 20, SAMPL8 24, euroSAMPL1 35, Novartis 280, Manchester 142

## MAE (log units)

| model                                                             |   internal_test |   blind_all |   SAMPL6 |   SAMPL7 |   SAMPL8 |   euroSAMPL1 |   Novartis |   Manchester |
|:------------------------------------------------------------------|----------------:|------------:|---------:|---------:|---------:|-------------:|-----------:|-------------:|
| Uni-pKa free energies (B0, reference)                             |            0.75 |        0.64 |     0.54 |     0.75 |     0.53 |         0.43 |       0.67 |         0.64 |
| XGBoost (B2)                                                      |            1.01 |        1.1  |     0.84 |     2.19 |     0.86 |         0.74 |       1.24 |         0.86 |
| XGBoost tuned (B2)                                                |            0.95 |        1.08 |     0.82 |     1.92 |     0.87 |         0.72 |       1.23 |         0.81 |
| Per-site Chemprop x3 (B1, reference microstates)                  |            0.63 |        0.75 |     0.61 |     2.36 |     0.59 |         0.44 |       0.67 |         0.82 |
| Full predictor x3 (enumerator + B1 + thermodynamics, SMILES only) |            0.72 |        0.82 |     0.71 |     2.48 |     0.82 |         0.53 |       0.82 |         0.66 |

## RMSE (log units)

| model                                                             |   internal_test |   blind_all |   SAMPL6 |   SAMPL7 |   SAMPL8 |   euroSAMPL1 |   Novartis |   Manchester |
|:------------------------------------------------------------------|----------------:|------------:|---------:|---------:|---------:|-------------:|-----------:|-------------:|
| Uni-pKa free energies (B0, reference)                             |            1.27 |        0.86 |     0.75 |     0.96 |     0.69 |         0.57 |       0.94 |         0.79 |
| XGBoost (B2)                                                      |            1.39 |        1.49 |     1.2  |     2.61 |     1.01 |         0.93 |       1.65 |         1.1  |
| XGBoost tuned (B2)                                                |            1.34 |        1.44 |     1.2  |     2.23 |     1.07 |         0.9  |       1.62 |         1.09 |
| Per-site Chemprop x3 (B1, reference microstates)                  |            0.97 |        1.03 |     0.78 |     2.78 |     0.78 |         0.6  |       0.87 |         1.01 |
| Full predictor x3 (enumerator + B1 + thermodynamics, SMILES only) |            1.06 |        1.1  |     0.99 |     2.9  |     1.13 |         0.72 |       1.04 |         0.82 |

## Blind sets: acids vs bases

| model                                                             |   MAE acid |   MAE all |   MAE base |   RMSE acid |   RMSE all |   RMSE base |
|:------------------------------------------------------------------|-----------:|----------:|-----------:|------------:|-----------:|------------:|
| Uni-pKa free energies (B0, reference)                             |       0.69 |      0.64 |       0.61 |        0.98 |       0.86 |        0.8  |
| XGBoost (B2)                                                      |       1.14 |      1.1  |       1.09 |        1.5  |       1.49 |        1.48 |
| XGBoost tuned (B2)                                                |       1.07 |      1.08 |       1.08 |        1.4  |       1.44 |        1.46 |
| Per-site Chemprop x3 (B1, reference microstates)                  |       0.84 |      0.75 |       0.71 |        1.22 |       1.03 |        0.91 |
| Full predictor x3 (enumerator + B1 + thermodynamics, SMILES only) |       0.87 |      0.82 |       0.79 |        1.26 |       1.1  |        1.01 |
