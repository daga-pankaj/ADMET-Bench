# ADMET-Bench

A Streamlit platform for building regression or binary classification models for any property in a CSV file. Each model is a **multi-seed ensemble**, so every result comes with a spread across seeds and every prediction comes with an uncertainty. The platform also shows which atoms and fragments drive each prediction: the structure "glows" by contribution, much like StarDrop's Glowing Molecule. Rendering uses RDKit `SimilarityMaps`.

## Run

```bash
./run.sh            # or: python3 -m streamlit run app.py
run.bat             # Windows
```

**GPU:** set `ADMET_GPU=1` before launching to train XGBoost and the MPNN on CUDA. This needs an NVIDIA driver; the pip `xgboost` wheel already includes CUDA. LightGBM, Random Forest and the Gaussian Process stay on CPU. Trained models are switched back to CPU, so prediction, TreeSHAP and saved bundles work on any machine.

**MPNN dependencies:** the MPNN needs `torch` and `chemprop` (in `requirements.txt`). The other algorithms work without them. PyTorch runs single-threaded, because its OpenMP runtime deadlocks against XGBoost/LightGBM's in the same process on macOS.

## Workflow

### 1. Build models

Upload a CSV (or tick *Use example data*). Pick the SMILES column and one or more property columns. Each property gets its own ensemble.

**Task per property.** The task is suggested from the data: text or two-valued columns default to classification.
- **Regression**:
  - A transform is suggested. `logit (fraction 0-1)` for bounded fractions, `logit (percent 0-100)` for percentages whose name hints at binding or inhibition, and `log10` / `log10(x+1)` for right-skewed positive data.
  - Raw and transformed histograms are shown before training.
- **Classification (binary)**:
  - Either choose the positive label of a label column, or set a threshold on a numeric column (positive if above or below it).
  - The class balance is shown before training.

**Data preparation.** Structures are standardized (largest fragment kept).
- Regression: replicates are averaged in transformed space, which gives a geometric mean for log data.
- Classification: replicates are merged by majority vote.

**Algorithms.** Select one or more; each gets its own ensemble and model file.
- **XGBoost, LightGBM, Random Forest** on Morgan fingerprints (counts by default), with optional RDKit descriptors. The classification Random Forest uses balanced class weights.
- **Gaussian Process** with a Tanimoto (MinMax) kernel on the fingerprint (descriptors are ignored). Regression is an exact GP whose noise and signal variance come from the marginal likelihood. Classification uses the Laplace approximation. The GP is deterministic, so seeds only change its CV folds; its uncertainty comes from the GP's own predictive variance, which grows away from the training set. Limited to 10,000 compounds.
- **MPNN (Chemprop)**: directed message-passing neural network on the molecular graph, which learns its own features (Chemprop v2 building blocks, Adam with the Noam schedule). Slower: about 1 ms per compound per epoch on CPU, multiplied by (folds + 1) × seeds. The Build tab shows an estimate. Hyperparameters: epochs, message-passing steps, hidden sizes, FFN layers, dropout, batch size.
- **Consensus**: when several algorithms are selected, an extra model can be saved that averages them (see *Consensus models* below).

**Random seeds.** Set the number of seeds and the first seed. Each seed changes the CV folds, the Optuna sampler and the model's random state. For each seed the app runs:
1. an optional Optuna search,
2. k-fold CV,
3. a final model trained on all data.

The outcome per seed is reported, followed by mean and std rows.

**Optuna hyperparameter optimization** (optional, run separately for every seed):
- TPE search over each algorithm's main hyperparameters: trees, depth/leaves, learning rate, subsampling and regularization for the tree models; depth, hidden sizes, FFN layers and dropout for the MPNN. The GP fits its own hyperparameters and is not tuned.
- Each trial is scored on an inner 3-fold CV with the same split type: RMSE for regression, log loss for classification. A median pruner stops weak trials after the first fold.
- Results include the best parameters per seed, the optimization history, hyperparameter importances and all trials.
- Tuning sees all the data, so the reported CV is slightly optimistic. Scaffold split reduces this.

**Cross-validation** is random or Bemis-Murcko **scaffold** grouped. Classification folds are stratified.

**Metrics**:
- Regression: R², RMSE, MAE, Spearman, and the typical fold error for log transforms.
- Classification: ROC-AUC, PR-AUC, accuracy, balanced accuracy, MCC, F1, Brier score and log loss.

**Ensemble results.** The seed models form the ensemble. Ensemble out-of-fold metrics come from averaging each seed's OOF predictions. Plots:
- Regression: observed vs. ensemble OOF prediction with seed-std error bars, and R² per seed.
- Classification: ROC per seed plus the ensemble, a calibration curve, the OOF probability distribution by class, and OOF accuracy per confidence level.

### Consensus models

A consensus is a weighted average of ensembles for the same property, trained on the same compounds with the same task and transform (or class rule). Build one in two ways: tick *Also build a consensus* when training several algorithms, or combine saved models in **Model library → Build a consensus from saved models**.
- **Weights:** *Equal*, or *Optimized on OOF* (non-negative and summing to 1, minimising out-of-fold RMSE or log loss). The optimized weights see the OOF predictions they are scored on, but with only a few weights the optimism is small.
- **Evaluation:** the consensus OOF prediction is the weighted average of the components' OOF predictions. That is still out-of-fold for every compound, so its metrics compare fairly with the components.
- **Seed members:** consensus member *i* averages the *i*-th seed model of each component, so the consensus behaves like any other ensemble: per-seed table, uncertainty, calibrated intervals, glows and fragment insights.
- **Uncertainty:** combines disagreement between components with the spread across seeds and the GP's own variance.
- The model file contains copies of all component models, so it works on its own even if the components are deleted.

### 2. Predict & glow

Use a single SMILES or a batch CSV. Training compounds cannot be browsed (see *Training data privacy*).

**Regression output:**
- Ensemble mean prediction in original units, with a **95% prediction interval**.
- Seed std in model space.
- Optional per-seed predictions.

**Classification output:**
- `P(positive)` (ensemble mean), its **std across seeds** and a 95% range.
- Predicted class.
- **Confidence** = max(p, 1 − p).
- **Seed agreement**: the fraction of seed models voting for the predicted class.
- **Confidence level** (High / Medium / Low; see below).

**Applicability domain:** max Tanimoto similarity to the training set and its domain label (no training structure or value is shown).

**Glowing structure:**
- Shows the ensemble mean atom weights; you can switch to any single seed.
- Includes a colour bar and a per-seed prediction bar chart.
- TreeSHAP models also get a score breakdown waterfall.

**Fragment tables:** BRICS building blocks and Morgan environments, each with a contribution and its **std across seeds** (a small std means a robust attribution). Select a row to outline that fragment on the structure.

**Several models selected:** the compound glows side by side for each property.

**Batch mode:** CSV download, plus a gallery of glowing molecules that can be sorted by prediction or uncertainty.

**pKa & ionization (plug-in):** single-compound and training-compound views get a *pKa & ionization* panel:
- the structure with macro pKa at each ionizable atom (red = acidic, blue = basic);
- the ionization class and population of the dominant charge state at a chosen pH (default 7.4);
- most acidic and most basic pKa, fraction neutral, and the ensemble spread;
- a per-site table;
- similarity to the pKa training set with its domain label (same rule as above; no training structures are shown).

Batch mode adds `pKa: …` columns when *Add pKa* is ticked. See *pKa plug-in* below.

### pKa plug-in

pKa predictions come from a bundled copy of **pKa-Bench** in `external/pka/` (inference engine in
`engine/`, model ensemble and training set in `model/`, ~8 MB). ADMET-Bench is self-contained: it
works even if `../pKa` (the model-building project) and `../pKa_Bench` (the standalone pKa app) are
removed. ADMET-Bench only *predicts* pKa, so the plug-in stays out of Build, Fragment insights and the
Model library.

- Adapter: `external/pka/__init__.py` (`summarize`, `predict`, `site_image`, `result`, `at_ph`,
  `speciation`). Runs in-process with single-threaded torch like the MPNN; needs `torch` and
  `chemprop` from `requirements.txt`.
- Where it shows up: the pKa panel in Predict & glow, `pKa: …` columns in batch mode and the ADMET
  profile, and the ⚗️ pKa-Bench tab (see below). If the bundle or a dependency is missing, the app runs
  normally and shows the reason instead.
- Updating the model: step-by-step in `../MODELS_GUIDE.md` (section B). In short: export to
  pKa-Bench, stop the app, run `python3 external/pka/update_model.py ../pKa_Bench` (privacy check,
  old-vs-new table for five reference drugs, asks before installing, keeps `external/pka/previous/`
  for roll-back), restart. Always install through this script rather than copying folders by hand.
- No training structures: the bundle holds only shuffled Morgan fingerprints
  (`model/ad_fingerprints.npz`) for the applicability domain. No SMILES, IDs or experimental values
  are shipped, shown or exported; the installer's leak check enforces this.
- `ADMET_PKA_DIR` can point at another folder with `engine/` and `model/`; training structures are
  blanked by the adapter even then.
- Accuracy: MAE ≈ 0.8 log units on unseen benchmark compounds.

### 3. ADMET profile

One table with every model's prediction (plus pKa) for a set of compounds. Paste SMILES (optionally followed by a name) or upload a CSV, then click *Build profile*.

- Models: by default the newest model of each property. Tick *Include older models* to add earlier versions.
- Buckets: columns are grouped A → D → M → E → T → Other and tinted per bucket (blue, green, orange, purple, red, grey), alternating shades between properties within a bucket.
- Bucket rules: a new model is placed from its property name by keyword rules in `admet_categories.py` (e.g. Caco-2/KSOL/LogD/pKa → A, PPB/MBPB/MGMB → D, CLint → M, hERG → T). Change it under *ADMET buckets*; overrides are stored per property in `models/admet_categories.json` and apply to future models of that property.
- Values: each prediction carries its uncertainty in parentheses. Regression: `2.77 (1.69–3.85)` = prediction (95% prediction interval, original units). Classification: `≥ 100 (76%)` = predicted class (probability of that class). pKa: `8.65 (±0.04)` = macro pKa (ensemble std). Charge class: `positive (93%)` = share of molecules in that charge state. *Show applicability domain* adds a domain column per property.
- Export: *Download profile (CSV)* writes values, interval bounds, probabilities and stds as separate numeric columns (no structure images).

### 4. pKa-Bench

Species and pKa for one compound (SMILES or example, pH box), in collapsible panels:

- **Ionization**: structure with macro pKa labels (red acid, blue base), dominant charge state, most
  acidic/basic pKa, % uncharged, ensemble spread, similarity to the pKa training set.
- **Species at pH x**: a card per charge state above 0.1% with its population and most stable
  microstate drawn, then a microstate table (structure, SMILES, charge, population, share within its
  charge state) filtered by a % threshold, downloadable as CSV.
- **Speciation vs pH**: charge-state distribution from pH 0 to 14, with a table every 0.5 pH unit.
- **Macroscopic pKa**: every charge transition with ± ensemble std, acid/base type, ionizing atom and
  dominant protonated/deprotonated forms.

Changing the pH re-weights the stored microstates without re-running the model.

### 5. Fragment insights

A model-wide ranking of the substructures that raise or lower the property (or probability), averaged over seed models. XGBoost/LightGBM use TreeSHAP and Random Forest uses feature importance. GP, MPNN and consensus models use atom-removal attributions on a sample of 150 training compounds, summed over each Morgan environment's atoms.

### 6. Model library

Compare models (CV mean ± std over seeds, ensemble metric), view full training results including Optuna runs, and delete models. Models are stored in `models/*.joblib`. Single-model files from earlier versions load as one-seed ensembles.

## Training data privacy

End users never see training structures or their measured values:

- Predict & glow and the ADMET profile show only the similarity to the training set, not the nearest
  training compound; the batch CSV has no nearest-neighbour column.
- There is no "training-set compound" input mode, and the Build tab does not preview the bundled
  example data (it still previews a file you upload yourself).
- The observed-vs-OOF plot in training results shows values only, without SMILES on hover.
- Default example inputs are marketed drugs that are not in the training data.
- pKa: the bundled model holds only fingerprints; see *pKa plug-in*.

Allowed by design: Fragment insights draws each fragment (the Morgan environment only, not the whole training compound); its full table has no example-compound column.
Saved model files (`models/*.joblib`) still contain the training table, which the domain and
fragment features use; keep the `models/` folder away from end users if they have file access.

## Uncertainty

| Task | Quantity | How |
|---|---|---|
| Regression | Seed std | Std of seed-model predictions (model space). Members with their own predictive std (GP, consensus) add it: std² = between-member variance + mean member variance |
| Regression | 95% prediction interval | mean ± q·(std + β), back-transformed. `q` and `β` come from normalized split-conformal calibration on ensemble out-of-fold errors |
| Classification | P std, 95% range | Std of seed-model probabilities; mean ± 1.96·std clipped to [0, 1] |
| Classification | Confidence | max(p, 1 − p) of the ensemble probability |
| Classification | Agreement | Fraction of seed models on the same side of 0.5 as the ensemble |
| Classification | Confidence level | **High**: confidence ≥ 0.8 and all seeds agree. **Medium**: confidence ≥ 0.65 and ≥ 80% agree. **Low**: otherwise. Capped at Medium for borderline-domain compounds and at Low for out-of-domain compounds |

Why calibrate? Seed models share their training data, so their spread alone underestimates the error by a wide margin. On LogD, a raw ±1.96·std interval covered only 26% of out-of-fold values. The calibrated interval is scaled to 95% out-of-fold coverage and still widens where the seeds disagree. The *Uncertainty quality* line under each training result reports the following:
- Regression: how well the std tracks the error (Spearman correlation) and the raw coverage.
- Classification: accuracy at confidence ≥ 0.8.

## How atoms get their colour

Contributions are in **score space**: the transformed value for regression, and log-odds of the positive class for classification. Both are monotonic, so "raises" in score space means the property or probability goes up.

| Method | Models | Idea |
|---|---|---|
| **TreeSHAP** | XGBoost, LightGBM | Exact Shapley value of each fingerprint bit (built into the libraries, no `shap` package needed). Each bit's value is split equally across its occurrences, and then across the atoms in each occurrence. Atom weights + absent-bit effects + descriptor effects + bias add up exactly to the score. |
| **Atom removal** | any | `weight_i = f(mol) − f(mol without atom i's fingerprint environments)`. This is the algorithm of `SimilarityMaps.GetAtomicWeightsForModel`, run as one batched prediction. For the MPNN the atom and its bonds are deleted from the molecular graph; a consensus removes the atom from every component's input. |

Ensemble atom weights are the mean over seed models. Weights are drawn with `SimilarityMaps.GetSimilarityMapFromWeights`. The sidebar sets the colour scheme, glow width, contour lines and atom indices.

**Colour intensity** has two modes:
- *Per molecule*: the strongest atom always saturates.
- *Model-wide*: intensity is relative to typical contributions across the training set, so glows can be compared between compounds.

Notes:
- RDKit descriptors describe the whole molecule and cannot be mapped to atoms. When they are enabled, the glow shows the fingerprint part only, and the TreeSHAP breakdown lists descriptors as a separate term.
- Attributions explain the *model*, not the underlying chemistry. Treat them as hypotheses, and trust them more for compounds that are in domain.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI |
| `admet_categories.py` | A/D/M/E/T bucket rules and saved overrides for the ADMET profile tab |
| `trainer.py` | Data preparation, class rules, multi-seed CV/ensembles, metrics, interval calibration, fragment insights, applicability domain |
| `optimizer.py` | Optuna search spaces and inner-CV objective (RMSE / log loss) |
| `explainer.py` | Ensemble predictions with uncertainty, atom weights (TreeSHAP / atom removal), BRICS fragments, glow rendering |
| `featurizer.py` | Morgan + descriptor features, atom-environment bookkeeping |
| `transforms.py` | log / logit transforms, inverse transforms, suggestions |
| `gp.py` | Tanimoto (MinMax) kernel, GP regression and Laplace GP classification |
| `mpnn.py` | Chemprop D-MPNN with a scikit-learn style interface, graph featurizer, atom removal on graphs |
| `consensus.py` | Consensus models: compatibility checks, OOF-based weights and evaluation |
| `external/pka/` | pKa plug-in: adapter (`__init__.py`), bundled engine (`engine/`) and model (`model/`), prediction only |
| `external/pka/update_model.py` | Installs a new pKa model from pKa-Bench with a privacy check (see `../MODELS_GUIDE.md`) |
| `deck/` | Slide deck (PPTX + web HTML) and its benchmark models (`deck/bench/`); internal, not part of a deployment; see `deck/README.md` |
