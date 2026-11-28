"""Training of single-property models as multi-seed ensembles.

Every seed changes the CV folds, the Optuna sampler and the model's random state. Each seed gets
its own (optionally tuned) model; together they form an ensemble whose spread is the uncertainty.

Tasks:
* regression: model space is the transformed target.
* classification (binary): models output P(positive); explanations work in log-odds.

Members may report their own predictive std (the GP does); the ensemble std then combines it with
the spread between seed models.
"""
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
    log_loss, matthews_corrcoef, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from featurizer import Featurizer, standardize
from gp import MAX_TRAIN as GP_MAX_TRAIN, TanimotoGP
from optimizer import fit_model, optimize
from transforms import forward as forward_transform, label as transform_label, \
    validate as validate_transform

GP, MPNN, CONSENSUS = "Gaussian Process", "MPNN (Chemprop)", "Consensus"
ALGORITHMS = ["XGBoost", "LightGBM", "Random Forest", GP, MPNN]
REGRESSION, CLASSIFICATION = "regression", "classification"

# Set ADMET_GPU=1 to train XGBoost on CUDA (other algorithms stay on CPU)
USE_GPU = os.environ.get("ADMET_GPU", "0") == "1"

# Algorithms with exact TreeSHAP built in (no shap dependency needed)
TREESHAP_ALGORITHMS = {"XGBoost", "LightGBM"}

# No random state: every seed gives the same final model, so it is trained once and shared
DETERMINISTIC_ALGORITHMS = {GP}

# Hyperparameters are fitted by marginal likelihood, so Optuna is skipped
UNTUNED_ALGORITHMS = {GP}

DEFAULT_PARAMS = {
    "XGBoost": {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05},
    "LightGBM": {"n_estimators": 400, "max_depth": -1, "learning_rate": 0.05},
    "Random Forest": {"n_estimators": 300, "max_depth": None},
    GP: {},
    MPNN: {"epochs": 30, "depth": 3, "hidden": 300, "ffn_hidden": 300, "ffn_layers": 1, "dropout": 0.0,
           "batch_size": 64},
}

# Headline metric per task (per-fold scores and seed summaries use it)
PRIMARY_METRIC = {REGRESSION: "R2", CLASSIFICATION: "ROC_AUC"}

# Probabilities are clipped before log-odds so RF's 0/1 votes stay finite
PROBA_EPS = 1e-3

# Fingerprint used for applicability domain (nearest-neighbour Tanimoto), independent of model features
_ad_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def ad_fingerprints(mols):
    return [_ad_gen.GetFingerprint(m) for m in mols]


def make_featurizer(algorithm, featurizer_kwargs):
    """Model input: Chemprop graphs for the MPNN, fingerprints otherwise (the GP kernel uses fingerprints only)"""
    if algorithm == MPNN:
        from mpnn import GraphFeaturizer  # torch is only needed for MPNN models
        return GraphFeaturizer()
    if algorithm == GP:
        return Featurizer(**{**featurizer_kwargs, "descriptors": False})
    return Featurizer(**featurizer_kwargs)


def make_model(algorithm, params, seed=42, task=REGRESSION):
    """Model with sensible fixed settings; `params` (manual or Optuna) override them"""
    clf = task == CLASSIFICATION
    if algorithm == GP:
        return TanimotoGP(task=task, seed=seed)
    if algorithm == MPNN:
        from mpnn import MPNNModel
        return MPNNModel(task=task, seed=seed, **params)
    if algorithm == "XGBoost":
        base = {"subsample": 0.8, "colsample_bytree": 0.5, "tree_method": "hist",
                **({"device": "cuda"} if USE_GPU else {})}
        cls = xgb.XGBClassifier if clf else xgb.XGBRegressor
        return cls(**{**base, **params}, random_state=seed, n_jobs=-1)
    if algorithm == "LightGBM":
        base = {"subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5, "num_leaves": 63}
        cls = lgb.LGBMClassifier if clf else lgb.LGBMRegressor
        return cls(**{**base, **params}, random_state=seed, n_jobs=-1, verbose=-1)
    if algorithm == "Random Forest":
        base = {"min_samples_leaf": 1, "max_features": 0.3}
        if clf:
            return RandomForestClassifier(**{**base, **params}, class_weight="balanced",
                                          random_state=seed, n_jobs=-1)
        return RandomForestRegressor(**{**base, **params}, random_state=seed, n_jobs=-1)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def model_output(model, task, X):
    """Natural output: regression value (model space) or P(positive)"""
    if task == CLASSIFICATION:
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def model_std(model, task, X):
    """A member's own predictive std (regression, model space), or zeros if it has none"""
    if task == REGRESSION and hasattr(model, "predict_std"):
        return model.predict_std(X)
    return np.zeros(len(X))


def mixture(means, stds=None, weights=None):
    """Mean and std of a weighted mixture of members: spread between members plus their own stds"""
    means = np.asarray(means, dtype=float)
    w = np.full(len(means), 1 / len(means)) if weights is None else np.asarray(weights) / np.sum(weights)
    mean = w @ means
    var = w @ (means - mean) ** 2
    if stds is not None:
        var = var + w @ np.asarray(stds, dtype=float) ** 2
    return mean, np.sqrt(var)


def unique_models(models):
    """Drop repeated references to the same model object (deterministic members are shared)"""
    return list({id(m): m for m in models}.values())


def to_logit(p):
    p = np.clip(p, PROBA_EPS, 1 - PROBA_EPS)
    return np.log(p / (1 - p))


def model_score(model, task, X):
    """Additive 'score' space used for explanations: regression value or log-odds"""
    out = model_output(model, task, X)
    return to_logit(out) if task == CLASSIFICATION else out


def tree_shap(model, algorithm, X):
    """Per-feature TreeSHAP contributions in score space, shape (n, n_features + 1); last column is the bias"""
    if algorithm == "XGBoost":
        return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    if algorithm == "LightGBM":
        return model.predict(X, pred_contrib=True)
    raise ValueError(f"TreeSHAP not available for {algorithm}")


def regression_metrics(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": mean_absolute_error(y_true, y_pred),
        "Spearman": float(spearmanr(y_true, y_pred).statistic),
    }


def classification_metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    two_classes = len(np.unique(y_true)) == 2
    return {
        "ROC_AUC": roc_auc_score(y_true, proba) if two_classes else np.nan,
        "PR_AUC": average_precision_score(y_true, proba) if two_classes else np.nan,
        "Accuracy": accuracy_score(y_true, pred),
        "Balanced_Acc": balanced_accuracy_score(y_true, pred),
        "MCC": matthews_corrcoef(y_true, pred),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Brier": brier_score_loss(y_true, proba),
        "LogLoss": log_loss(y_true, np.clip(proba, PROBA_EPS, 1 - PROBA_EPS), labels=[0, 1]),
    }


def task_metrics(task, y_true, pred):
    return classification_metrics(y_true, pred) if task == CLASSIFICATION else regression_metrics(y_true, pred)


def suggest_task(series):
    """Classification for text labels or two-valued columns, regression otherwise"""
    values = series.dropna()
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or values.nunique() <= 2:
        return CLASSIFICATION
    return REGRESSION


def apply_class_rule(values, rule):
    """Raw column values to 0/1 labels (NaN where missing).

    rule: {"type": "labels", "positive": label} or
          {"type": "threshold", "threshold": t, "positive_if": "above" | "below"}
    """
    if rule["type"] == "labels":
        labels = values.astype(str).where(values.notna())
        return (labels == str(rule["positive"])).astype(float).where(values.notna())
    numeric = pd.to_numeric(values, errors="coerce")
    positive = numeric >= rule["threshold"] if rule["positive_if"] == "above" else numeric <= rule["threshold"]
    return positive.astype(float).where(numeric.notna())


def describe_class_rule(target, rule):
    if rule["type"] == "labels":
        return f"{target} = {rule['positive']}"
    op = "≥" if rule["positive_if"] == "above" else "≤"
    return f"{target} {op} {rule['threshold']:g}"


def prepare_dataset(df, smiles_col, target, task=REGRESSION, transform="None", class_rule=None):
    """Standardize structures, build the model-space target and merge replicates.

    Regression: replicates averaged after the transform (geometric mean for log data).
    Classification: replicate labels merged by majority vote (ties count as positive).
    Returns (data, report) with columns SMILES, mol, y, y_raw, n_replicates.
    """
    if task == CLASSIFICATION:
        y_raw = apply_class_rule(df[target], class_rule)
    else:
        y_raw = pd.to_numeric(df[target], errors="coerce")
    keep = y_raw.notna()
    sub = pd.DataFrame({"input_smiles": df.loc[keep, smiles_col], "y_raw": y_raw[keep]})

    if task == REGRESSION:
        try:
            validate_transform(transform, sub["y_raw"])
        except ValueError as e:
            raise ValueError(f"{target} ({transform}): {e}") from e

    sub["mol"] = [standardize(s) for s in sub["input_smiles"]]
    n_invalid = int(sub["mol"].isna().sum())
    sub = sub[sub["mol"].notna()].copy()
    sub["SMILES"] = [Chem.MolToSmiles(m) for m in sub["mol"]]
    sub["y"] = sub["y_raw"] if task == CLASSIFICATION else forward_transform(transform, sub["y_raw"])

    data = (
        sub.groupby("SMILES", sort=False)
        .agg(mol=("mol", "first"), y=("y", "mean"), y_raw=("y_raw", "mean"), n_replicates=("y", "size"))
        .reset_index()
    )
    if task == CLASSIFICATION:
        data["y"] = (data["y"] >= 0.5).astype(int)
        data["y_raw"] = data["y"]
        if data["y"].nunique() < 2:
            raise ValueError(f"{target}: only one class present after applying the class rule")

    report = {
        "rows_with_value": int(keep.sum()),
        "invalid_smiles": n_invalid,
        "unique_structures": len(data),
        "replicates_merged": int(len(sub) - len(data)),
    }
    if task == CLASSIFICATION:
        report["positives"] = int(data["y"].sum())
        report["negatives"] = int(len(data) - data["y"].sum())
    return data, report


def murcko_groups(mols):
    """Integer group id per molecule from its Bemis-Murcko scaffold (acyclics share one group)"""
    scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
    return pd.factorize(pd.Series(scaffolds))[0]


def cv_splits(X, y, task, groups, n_folds, seed):
    """Fold indices: (stratified) KFold, or scaffold-grouped when groups are given"""
    if groups is not None:
        n_folds = min(n_folds, len(np.unique(groups)))
        cls = StratifiedGroupKFold if task == CLASSIFICATION else GroupKFold
        return list(cls(n_splits=n_folds, shuffle=True, random_state=seed).split(X, y, groups))
    cls = StratifiedKFold if task == CLASSIFICATION else KFold
    return list(cls(n_splits=n_folds, shuffle=True, random_state=seed).split(X, y))


def fragment_insights(models, algorithm, task, featurizer, X, mols, y, top_n=40):
    """Rank fingerprint bits (= substructures) by their average effect, averaged over ensemble members.

    TreeSHAP models: mean SHAP value (score space) over molecules containing the bit.
    Others: mean(y | bit present) - mean(y | absent), ranked by mean feature importance.
    """
    n_fp = featurizer.n_bits
    present = X[:, :n_fp] > 0
    freq = present.sum(axis=0)

    if algorithm in TREESHAP_ALGORITHMS:
        shap = np.mean([tree_shap(m, algorithm, X)[:, :n_fp] for m in models], axis=0)
        effect = np.where(freq > 0, (shap * present).sum(axis=0) / np.maximum(freq, 1), 0.0)
        score = np.abs(effect) * np.sqrt(freq)
        method = "Mean SHAP when present" + (" (log-odds)" if task == CLASSIFICATION else "")
    else:
        importance = np.mean([m.feature_importances_[:n_fp] for m in models], axis=0)
        y = np.asarray(y, dtype=float)
        mean_in = (present * y[:, None]).sum(axis=0) / np.maximum(freq, 1)
        mean_out = ((~present) * y[:, None]).sum(axis=0) / np.maximum(len(y) - freq, 1)
        effect = np.where((freq > 0) & (freq < len(y)), mean_in - mean_out, 0.0)
        score = importance
        method = ("Positive rate difference (present - absent)" if task == CLASSIFICATION
                  else "Mean target difference (present - absent)")

    # Skip bits that are almost always / never present: they explain nothing locally
    eligible = (freq >= max(3, 0.005 * len(y))) & (freq <= 0.95 * len(y))
    order = [b for b in np.argsort(-score) if eligible[b] and score[b] > 0][:top_n]

    rows = []
    for bit in order:
        example = int(np.argmax(present[:, bit]))
        mol = mols[example]
        envs = featurizer.environments(mol).get(int(bit))
        if not envs:
            continue
        center, radius, atoms, bonds = envs[0]
        rows.append({
            "bit": int(bit),
            "effect": float(effect[bit]),
            "n_molecules": int(freq[bit]),
            "fragment": Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, bondsToUse=bonds or None),
            "radius": radius,
            "example_smiles": Chem.MolToSmiles(mol),
        })
    return pd.DataFrame(rows), method


def attribution_insights(models, task, featurizer, morgan, mols, n_sample=150, top_n=40, seed=0):
    """Rank Morgan environments by the model's own atom-removal attributions (works for any model).

    For a sample of training molecules, atom weights (score minus score without the atom) are averaged
    over ensemble members and summed over each environment's atoms; the effect of an environment is the
    mean over sampled molecules that contain it. `morgan` only maps environments, it is not a model input.
    """
    models = unique_models(models)
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(mols), min(n_sample, len(mols)), replace=False)
    totals, hits, example = defaultdict(float), defaultdict(int), {}
    for i in sample:
        mol = mols[i]
        if mol.GetNumAtoms() < 2:
            continue
        X = featurizer.atom_removed_matrix(mol)
        scores = np.mean([model_score(m, task, X) for m in models], axis=0)
        weights = scores[0] - scores[1:]
        for bit, entries in morgan.environments(mol).items():
            totals[bit] += float(weights[entries[0][2]].sum())
            hits[bit] += 1
            example.setdefault(bit, (mol, entries[0]))

    freq = (morgan.transform(mols)[:, :morgan.n_bits] > 0).sum(axis=0)
    min_hits = max(3, 0.02 * len(sample))
    effect = {b: totals[b] / hits[b] for b in hits if hits[b] >= min_hits and freq[b] <= 0.95 * len(mols)}
    order = sorted(effect, key=lambda b: -abs(effect[b]) * np.sqrt(hits[b]))[:top_n]

    rows = []
    for bit in order:
        mol, (_, radius, atoms, bonds) = example[bit]
        rows.append({
            "bit": int(bit),
            "effect": effect[bit],
            "n_molecules": int(freq[bit]),
            "fragment": Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, bondsToUse=bonds or None),
            "radius": radius,
            "example_smiles": Chem.MolToSmiles(mol),
        })
    method = (f"Mean atom-removal attribution of the fragment's atoms (sample of {len(sample)} training "
              f"compounds)" + (" (log-odds)" if task == CLASSIFICATION else ""))
    return pd.DataFrame(rows), method


def summarize_seeds(members):
    """Per-seed metrics table plus mean and std rows"""
    table = pd.DataFrame([{"seed": m["seed"], **m["metrics"]} for m in members])
    metric_cols = [c for c in table.columns if c != "seed"]
    summary = pd.DataFrame({
        "seed": ["mean", "std"],
        **{c: [table[c].mean(), table[c].std(ddof=1) if len(table) > 1 else 0.0] for c in metric_cols},
    })
    table["seed"] = table["seed"].astype(str)
    return pd.concat([table, summary], ignore_index=True)


def interval_calibration(y, mean, std, coverage=0.95):
    """Normalized split-conformal calibration on out-of-fold errors.

    Interval = mean ± q * (std + beta). Seed ensembles share their training data, so raw std is far
    too narrow on its own; beta (median std) keeps intervals finite where members agree exactly.
    """
    beta = max(float(np.median(std)), 1e-6)
    scores = np.abs(y - mean) / (std + beta)
    level = min(1.0, np.ceil((len(scores) + 1) * coverage) / len(scores))
    return {"q": float(np.quantile(scores, level)), "beta": beta, "coverage": coverage}


def uncertainty_quality(task, y, mean, std):
    """How well the ensemble spread tracks real out-of-fold error"""
    if task == REGRESSION:
        err = np.abs(y - mean)
        return {
            "Spearman(std, |error|)": float(spearmanr(std, err).statistic) if np.std(std) > 0 else np.nan,
            "Raw ±1.96·std coverage": float((err <= 1.96 * std).mean()),
        }
    conf = np.maximum(mean, 1 - mean)
    correct = (mean >= 0.5).astype(int) == y
    return {
        "Spearman(std, misclassified)": float(spearmanr(std, ~correct).statistic) if np.std(std) > 0 else np.nan,
        "Accuracy when confidence ≥ 0.8": float(correct[conf >= 0.8].mean()) if (conf >= 0.8).any() else np.nan,
        "Fraction with confidence ≥ 0.8": float((conf >= 0.8).mean()),
    }


def train(df, smiles_col, target, algorithm, featurizer_kwargs, task=REGRESSION, transform="None",
          class_rule=None, params=None, cv_folds=5, split="Random", seeds=(42,), tune=None, progress=None):
    """Train a multi-seed ensemble for one property. Returns a picklable bundle.

    For each seed: optional Optuna search -> CV -> final model on all data.
    tune: None for fixed hyperparameters, or {"n_trials": int, "timeout": seconds} per seed.
    """
    base_params = {**DEFAULT_PARAMS[algorithm], **(params or {})}
    progress = progress or (lambda frac, msg: None)
    seeds = list(seeds)
    if algorithm in UNTUNED_ALGORITHMS:
        tune = None

    progress(0.02, "Standardizing structures")
    data, report = prepare_dataset(df, smiles_col, target, task, transform, class_rule)
    if len(data) < max(10, cv_folds * 2):
        raise ValueError(f"{target}: only {len(data)} usable molecules, too few to train")
    if algorithm == GP and len(data) > GP_MAX_TRAIN:
        raise ValueError(f"{target}: {len(data):,} molecules; the Gaussian Process is limited to {GP_MAX_TRAIN:,}")

    progress(0.05, "Computing features")
    featurizer = make_featurizer(algorithm, featurizer_kwargs)
    mols = data["mol"].tolist()
    X = featurizer.transform(mols)
    y = data["y"].to_numpy()
    groups = murcko_groups(mols) if split == "Scaffold" else None
    primary = PRIMARY_METRIC[task]

    members, oof, oof_sd = [], [], []
    shared_model = None
    span = 0.85 / len(seeds)
    for i, seed in enumerate(seeds):
        start = 0.1 + i * span
        tag = f"seed {seed} ({i + 1}/{len(seeds)})"

        seed_params, optimization = base_params, None
        if tune:
            seed_params, optimization = optimize(
                X, y, algorithm, make_model, task=task, groups=groups, seed=seed,
                n_trials=tune["n_trials"], timeout=tune["timeout"], base_params=base_params,
                progress=lambda f, msg: progress(start + 0.6 * span * f, f"{tag}: {msg}"),
            )

        folds = cv_splits(X, y, task, groups, cv_folds, seed)
        pred, pred_sd = np.full(len(y), np.nan), np.zeros(len(y))
        fold_scores = []
        cv_start = start + (0.6 if tune else 0.0) * span
        for k, (tr, va) in enumerate(folds):
            progress(cv_start + (0.3 if tune else 0.85) * span * k / len(folds), f"{tag}: CV fold {k + 1}/{len(folds)}")
            model = fit_model(make_model(algorithm, seed_params, seed=seed, task=task), X[tr], y[tr])
            pred[va] = model_output(model, task, X[va])
            pred_sd[va] = model_std(model, task, X[va])
            fold_scores.append(task_metrics(task, y[va], pred[va])[primary])

        progress(start + 0.95 * span, f"{tag}: final model")
        if algorithm in DETERMINISTIC_ALGORITHMS and shared_model is not None:
            model = shared_model
        else:
            model = fit_model(make_model(algorithm, seed_params, seed=seed, task=task), X, y)
            shared_model = model

        metrics = task_metrics(task, y, pred)
        metrics[f"{primary}_fold_std"] = float(np.nanstd(fold_scores))
        members.append({
            "seed": seed, "model": model, "params": seed_params, "optimization": optimization,
            "metrics": metrics, "fold_scores": fold_scores,
        })
        oof.append(pred)
        oof_sd.append(pred_sd)

    oof, oof_sd = np.vstack(oof), np.vstack(oof_sd)
    own_std = bool(oof_sd.any())
    oof_mean, oof_std = mixture(oof, oof_sd)

    progress(0.96, "Ranking fragments")
    models = [m["model"] for m in members]
    insight_featurizer = featurizer if featurizer.n_bits else Featurizer()
    if algorithm in TREESHAP_ALGORITHMS or hasattr(models[0], "feature_importances_"):
        insights, insight_method = fragment_insights(models, algorithm, task, featurizer, X, mols, y)
    else:
        insights, insight_method = attribution_insights(models, task, featurizer, insight_featurizer, mols)

    training = pd.DataFrame({
        "SMILES": data["SMILES"], "y": y, "y_raw": data["y_raw"], "n_replicates": data["n_replicates"],
        "oof_mean": oof_mean, "oof_std": oof_std,
    })
    for m, pred, sd in zip(members, oof, oof_sd):
        training[f"oof_seed_{m['seed']}"] = pred
        if own_std:
            training[f"oof_std_seed_{m['seed']}"] = sd

    progress(1.0, "Done")
    return {
        "version": 2,
        "task": task,
        "members": members,
        "featurizer": featurizer,
        "insight_featurizer": insight_featurizer,
        "algorithm": algorithm,
        "target": target,
        "transform": transform if task == REGRESSION else "None",
        "class_rule": class_rule,
        "smiles_col": smiles_col,
        "cv_folds": cv_folds,
        "split": split,
        "seeds": seeds,
        "tuned": bool(tune),
        "seed_table": summarize_seeds(members),
        # OOF predictions averaged over seeds: an out-of-fold estimate for the ensemble
        "ensemble_metrics": task_metrics(task, y, oof_mean),
        "uncertainty_quality": uncertainty_quality(task, y, oof_mean, oof_std),
        "interval_calibration": interval_calibration(y, oof_mean, oof_std) if task == REGRESSION else None,
        "data_report": report,
        "training": training,
        "ad_fps": ad_fingerprints(mols),
        "fragment_insights": insights,
        "insight_method": insight_method,
        "created": datetime.now().isoformat(timespec="seconds"),
    }


def upgrade_bundle(bundle):
    """Convert single-model bundles saved by earlier versions into a one-member ensemble"""
    if bundle.get("version", 1) >= 2:
        return bundle
    tr = bundle["training"].rename(columns={"cv_pred": "oof_mean"})
    opt = bundle.get("optimization")
    if opt and "best_rmse" in opt:
        opt.update(metric="RMSE", best_value=opt.pop("best_rmse"), history=opt["history"].rename(columns={"rmse": "value"}))
    tr["oof_std"] = 0.0
    member = {"seed": 42, "model": bundle["model"], "params": bundle["params"],
              "optimization": bundle.get("optimization"), "metrics": bundle["metrics"],
              "fold_scores": bundle.get("fold_scores", [])}
    bundle.update({
        "version": 2, "task": REGRESSION, "members": [member], "class_rule": None, "seeds": [42],
        "tuned": bool(bundle.get("optimization")), "training": tr,
        "seed_table": summarize_seeds([member]),
        "ensemble_metrics": {k: v for k, v in bundle["metrics"].items() if k in ("R2", "RMSE", "MAE", "Spearman")},
        "uncertainty_quality": {},
        "interval_calibration": interval_calibration(tr["y"].to_numpy(), tr["oof_mean"].to_numpy(), tr["oof_std"].to_numpy()),
    })
    return bundle


def score_label(bundle):
    """Name of the score space used for explanations"""
    if bundle["task"] == CLASSIFICATION:
        return f"log-odds P({describe_class_rule(bundle['target'], bundle['class_rule'])})"
    return transform_label(bundle["transform"], bundle["target"])


def nearest_neighbours(bundle, mols):
    """Max Tanimoto similarity to the training set and index of the nearest training compound"""
    train_fps = bundle["ad_fps"]
    sims, idx = [], []
    for fp in ad_fingerprints(mols):
        s = np.array(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
        j = int(np.argmax(s))
        sims.append(float(s[j]))
        idx.append(j)
    return np.array(sims), np.array(idx)
