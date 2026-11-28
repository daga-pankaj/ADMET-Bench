"""Consensus of ensembles trained for the same property on the same data (e.g. XGBoost + GP + MPNN).

Each component keeps its own featurizer and seed models. Consensus member i is the weighted average of
the i-th seed model of every component, so a consensus bundle behaves like any other seed ensemble:
predictions, uncertainty, calibrated intervals, atom-removal glows and fragment insights all work.

The consensus out-of-fold prediction is the weighted average of the components' OOF predictions. It is
still out-of-fold for every compound, because no component saw that compound when predicting it.
Optimized weights are fitted on these OOF predictions; with only a few weights the optimism is small.
The std of a member combines the disagreement between components with their own predictive stds.
"""
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from featurizer import Featurizer, standardize
from trainer import (CLASSIFICATION, CONSENSUS, PROBA_EPS, REGRESSION, attribution_insights,
                     interval_calibration, mixture, model_output, model_std, summarize_seeds, task_metrics,
                     uncertainty_quality)

WEIGHTINGS = ["Equal", "Optimized on OOF"]


class ComponentInputs:
    """Model inputs of every component for the same molecules; row indexing applies to all parts"""

    def __init__(self, parts):
        self.parts = parts

    def __len__(self):
        return len(self.parts[0])

    def __getitem__(self, idx):
        return ComponentInputs([p[idx] for p in self.parts])


class ConsensusFeaturizer:
    """Runs every component's featurizer. There are no shared fingerprint bits, so explanations are atom-level."""

    n_bits = 0
    descriptors = False

    def __init__(self, featurizers, label):
        self.featurizers = featurizers
        self.label = label

    def describe(self):
        return self.label

    def transform(self, mols):
        return ComponentInputs([f.transform(mols) for f in self.featurizers])

    def environments(self, mol):
        return {}

    def atom_removed_matrix(self, mol, envs=None):
        return ComponentInputs([f.atom_removed_matrix(mol) for f in self.featurizers])


class ConsensusModel:
    """Weighted average of one seed model per component"""

    def __init__(self, models, weights, task):
        self.models = models
        self.weights = np.asarray(weights, dtype=float)
        self.task = task
        self._last = None

    def get_params(self):
        return {"weights": self.weights.tolist()}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_last"] = None
        return state

    def _parts(self, X):
        # predict and predict_std are called back to back on the same input: evaluate components once
        if self._last is None or self._last[0] is not X:
            outs = [(model_output(m, self.task, x), model_std(m, self.task, x)) for m, x in zip(self.models, X.parts)]
            self._last = (X, np.vstack([o for o, _ in outs]), np.vstack([s for _, s in outs]))
        return self._last[1], self._last[2]

    def predict_proba(self, X):
        p = self.weights @ self._parts(X)[0]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        if self.task == CLASSIFICATION:
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
        return self.weights @ self._parts(X)[0]

    def predict_std(self, X):
        return mixture(*self._parts(X), weights=self.weights)[1]


def fit_weights(task, y, preds, weighting):
    """Non-negative weights summing to 1: equal, or minimising OOF MSE / log loss (softmax parameters)"""
    k = len(preds)
    if weighting == "Equal" or k == 1:
        return np.full(k, 1 / k)
    P = np.vstack(preds)

    def loss(z):
        w = np.exp(z - z.max())
        p = (w / w.sum()) @ P
        if task == CLASSIFICATION:
            p = np.clip(p, PROBA_EPS, 1 - PROBA_EPS)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return np.mean((p - y) ** 2)

    z = minimize(loss, np.zeros(k), method="L-BFGS-B").x
    w = np.exp(z - z.max())
    return w / w.sum()


def check_compatible(bundles):
    """Raise ValueError unless the bundles model the same property definition on the same compounds"""
    if len(bundles) < 2:
        raise ValueError("Select at least two models")
    first = bundles[0]
    for b in bundles[1:]:
        if b["algorithm"] == CONSENSUS or first["algorithm"] == CONSENSUS:
            raise ValueError("A consensus cannot contain another consensus")
        if b["task"] != first["task"]:
            raise ValueError("All models must have the same task (regression or classification)")
        if b["task"] == REGRESSION and b["transform"] != first["transform"]:
            raise ValueError(f"All models must use the same transform ({first['transform']} vs {b['transform']})")
        if b["task"] == CLASSIFICATION and b["class_rule"] != first["class_rule"]:
            raise ValueError("All models must use the same class rule")
        if set(b["training"]["SMILES"]) != set(first["training"]["SMILES"]):
            raise ValueError(f"{b['target']} ({b['algorithm']}) was trained on different compounds; "
                             "train all components on the same data")


def component_names(bundles, files=None):
    """Algorithm names, with the file name added where two components share an algorithm"""
    algos = [b["algorithm"] for b in bundles]
    return [f"{a} [{files[i]}]" if files and algos.count(a) > 1 else a for i, a in enumerate(algos)]


def build_consensus(bundles, weighting="Equal", files=None, progress=None):
    """Consensus bundle from compatible trained bundles (see check_compatible)"""
    progress = progress or (lambda frac, msg: None)
    check_compatible(bundles)
    first = bundles[0]
    task = first["task"]
    names = component_names(bundles, files)
    smiles = first["training"]["SMILES"]
    aligned = [b["training"].set_index("SMILES").loc[smiles] for b in bundles]
    y = first["training"]["y"].to_numpy()

    # Pair seed models by position; components with more seeds are truncated
    k = min(len(b["members"]) for b in bundles)
    comp_oof, comp_sd = [], []
    for b, tr in zip(bundles, aligned):
        seeds = [m["seed"] for m in b["members"][:k]]
        comp_oof.append(tr[[f"oof_seed_{s}" for s in seeds]].to_numpy().T)
        sd_cols = [f"oof_std_seed_{s}" for s in seeds]
        comp_sd.append(tr[sd_cols].to_numpy().T if all(c in tr for c in sd_cols) else np.zeros((k, len(y))))
    weights = fit_weights(task, y, [o.mean(axis=0) for o in comp_oof], weighting)

    members, oof, oof_sd = [], [], []
    for i in range(k):
        pred, sd = mixture([o[i] for o in comp_oof], [s[i] for s in comp_sd], weights)
        oof.append(pred)
        oof_sd.append(sd)
        members.append({
            "seed": first["members"][i]["seed"],
            "model": ConsensusModel([b["members"][i]["model"] for b in bundles], weights, task),
            "params": dict(zip(names, np.round(weights, 4).tolist())),
            "optimization": None,
            "metrics": task_metrics(task, y, pred),
            "fold_scores": [],
        })
    oof, oof_sd = np.vstack(oof), np.vstack(oof_sd)
    oof_mean, oof_std = mixture(oof, oof_sd)

    training = pd.DataFrame({
        "SMILES": smiles.to_numpy(), "y": y, "y_raw": aligned[0]["y_raw"].to_numpy(),
        "n_replicates": aligned[0]["n_replicates"].to_numpy(), "oof_mean": oof_mean, "oof_std": oof_std,
    })
    for m, pred, sd in zip(members, oof, oof_sd):
        training[f"oof_seed_{m['seed']}"] = pred
        if task == REGRESSION:
            training[f"oof_std_seed_{m['seed']}"] = sd

    label = " + ".join(f"{n} {w:.2f}" for n, w in zip(names, weights))
    featurizer = ConsensusFeaturizer([b["featurizer"] for b in bundles], label)
    morgan = Featurizer()
    progress(0.5, "Ranking fragments")
    mols = [standardize(s) for s in smiles]
    insights, insight_method = attribution_insights([m["model"] for m in members], task, featurizer, morgan, mols)

    splits = {b["split"] for b in bundles}
    progress(1.0, "Done")
    return {
        "version": 2,
        "task": task,
        "members": members,
        "featurizer": featurizer,
        "insight_featurizer": morgan,
        "algorithm": CONSENSUS,
        "components": [
            {"name": n, "algorithm": b["algorithm"], "file": files[i] if files else None, "weight": float(w),
             "features": b["featurizer"].describe(), "n_seeds": len(b["members"]),
             "ensemble_metrics": b["ensemble_metrics"]}
            for i, (n, b, w) in enumerate(zip(names, bundles, weights))
        ],
        "weighting": weighting,
        "target": first["target"],
        "transform": first["transform"],
        "class_rule": first["class_rule"],
        "smiles_col": first["smiles_col"],
        "cv_folds": first["cv_folds"],
        "split": splits.pop() if len(splits) == 1 else "Mixed",
        "seeds": [m["seed"] for m in members],
        "tuned": any(b.get("tuned") for b in bundles),
        "seed_table": summarize_seeds(members),
        "ensemble_metrics": task_metrics(task, y, oof_mean),
        "uncertainty_quality": uncertainty_quality(task, y, oof_mean, oof_std),
        "interval_calibration": interval_calibration(y, oof_mean, oof_std) if task == REGRESSION else None,
        "data_report": first["data_report"],
        "training": training,
        "ad_fps": first["ad_fps"],
        "fragment_insights": insights,
        "insight_method": insight_method,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
