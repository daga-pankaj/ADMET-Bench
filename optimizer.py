"""Hyperparameter search with Optuna (TPE sampler, median pruning across CV folds)."""
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)


def fit_model(model, X, y):
    """Fit, then switch GPU-trained XGBoost to CPU so predictions on NumPy input don't warn about devices"""
    model.fit(X, y)
    if model.get_params().get("device", "cpu") != "cpu":
        model.set_params(device="cpu")
    return model


def suggest_params(trial, algorithm):
    """Search space per algorithm; keys are passed straight to trainer.make_model"""
    if algorithm == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.1, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        }
    if algorithm == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.1, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        }
    if algorithm == "Random Forest":
        depth = trial.suggest_int("max_depth", 0, 50)
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, log=True),
            "max_depth": depth or None,
            "max_features": trial.suggest_float("max_features", 0.05, 1.0, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }
    if algorithm == "MPNN (Chemprop)":
        # Epochs and batch size stay at the user's settings
        return {
            "depth": trial.suggest_int("depth", 2, 6),
            "hidden": trial.suggest_int("hidden", 100, 600, step=100),
            "ffn_hidden": trial.suggest_int("ffn_hidden", 100, 600, step=100),
            "ffn_layers": trial.suggest_int("ffn_layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4, step=0.05),
        }
    raise ValueError(f"Unknown algorithm: {algorithm}")


def optimize(X, y, algorithm, make_model, task="regression", groups=None, n_trials=30, timeout=600,
             inner_folds=3, seed=42, progress=None, base_params=None):
    """Minimise inner-CV RMSE (regression, model space) or log loss (classification).
    Returns (best_params, summary dict); searched values override `base_params`.

    Inner folds use a different seed from the reporting CV. Because tuning still sees all
    the data, the reported CV afterwards is slightly optimistic; scaffold groups reduce that.
    """
    progress = progress or (lambda frac, msg: None)
    clf = task == "classification"
    if groups is not None:
        n_splits = min(inner_folds, len(np.unique(groups)))
        cls = StratifiedGroupKFold if clf else GroupKFold
        folds = list(cls(n_splits=n_splits, shuffle=True, random_state=seed + 1).split(X, y, groups))
    else:
        cls = StratifiedKFold if clf else KFold
        folds = list(cls(n_splits=inner_folds, shuffle=True, random_state=seed + 1).split(X, y))
    metric = "log loss" if clf else "RMSE"

    def fold_error(model, Xv, yv):
        if clf:
            return log_loss(yv, np.clip(model.predict_proba(Xv)[:, 1], 1e-3, 1 - 1e-3), labels=[0, 1])
        return np.sqrt(mean_squared_error(yv, model.predict(Xv)))

    def objective(trial):
        params = {**(base_params or {}), **suggest_params(trial, algorithm)}
        errors = []
        for k, (tr, va) in enumerate(folds):
            model = fit_model(make_model(algorithm, params, seed=seed, task=task), X[tr], y[tr])
            errors.append(fold_error(model, X[va], y[va]))
            trial.report(float(np.mean(errors)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(errors))

    def callback(study, trial):
        done = len(study.trials)
        best = study.best_value if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) else np.nan
        progress(min(done / n_trials, 1.0), f"Optuna trial {done}/{n_trials} · best {metric} {best:.4f}")

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[callback])

    best_params = {**(base_params or {}), **suggest_params(optuna.trial.FixedTrial(study.best_params), algorithm)}

    history = pd.DataFrame([
        {"trial": t.number, "value": t.value, "state": t.state.name, **t.params}
        for t in study.trials
    ])
    try:
        importances = optuna.importance.get_param_importances(study)
    except (RuntimeError, ValueError):
        importances = {}  # too few completed trials

    summary = {
        "n_trials": len(study.trials),
        "n_complete": int((history["state"] == "COMPLETE").sum()),
        "n_pruned": int((history["state"] == "PRUNED").sum()),
        "metric": metric,
        "best_value": study.best_value,
        "best_trial": study.best_trial.number,
        "inner_folds": len(folds),
        "history": history,
        "importances": importances,
    }
    return best_params, summary
