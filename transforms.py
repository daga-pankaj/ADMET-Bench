import numpy as np
import pandas as pd

TRANSFORMS = [
    "None",
    "log10",
    "ln",
    "log10(x+1)",
    "logit (fraction 0-1)",
    "logit (percent 0-100)",
]

# Exact 0 and 1 have no logit; clip into the open interval
LOGIT_EPS = 1e-3

# Column-name hints that a 0-100 property is a percentage (binding, inhibition, ...)
PERCENT_HINTS = ("%", "percent", "pct", "inhib", "bound", "binding", "ppb")


def _logit(p):
    p = np.clip(p, LOGIT_EPS, 1 - LOGIT_EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def label(name, target):
    """Axis label for a target in model space, e.g. 'log10(HLM CLint)'"""
    if name == "None":
        return target
    if name.startswith("logit"):
        return f"logit({target})"
    return f"{name.replace('x', target)}" if "x" in name else f"{name}({target})"


def validate(name, y):
    """Raise ValueError if y has values outside the transform's domain (NaN ignored)"""
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]

    if name in ("log10", "ln"):
        bad = (y <= 0).sum()
        if bad:
            raise ValueError(f"{bad} values <= 0 cannot be log-transformed; try log10(x+1)")
    elif name == "log10(x+1)":
        bad = (y <= -1).sum()
        if bad:
            raise ValueError(f"{bad} values <= -1 cannot be transformed with log10(x+1)")
    elif name == "logit (fraction 0-1)":
        bad = ((y < 0) | (y > 1)).sum()
        if bad:
            raise ValueError(f"{bad} values outside [0, 1]; use logit (percent 0-100) for percentages")
    elif name == "logit (percent 0-100)":
        bad = ((y < 0) | (y > 100)).sum()
        if bad:
            raise ValueError(f"{bad} values outside [0, 100]")


def forward(name, y):
    """Original units to model space"""
    y = np.asarray(y, dtype=float)
    if name == "None":
        return y
    if name == "log10":
        return np.log10(y)
    if name == "ln":
        return np.log(y)
    if name == "log10(x+1)":
        return np.log10(y + 1)
    if name == "logit (fraction 0-1)":
        return _logit(y)
    if name == "logit (percent 0-100)":
        return _logit(y / 100)
    raise ValueError(f"Unknown transform: {name}")


def inverse(name, y):
    """Model space back to original units"""
    y = np.asarray(y, dtype=float)
    if name == "None":
        return y
    if name == "log10":
        return 10 ** y
    if name == "ln":
        return np.exp(y)
    if name == "log10(x+1)":
        return 10 ** y - 1
    if name == "logit (fraction 0-1)":
        return _sigmoid(y)
    if name == "logit (percent 0-100)":
        return 100 * _sigmoid(y)
    raise ValueError(f"Unknown transform: {name}")


def suggest(y, column=""):
    """Suggest a transform from the data and column name.

    Bounded fractions/percentages get logit, right-skewed non-negative values get log.
    """
    y = pd.Series(y, dtype=float).dropna()
    if len(y) < 3:
        return "None"

    lname = column.lower()
    if y.min() >= 0 and y.max() <= 1 and y.nunique() > 2:
        return "logit (fraction 0-1)"
    if y.min() >= 0 and y.max() <= 100 and any(h in lname for h in PERCENT_HINTS):
        return "logit (percent 0-100)"
    if y.min() < 0 or y.skew() <= 1:
        return "None"
    return "log10" if y.min() > 0 else "log10(x+1)"
