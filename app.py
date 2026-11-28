import base64
import html
import io
import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, QED, rdMolDescriptors
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

import admet_categories as admet
import consensus
import explainer
import trainer
from external import pka as pka_plugin
from featurizer import standardize

try:  # optional: molecule sketcher (pip install streamlit-ketcher)
    from streamlit_ketcher import st_ketcher
except ImportError:
    st_ketcher = None
from trainer import CLASSIFICATION, REGRESSION, PRIMARY_METRIC
from transforms import TRANSFORMS, forward as forward_transform, label as transform_label, \
    suggest as suggest_transform, validate as validate_transform

APP_NAME = "ADMET-Bench"
APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
EXAMPLE_CSV = APP_DIR.parent / "expansion_data_train.csv"
# Default inputs: marketed drugs, none of them in the training data (training structures are never shown)
PROFILE_EXAMPLES = {
    "imatinib": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "propranolol": "CC(C)NCC(O)COc1cccc2ccccc12",
    "cetirizine": "OC(=O)COCCN1CCN(CC1)C(c1ccccc1)c1ccc(Cl)cc1",
    "diclofenac": "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    "verapamil": "COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC",
}

st.set_page_config(page_title=APP_NAME, page_icon="🧪", layout="wide")

METRIC_LABELS = {
    "R2": "R²", "RMSE": "RMSE", "MAE": "MAE", "Spearman": "Spearman ρ",
    "ROC_AUC": "ROC-AUC", "PR_AUC": "PR-AUC", "Accuracy": "Accuracy", "Balanced_Acc": "Balanced acc.",
    "MCC": "MCC", "F1": "F1", "Brier": "Brier", "LogLoss": "Log loss",
}
HEADLINE_METRICS = {
    REGRESSION: ["R2", "RMSE", "MAE", "Spearman"],
    CLASSIFICATION: ["ROC_AUC", "PR_AUC", "Balanced_Acc", "MCC", "Brier"],
}


# ---------------------------------------------------------------- helpers

def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def list_models():
    # Skip macOS AppleDouble "._*" metadata files left by copying from a Mac
    paths = [p for p in MODELS_DIR.glob("*.joblib") if not p.name.startswith("._")]
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)


@st.cache_resource(show_spinner=False)
def load_bundle(path, mtime):
    return trainer.upgrade_bundle(joblib.load(path))


def get_bundle(path):
    return load_bundle(str(path), path.stat().st_mtime)


def is_clf(bundle):
    return bundle["task"] == CLASSIFICATION


def save_bundle(bundle, name, stamp=None):
    """Save as models/<name>_<reg|clf>_<algorithm>_<stamp>.joblib and return the path"""
    stamp = stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    path = MODELS_DIR / f"{slug(name)}_{'clf' if is_clf(bundle) else 'reg'}_{slug(bundle['algorithm'])}_{stamp}.joblib"
    joblib.dump(bundle, path)
    return path


def model_label(path):
    b = get_bundle(path)
    kind = "clf" if is_clf(b) else "reg"
    return f"{b['target']} ({kind}, {len(b['members'])} seeds) · {path.stem}"


def guess_smiles_column(df):
    for col in df.columns:
        if "smiles" in col.lower():
            return col
    for col in df.columns:
        sample = df[col].dropna().astype(str).head(20)
        if len(sample) and sum(Chem.MolFromSmiles(s) is not None for s in sample) >= 0.8 * len(sample):
            return col
    return df.columns[0]


def fold_error(transform, rmse):
    """RMSE in log space expressed as a fold error in original units"""
    if transform in ("log10", "log10(x+1)"):
        return 10 ** rmse
    if transform == "ln":
        return np.exp(rmse)
    return None


def seed_stats(bundle, metric):
    table = bundle["seed_table"].set_index("seed")
    return table.at["mean", metric], table.at["std", metric]


def model_caption(bundle):
    primary = PRIMARY_METRIC[bundle["task"]]
    mean, std = seed_stats(bundle, primary)
    task = f"classification: {trainer.describe_class_rule(bundle['target'], bundle['class_rule'])}" \
        if is_clf(bundle) else f"transform: {bundle['transform']}"
    return (f"{bundle['algorithm']} · {bundle['featurizer'].describe()} · {task} · "
            f"CV {METRIC_LABELS[primary]} {mean:.3f} ± {std:.3f} over {len(bundle['members'])} seeds "
            f"({bundle['split'].lower()} split) · n={len(bundle['training'])}")


def raise_lower_labels(bundle):
    if is_clf(bundle):
        _, pos = explainer.class_names(bundle)
        return f"lowers P({pos})", f"raises P({pos})"
    return f"lowers {bundle['target']}", f"raises {bundle['target']}"


def glow_settings():
    return st.session_state.get("glow", {})


@st.cache_data(show_spinner="Estimating model-wide colour scale...")
def cached_model_scale(path, mtime, method):
    return explainer.model_wide_scale(load_bundle(path, mtime), method)


def colour_scale(path, method):
    if glow_settings().get("scale_mode") == "Model-wide (comparable)":
        return cached_model_scale(str(path), path.stat().st_mtime, method)
    return None


def render_glow(path, exp, highlight=None, size=None):
    g = glow_settings()
    return explainer.draw_glow(
        exp.mol, exp.atom_weights,
        size=size or (g.get("width", 520), int(g.get("width", 520) * 0.72)),
        scheme=g.get("scheme", next(iter(explainer.COLOUR_SCHEMES))),
        scale=colour_scale(path, exp.method),
        atom_indices=g.get("atom_indices", False),
        contour_lines=g.get("contours", 0),
        glow_width=g.get("glow_width", 0.45),
        highlight_atoms=highlight,
    )


def pick_method(bundle, key):
    return st.radio(
        "Attribution method", explainer.available_methods(bundle), key=key, horizontal=True,
        help="TreeSHAP: exact Shapley values of fingerprint bits mapped to atoms (XGBoost/LightGBM). "
             "Atom removal: change in prediction when each atom's fingerprint environments are removed "
             "(RDKit SimilarityMaps approach; works for any model). For the MPNN the atom and its bonds are "
             "deleted from the molecular graph.",
    )


def compact_layout(fig, height=300, title=None):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=30 if title else 10, b=0), title=title)
    return fig


# ---------------------------------------------------------------- training results

def show_optimization(member, key):
    opt = member["optimization"]
    metric = opt.get("metric", "RMSE")
    st.caption(f"Seed {member['seed']}: {opt['n_trials']} trials ({opt['n_complete']} complete, "
               f"{opt['n_pruned']} pruned) · best inner-CV {metric} {opt['best_value']:.4f} "
               f"(trial {opt['best_trial']})")
    hist = opt["history"]
    done = hist[hist.state == "COMPLETE"].sort_values("trial")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=done.trial, y=done.value, mode="markers", name="Trial", opacity=0.6))
    fig.add_trace(go.Scatter(x=done.trial, y=done.value.cummin(), mode="lines", name="Best so far",
                             line=dict(shape="hv")))
    fig.update_layout(xaxis_title="Trial", yaxis_title=f"Inner-CV {metric}")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(compact_layout(fig, title="Optimization history"), width="stretch", key=f"opt_hist_{key}")
    if opt["importances"]:
        imp = pd.Series(opt["importances"]).sort_values()
        fig = px.bar(x=imp.values, y=imp.index, orientation="h")
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        c2.plotly_chart(compact_layout(fig, title="Hyperparameter importance"), width="stretch",
                        key=f"opt_imp_{key}")
    with st.expander("All trials"):
        st.dataframe(hist, hide_index=True)


def show_optuna_section(bundle, key):
    tuned = [m for m in bundle["members"] if m.get("optimization")]
    if not tuned:
        return
    with st.expander("🎯 Optuna optimization per seed", expanded=False):
        best = pd.DataFrame([
            {"seed": m["seed"], f"best inner {m['optimization'].get('metric', 'RMSE')}": m["optimization"]["best_value"],
             **{k: v for k, v in m["params"].items()}}
            for m in tuned
        ])
        st.caption("Best hyperparameters per seed (each used for that seed's CV and final model)")
        st.dataframe(best, hide_index=True)
        seed = st.selectbox("Seed", [m["seed"] for m in tuned], key=f"{key}_opt_seed")
        show_optimization(next(m for m in tuned if m["seed"] == seed), f"{key}_{seed}")


def show_seed_metrics(bundle):
    task = bundle["task"]
    cols = st.columns(len(HEADLINE_METRICS[task]) + 1)
    for c, metric in zip(cols, HEADLINE_METRICS[task]):
        mean, std = seed_stats(bundle, metric)
        c.metric(f"CV {METRIC_LABELS[metric]}", f"{mean:.3f}", f"± {std:.3f} (seed std)", delta_color="off")
    if task == REGRESSION:
        fe = fold_error(bundle["transform"], seed_stats(bundle, "RMSE")[0])
        cols[-1].metric("Typical fold error", f"{fe:.2f}×" if fe else "—")
    else:
        mean, std = seed_stats(bundle, "Accuracy")
        cols[-1].metric("CV Accuracy", f"{mean:.3f}", f"± {std:.3f} (seed std)", delta_color="off")

    st.markdown("**Outcome per random seed** (out-of-fold metrics; last rows are mean and std over seeds)")
    st.dataframe(bundle["seed_table"].astype({"seed": str}).style.format(precision=4), hide_index=True)

    ens = bundle["ensemble_metrics"]
    st.markdown(f"**Ensemble of {len(bundle['members'])} seed models** (OOF predictions averaged over seeds)")
    st.dataframe(pd.DataFrame([{METRIC_LABELS.get(k, k): v for k, v in ens.items()}]).style.format(precision=4),
                 hide_index=True)
    uq = bundle.get("uncertainty_quality") or {}
    if uq:
        text = " · ".join(f"{k}: {v:.3f}" for k, v in uq.items())
        cal = bundle.get("interval_calibration")
        if cal:
            text += (f" · prediction intervals calibrated on OOF errors: mean ± {cal['q']:.2f}·(std + "
                     f"{cal['beta']:.3f})")
        st.caption(f"Uncertainty quality — {text}")


def show_regression_plots(bundle, key):
    tr, tf, target = bundle["training"], bundle["transform"], bundle["target"]
    axis = transform_label(tf, target)
    c1, c2 = st.columns([3, 2])
    lo, hi = np.nanmin([tr.y.min(), tr.oof_mean.min()]), np.nanmax([tr.y.max(), tr.oof_mean.max()])
    fig = px.scatter(tr, x="y", y="oof_mean", error_y="oof_std", color="oof_std", opacity=0.6,
                     hover_data=["y_raw"], color_continuous_scale="Viridis",
                     labels={"y": f"Observed {axis}", "oof_mean": f"Ensemble OOF {axis}", "oof_std": "Seed std"})
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="gray"),
                             showlegend=False))
    c1.plotly_chart(compact_layout(fig, 430, "Observed vs ensemble out-of-fold prediction (bars: seed std)"),
                    width="stretch", key=f"{key}_scatter")
    seeds = bundle["seed_table"]
    per_seed = seeds[~seeds.seed.isin(["mean", "std"])]
    fig = px.strip(per_seed, y="R2", hover_data=["seed"], labels={"R2": "CV R²"})
    fig.add_hline(y=bundle["ensemble_metrics"]["R2"], line_dash="dash", annotation_text="ensemble")
    c2.plotly_chart(compact_layout(fig, 430, "CV R² per seed"), width="stretch", key=f"{key}_seeds")


def show_classification_plots(bundle, key):
    tr = bundle["training"]
    y = tr.y.to_numpy()
    seed_cols = [c for c in tr.columns if c.startswith("oof_seed_")]
    c1, c2, c3 = st.columns(3)

    fig = go.Figure()
    for col in seed_cols:
        fpr, tpr, _ = roc_curve(y, tr[col])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", opacity=0.4, name=f"seed {col[9:]}"))
    fpr, tpr, _ = roc_curve(y, tr.oof_mean)
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(width=3, color="black"), name="ensemble"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"),
                             showlegend=False))
    fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
    c1.plotly_chart(compact_layout(fig, 380, "ROC (OOF) per seed + ensemble"), width="stretch", key=f"{key}_roc")

    frac, mean_p = calibration_curve(y, tr.oof_mean, n_bins=10, strategy="quantile")
    fig = go.Figure([
        go.Scatter(x=mean_p, y=frac, mode="lines+markers", name="ensemble"),
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), showlegend=False),
    ])
    fig.update_layout(xaxis_title="Mean predicted P", yaxis_title="Observed positive fraction")
    c2.plotly_chart(compact_layout(fig, 380, "Calibration (OOF)"), width="stretch", key=f"{key}_cal")

    neg, pos = explainer.class_names(bundle)
    hist = pd.DataFrame({"P(positive)": tr.oof_mean, "Observed": np.where(y == 1, pos, neg)})
    fig = px.histogram(hist, x="P(positive)", color="Observed", nbins=30, barmode="overlay", opacity=0.6)
    c3.plotly_chart(compact_layout(fig, 380, "OOF probability by observed class"), width="stretch",
                    key=f"{key}_hist")

    conf = np.maximum(tr.oof_mean, 1 - tr.oof_mean)
    votes = tr[seed_cols].to_numpy() >= 0.5
    predicted = tr.oof_mean.to_numpy() >= 0.5
    agreement = (votes == predicted[:, None]).mean(axis=1)
    level = [explainer.confidence_level(c, a, "In domain") for c, a in zip(conf, agreement)]
    by_level = (pd.DataFrame({"Confidence level": level, "correct": predicted.astype(int) == y})
                .groupby("Confidence level")["correct"].agg(["size", "mean"])
                .reindex(["High", "Medium", "Low"]).dropna()
                .rename(columns={"size": "compounds", "mean": "OOF accuracy"}))
    st.caption("How reliable are the confidence levels? Out-of-fold accuracy per level (training compounds):")
    st.dataframe(by_level.style.format({"OOF accuracy": "{:.3f}"}))


def show_consensus_components(bundle):
    primary = PRIMARY_METRIC[bundle["task"]]
    col = f"Ensemble OOF {METRIC_LABELS[primary]}"
    rows = [{"component": c["name"], "weight": c["weight"], "features": c["features"], "seeds": c["n_seeds"],
             col: c["ensemble_metrics"][primary]} for c in bundle["components"]]
    rows.append({"component": "Consensus", "weight": 1.0, "features": "", "seeds": len(bundle["members"]),
                 col: bundle["ensemble_metrics"][primary]})
    st.markdown(f"**Components** ({bundle['weighting'].lower()} weights)")
    st.dataframe(pd.DataFrame(rows).style.format({"weight": "{:.3f}", col: "{:.4f}"}), hide_index=True)


def show_training_result(path):
    bundle = get_bundle(path)
    st.markdown(f"#### ✅ {bundle['target']} → `{path.name}`")
    st.caption(model_caption(bundle))
    r = bundle["data_report"]
    extra = f" · {r['positives']:,} positive / {r['negatives']:,} negative" if "positives" in r else ""
    st.caption(f"{r['rows_with_value']:,} rows with values · {r['invalid_smiles']} invalid SMILES · "
               f"{r['replicates_merged']} replicates merged · {r['unique_structures']:,} unique structures{extra} · "
               f"seeds {', '.join(map(str, bundle['seeds']))}")
    if bundle["algorithm"] == trainer.CONSENSUS:
        show_consensus_components(bundle)
    show_seed_metrics(bundle)
    if is_clf(bundle):
        show_classification_plots(bundle, path.name)
    else:
        show_regression_plots(bundle, path.name)
    show_optuna_section(bundle, path.name)


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("✨ Glow display")
    scheme = st.selectbox("Colours", list(explainer.COLOUR_SCHEMES))
    st.markdown(explainer.colour_bar_html(scheme, "lowers property", "raises property"), unsafe_allow_html=True)
    st.session_state["glow"] = {
        "scheme": scheme,
        "scale_mode": st.radio(
            "Colour intensity", ["Per molecule", "Model-wide (comparable)"],
            help="Per molecule: strongest atom always saturates. Model-wide: intensity is relative to "
                 "typical contributions across the training set, so weak effects look weak.",
        ),
        "glow_width": st.slider("Glow width", 0.25, 0.8, 0.45, 0.05),
        "contours": st.slider("Contour lines", 0, 10, 0),
        "width": st.slider("Image width (px)", 350, 900, 520, 10),
        "atom_indices": st.checkbox("Show atom indices"),
    }
    st.divider()
    st.metric("Saved models", len(list_models()))
    st.caption("Contributions are in score space: the transformed value for regression, log-odds for "
               "classification. Both are monotonic, so 'raises' means raises the property / probability.")

st.title(f"🧪 {APP_NAME}")
st.caption("Predict ADMET properties for your molecules (SMILES, SDF, TXT or sketched) with trained models. "
           "Build and manage in-house models in the second tab.")

tab_predict, tab_build, tab_pka, tab_insights, tab_library = st.tabs(
    ["🔮 Predict", "🛠️ Build models", "⚗️ pKa-Bench", "🧩 Fragment insights", "📚 Model library"]
)

# ---------------------------------------------------------------- build

def target_config(train_df, target):
    """Task + transform / class rule widgets for one property. Returns a dict for trainer.train"""
    col = train_df[target]
    suggested_task = trainer.suggest_task(col)
    row = st.columns([1.2, 1, 1])
    task = row[0].radio(f"**{target}**", [REGRESSION, CLASSIFICATION],
                        index=[REGRESSION, CLASSIFICATION].index(suggested_task), horizontal=True,
                        key=f"task_{target}", format_func=str.capitalize)

    if task == REGRESSION:
        y = pd.to_numeric(col, errors="coerce").dropna()
        if len(y) < 10:
            row[0].error("Fewer than 10 numeric values: use classification")
            return None
        suggested = suggest_transform(y, target)
        transform = row[0].selectbox("Transform", TRANSFORMS, index=TRANSFORMS.index(suggested),
                                     key=f"tf_{target}", help=f"Suggested: {suggested}")
        row[0].caption(f"n={len(y):,} · min {y.min():.3g} · max {y.max():.3g} · skew {y.skew():.2f} · "
                       f"suggested **{suggested}**")
        fig = px.histogram(y, nbins=40)
        fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
        row[1].plotly_chart(compact_layout(fig, 180, "Raw"), width="stretch", key=f"hraw_{target}")
        try:
            validate_transform(transform, y)
            fig = px.histogram(forward_transform(transform, y), nbins=40)
            fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
            row[2].plotly_chart(compact_layout(fig, 180, transform_label(transform, "y")), width="stretch",
                                key=f"htf_{target}")
        except ValueError as e:
            row[2].error(str(e))
        return {"task": REGRESSION, "transform": transform}

    values = col.dropna()
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or values.nunique() <= 10:
        labels = sorted(values.astype(str).unique())
        default = next((i for i, l in enumerate(labels)
                        if l.lower() in ("1", "1.0", "true", "yes", "active", "positive")), len(labels) - 1)
        positive = row[0].selectbox("Positive class", labels, index=default, key=f"pos_{target}")
        rule = {"type": "labels", "positive": positive}
        if len(labels) == 2:
            rule["negative"] = next(l for l in labels if l != positive)
    else:
        c1, c2 = row[0].columns(2)
        threshold = c1.number_input("Threshold", value=float(numeric.median()), key=f"thr_{target}",
                                    format="%.4g")
        side = c2.radio("Positive if", ["above", "below"], key=f"side_{target}", horizontal=True)
        rule = {"type": "threshold", "threshold": threshold, "positive_if": side}
        fig = px.histogram(numeric, nbins=40)
        fig.add_vline(x=threshold, line_dash="dash", line_color="red")
        fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
        row[1].plotly_chart(compact_layout(fig, 180, "Values and threshold"), width="stretch",
                            key=f"hthr_{target}")
    labels01 = trainer.apply_class_rule(col, rule).dropna()
    n_pos = int(labels01.sum())
    row[0].caption(f"Positive = {trainer.describe_class_rule(target, rule)} · "
                   f"{n_pos:,} positive / {len(labels01) - n_pos:,} negative "
                   f"({n_pos / max(len(labels01), 1):.0%} positive)")
    balance = pd.DataFrame({"class": ["positive", "negative"], "n": [n_pos, len(labels01) - n_pos]})
    fig = px.bar(balance, x="class", y="n", color="class")
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
    row[2].plotly_chart(compact_layout(fig, 180, "Class balance"), width="stretch", key=f"hbal_{target}")
    if n_pos == 0 or n_pos == len(labels01):
        row[0].error("Only one class: adjust the rule")
        return None
    return {"task": CLASSIFICATION, "class_rule": rule}


def hyperparameter_inputs(algorithm):
    """Manual hyperparameter widgets for one algorithm. Returns params for trainer.train"""
    d, k = trainer.DEFAULT_PARAMS[algorithm], f"hp_{slug(algorithm)}"
    if algorithm == trainer.GP:
        st.caption("Kernel variance and noise are fitted by maximum marginal likelihood: nothing to set.")
        return {}
    if algorithm == trainer.MPNN:
        return {
            "epochs": st.number_input("Epochs", 5, 300, d["epochs"], 5, key=f"{k}_epochs"),
            "depth": st.number_input("Message-passing steps", 2, 8, d["depth"], key=f"{k}_depth"),
            "hidden": st.number_input("Hidden size", 50, 1200, d["hidden"], 50, key=f"{k}_hidden"),
            "ffn_hidden": st.number_input("FFN hidden size", 50, 1200, d["ffn_hidden"], 50, key=f"{k}_ffn_hidden"),
            "ffn_layers": st.number_input("FFN layers", 1, 4, d["ffn_layers"], key=f"{k}_ffn_layers"),
            "dropout": st.number_input("Dropout", 0.0, 0.5, d["dropout"], 0.05, key=f"{k}_dropout"),
            "batch_size": st.number_input("Batch size", 16, 256, d["batch_size"], 16, key=f"{k}_batch"),
        }
    params = {"n_estimators": st.number_input("Trees", 50, 3000, d["n_estimators"], 50, key=f"{k}_trees")}
    if algorithm == "Random Forest":
        depth = st.number_input("Max depth (0 = unlimited)", 0, 100, 0, key=f"{k}_depth")
        params["max_depth"] = depth or None
    else:
        params["max_depth"] = st.number_input("Max depth (-1 = unlimited, LightGBM)", -1, 20, d["max_depth"],
                                              key=f"{k}_depth")
        params["learning_rate"] = st.number_input("Learning rate", 0.005, 0.5, d["learning_rate"], 0.005,
                                                  format="%.3f", key=f"{k}_lr")
    return params


with tab_build:
    src_col, _ = st.columns([2, 1])
    with src_col:
        uploaded = st.file_uploader("Training data (CSV with a SMILES column and one or more property columns)",
                                    type=["csv"])
        use_example = (not uploaded and EXAMPLE_CSV.exists()
                       and st.checkbox(f"Use example data ({EXAMPLE_CSV.name})"))

    train_df = pd.read_csv(uploaded) if uploaded else pd.read_csv(EXAMPLE_CSV) if use_example else None

    if train_df is not None:
        st.success(f"{len(train_df):,} rows · {len(train_df.columns)} columns")
        if uploaded:  # the bundled example set is not displayed
            with st.expander("Preview"):
                st.dataframe(train_df.head(20))

        c1, c2 = st.columns([1, 2])
        smiles_col = c1.selectbox("SMILES column", train_df.columns,
                                  index=list(train_df.columns).index(guess_smiles_column(train_df)))
        candidates = [c for c in train_df.columns if c != smiles_col and train_df[c].notna().sum() >= 10]
        targets = c2.multiselect("Properties to model (one ensemble per property)", candidates,
                                 default=candidates[:1])

        configs = {}
        if targets:
            st.subheader("Task per property")
            st.caption("Regression: models learn the transformed value; predictions are converted back. "
                       "Classification (binary): use a label column or a threshold on a numeric column.")
            for target in targets:
                configs[target] = target_config(train_df, target)

        st.subheader("Model settings")
        s1, s2, s3, s4 = st.columns(4)
        algorithms = s1.multiselect(
            "Algorithms", trainer.ALGORITHMS, default=["XGBoost"],
            help="One ensemble per algorithm. XGBoost/LightGBM support exact TreeSHAP atom maps. "
                 "Gaussian Process: Tanimoto kernel on the fingerprint, with its own predictive uncertainty "
                 f"(up to {trainer.GP_MAX_TRAIN:,} compounds). MPNN: Chemprop graph neural network that learns "
                 "its own features (slower).",
        )
        make_consensus, weighting = False, consensus.WEIGHTINGS[0]
        if len(algorithms) > 1:
            make_consensus = s1.checkbox(
                "Also build a consensus", value=True,
                help="Weighted average of the algorithms' ensembles, saved as an extra model. Its out-of-fold "
                     "metrics come from the components' OOF predictions, so it is evaluated like any other model.",
            )
            if make_consensus:
                weighting = s1.radio("Consensus weights", consensus.WEIGHTINGS, horizontal=True,
                                     help="Optimized: non-negative weights that minimise OOF RMSE (regression) "
                                          "or log loss (classification).")
        split = s1.selectbox("CV split", ["Random", "Scaffold"],
                             help="Scaffold: Bemis-Murcko groups kept together, a harder and more "
                                  "realistic estimate for new chemical series. Classification folds are stratified.")
        cv_folds = s1.slider("CV folds", 3, 10, 5)
        radius = s2.selectbox("Morgan radius", [1, 2, 3], index=1)
        n_bits = s2.selectbox("Fingerprint size", [1024, 2048, 4096], index=1)
        counts = s2.checkbox("Use counts (not bits)", value=True)
        descriptors = s2.checkbox(
            "Add RDKit descriptors (~210)", value=False,
            help="Can improve accuracy, but descriptor effects are whole-molecule and cannot be mapped "
                 "to atoms; the glow then shows only the fingerprint part. Slower to compute.",
        )
        if trainer.GP in algorithms and descriptors:
            s2.caption("The Gaussian Process uses the fingerprint only (descriptors are ignored).")
        if trainer.MPNN in algorithms:
            s2.caption("The MPNN reads the molecular graph and ignores these fingerprint settings.")
        n_seeds = s3.number_input("Random seeds (ensemble size)", 1, 20, 5,
                                  help="Each seed gets its own CV folds, Optuna search and final model. "
                                       "Results are reported per seed with mean ± std, and the seed models "
                                       "form an ensemble whose spread gives prediction uncertainty.")
        first_seed = s3.number_input("First seed", 0, 10_000, 42)
        seeds = [int(first_seed) + i for i in range(int(n_seeds))]
        s3.caption(f"Seeds: {', '.join(map(str, seeds))}")
        if trainer.GP in algorithms:
            s3.caption("The GP is deterministic: seeds only change its CV folds, and its uncertainty comes "
                       "from the GP itself.")

        use_optuna = s4.toggle(
            "Optimize hyperparameters (Optuna)",
            help="Per seed: TPE search minimising inner 3-fold CV RMSE (regression) or log loss "
                 "(classification), with median pruning. Tuning sees all data, so CV is slightly optimistic; "
                 "scaffold split reduces this. The GP fits its own hyperparameters and is not tuned.",
        )
        tune = None
        if use_optuna:
            tune = {"n_trials": s4.number_input("Trials per seed", 5, 500, 30, 5),
                    "timeout": 60 * s4.number_input("Time limit per seed (min)", 1, 240, 10)}
        params = {}
        for algorithm in algorithms:
            replaced = use_optuna and algorithm not in trainer.UNTUNED_ALGORITHMS
            with s4.expander(f"{algorithm} hyperparameters" + (" (tuned by Optuna)" if replaced else "")):
                params[algorithm] = hyperparameter_inputs(algorithm)
        if trainer.MPNN in algorithms and targets:
            n_max = max(int(train_df[t].notna().sum()) for t in targets)
            minutes = 1e-3 * n_max * params[trainer.MPNN]["epochs"] * (cv_folds + 1) * len(seeds) / 60
            minutes *= 1 + (tune["n_trials"] if tune else 0)
            s4.caption(f"MPNN on CPU: roughly {max(1, round(minutes))} min per property"
                       + (" (Optuna time limit applies)" if tune else "") + ".")
        name_prefix = s4.text_input("Model name prefix", value="")

        ready = targets and algorithms and all(configs.get(t) for t in targets)
        label = f"🚀 Train {len(targets)} × {len(algorithms)} × {len(seeds)} seed models" + \
            (" + consensus" if make_consensus else "")
        if ready and st.button(label, type="primary", width="stretch"):
            st.session_state["last_trained"] = []
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for target in targets:
                cfg = configs[target]
                trained = {}
                for algorithm in algorithms:
                    bar = st.progress(0.0, text=f"{target} · {algorithm}: starting")
                    try:
                        bundle = trainer.train(
                            train_df, smiles_col, target, algorithm,
                            {"radius": radius, "n_bits": n_bits, "counts": counts, "descriptors": descriptors},
                            task=cfg["task"], transform=cfg.get("transform", "None"),
                            class_rule=cfg.get("class_rule"), params=params[algorithm], cv_folds=cv_folds,
                            split=split, seeds=seeds, tune=tune,
                            progress=lambda f, msg, t=f"{target} · {algorithm}": bar.progress(f, text=f"{t}: {msg}"),
                        )
                    except Exception as e:
                        bar.empty()
                        st.error(f"{target} ({algorithm}): {e}")
                        continue
                    path = save_bundle(bundle, name_prefix + target, stamp)
                    trained[path] = bundle
                    st.session_state["last_trained"].append(str(path))
                    bar.empty()

                if make_consensus and len(trained) > 1:
                    bar = st.progress(0.0, text=f"{target} · consensus")
                    try:
                        bundle = consensus.build_consensus(
                            list(trained.values()), weighting, files=[p.stem for p in trained],
                            progress=lambda f, msg, t=target: bar.progress(f, text=f"{t} · consensus: {msg}"),
                        )
                        path = save_bundle(bundle, name_prefix + target, stamp)
                        st.session_state["last_trained"].append(str(path))
                    except Exception as e:
                        st.error(f"{target} (consensus): {e}")
                    bar.empty()

        for path in st.session_state.get("last_trained", []):
            if Path(path).exists():
                show_training_result(Path(path))
    else:
        st.info("Upload a CSV to start. Any column can be modelled as regression or classification.")

# ---------------------------------------------------------------- predict

def prediction_summary(bundle, pred, container):
    """Headline numbers with uncertainty for one compound"""
    target = bundle["target"]
    if is_clf(bundle):
        neg, pos = explainer.class_names(bundle)
        container.metric(f"P({target} {pos})" if bundle["class_rule"]["type"] == "threshold" else f"P({pos})",
                         f"{pred['P(positive)']:.3f}", f"± {pred['P std']:.3f} (seed std)", delta_color="off")
        container.caption(f"95% range over seeds: {pred['P lower 95%']:.3f} – {pred['P upper 95%']:.3f}")
        c1, c2, c3 = container.columns(3)
        c1.metric("Predicted class", pred["Predicted class"])
        c2.metric("Confidence", f"{pred['Confidence']:.2f}")
        c3.metric("Seed agreement", f"{pred['Agreement']:.0%}")
        level = pred["Confidence level"]
        colour = {"High": "green", "Medium": "orange", "Low": "red"}[level]
        container.markdown(f"Confidence level: :{colour}[**{level}**]")
    else:
        container.metric(f"Predicted {target}", f"{pred['Prediction']:.4g}")
        container.caption(f"95% prediction interval: {pred['Lower 95%']:.4g} – {pred['Upper 95%']:.4g} · "
                          f"std {pred['Std (model space)']:.3f} ({transform_label(bundle['transform'], target)})")


@st.cache_data(show_spinner=False, max_entries=512)
def pka_summary(smiles_list, ph):
    return pka_plugin.summarize(list(smiles_list), ph)


@st.cache_data(show_spinner=False, max_entries=256)
def pka_sites(smiles, ph):
    return pka_plugin.predict([smiles], ph)


@st.cache_data(show_spinner=False, max_entries=256)
def pka_image(smiles):
    return pka_plugin.site_image(smiles)


def show_pka(smiles, key):
    """pKa / ionization panel from the pKa-Bench plug-in (prediction only)"""
    ok, msg = pka_plugin.available()
    if not ok:
        st.caption(f"⚗️ pKa plug-in: {msg}")
        return
    with st.expander(f"⚗️ pKa & ionization ({pka_plugin.NAME} plug-in)", expanded=True):
        ph = st.number_input("pH", 0.0, 14.0, 7.4, 0.1, key=f"{key}_pka_ph")
        with st.spinner("Predicting pKa ..."):
            s = pka_summary((smiles,), ph).iloc[0]
        if s["error"]:
            st.warning(f"pKa prediction failed: {s['error']}")
            return
        left, right = st.columns([3, 2])
        with left:
            png = pka_image(smiles)
            if png:
                st.image(png)
            st.caption("Macro pKa at the dominant ionizing atom · red = acidic group, blue = basic group")
        with right:
            fmt = lambda v: "—" if pd.isna(v) else f"{v:.2f}"
            q = int(s["dominant charge"])
            st.metric(f"Ionization class at pH {ph:g}", f"{s['charge class']} ({q:+d})" if q else s["charge class"],
                      f"{s['dominant charge %']:.1f}% of molecules", delta_color="off")
            c1, c2 = st.columns(2)
            c1.metric("Most acidic pKa", fmt(s["most acidic pKa"]))
            c2.metric("Most basic pKa", fmt(s["most basic pKa"]))
            c1.metric(f"Fraction neutral at pH {ph:g}", f"{100 * s['fraction uncharged']:.1f}%")
            c2.metric("pKa ensemble spread", fmt(s["max pKa std"]))
            sim = s["similarity to pKa training"]
            if not pd.isna(sim):
                st.metric("Similarity to pKa training set", f"{sim:.2f}", s["pKa domain"],
                          delta_color="normal" if s["pKa domain"] == "In domain" else "inverse")
        sites = pka_sites(smiles, ph)
        if len(sites):
            st.dataframe(sites[["atom", "transition", "pka", "std", "type"]].rename(
                columns={"pka": "pKa", "std": "± (ensemble std)"}), hide_index=True,
                column_config={"pKa": st.column_config.NumberColumn(format="%.2f"),
                               "± (ensemble std)": st.column_config.NumberColumn(format="%.2f")})
        info = pka_plugin.model_info()
        st.caption(f"{info['name']} · {info['n_models']} models · benchmark MAE ≈ 0.8 log units on unseen "
                   "compounds. Prediction only: pKa models are built in the separate pKa project. "
                   "Species and speciation curves are in the ⚗️ pKa-Bench tab.")


def show_single(paths, smiles, key):
    """Prediction + glowing molecule for one compound across one or more models"""
    mol = standardize(smiles)
    if mol is None:
        st.error("Could not parse SMILES")
        return

    bundles = {p: get_bundle(p) for p in paths}
    c1, c2, c3 = st.columns([2, 1, 2])
    focus = c1.selectbox("Explain with model", paths, format_func=model_label, key=f"{key}_focus") \
        if len(paths) > 1 else paths[0]
    bundle = bundles[focus]
    seeds = [m["seed"] for m in bundle["members"]]
    view = c2.selectbox("Glow from", ["Ensemble mean"] + [f"Seed {s}" for s in seeds], key=f"{key}_member")
    member = None if view == "Ensemble mean" else seeds.index(int(view.split()[1]))
    with c3:
        method = pick_method(bundle, f"{key}_method")
    exp = explainer.explain_mol(bundle, mol, method, member)
    preds, _ = explainer.predict(bundle, [smiles], per_seed=True)
    pred = preds.iloc[0]

    frag_key, bit_key = f"{key}_frag_sel", f"{key}_bit_sel"
    highlight = None
    for tbl_key, table in ((frag_key, exp.fragments), (bit_key, exp.bits)):
        sel = st.session_state.get(tbl_key)
        rows = sel.selection.rows if sel is not None else []
        if rows and rows[0] < len(table):
            highlight = table.iloc[rows[0]]["atoms"]

    with st.expander("🔮 Prediction & glowing molecule", expanded=True):
        left, right = st.columns([3, 2])
        with left:
            st.image(render_glow(focus, exp, highlight=highlight))
            st.markdown(explainer.colour_bar_html(glow_settings().get("scheme", next(iter(explainer.COLOUR_SCHEMES))),
                                                  *raise_lower_labels(bundle)), unsafe_allow_html=True)
            st.caption(f"{view} · {method} · {model_caption(bundle)}")
        with right:
            prediction_summary(bundle, pred, st)
            sim = pred["Max similarity to training"]
            # similarity only: training structures and their measured values are never shown
            st.metric("Similarity to training set (Tanimoto)", f"{sim:.2f}", pred["Domain"],
                      delta_color="normal" if pred["Domain"] == "In domain" else "inverse")

            seed_cols = [c for c in preds.columns if c.startswith("Seed ")]
            per_seed = pd.DataFrame({"seed": [c.split()[1] for c in seed_cols], "value": pred[seed_cols].astype(float).values})
            fig = px.bar(per_seed, x="seed", y="value")
            if is_clf(bundle):
                fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
                fig.update_yaxes(range=[0, 1], title="P(positive)")
            else:
                fig.add_hline(y=pred["Prediction"], line_dash="dash", annotation_text="ensemble")
                fig.update_yaxes(title=bundle["target"])
            st.plotly_chart(compact_layout(fig, 220, "Prediction per seed model"), width="stretch", key=f"{key}_seeds")

    show_pka(smiles, key)

    if exp.decomposition:
        with st.expander("📊 Score breakdown", expanded=True):
            st.caption(f"{trainer.score_label(bundle)}, mean over "
                       f"{len(exp.member_scores)} model{'s' if len(exp.member_scores) > 1 else ''}")
            dec = pd.DataFrame({"part": list(exp.decomposition), "value": list(exp.decomposition.values())})
            fig = go.Figure(go.Waterfall(
                x=dec["part"].tolist() + ["Score"], y=dec["value"].tolist() + [0],
                measure=["absolute"] + ["relative"] * (len(dec) - 1) + ["total"],
                text=[f"{v:+.3f}" for v in dec["value"]] + [f"{exp.prediction:.3f}"],
            ))
            st.plotly_chart(compact_layout(fig, 260), width="stretch", key=f"{key}_wf")

    if len(paths) > 1:
        with st.expander("🧪 All selected models (ensemble-mean glow)", expanded=True):
            cols = st.columns(min(3, len(paths)))
            for i, p in enumerate(paths):
                b = bundles[p]
                m = method if method in explainer.available_methods(b) else explainer.available_methods(b)[0]
                e = explainer.explain_mol(b, mol, m)
                pr = explainer.predict(b, [smiles])[0].iloc[0]
                text = f"P = {pr['P(positive)']:.2f} ± {pr['P std']:.2f} · {pr['Predicted class']} ({pr['Confidence level']})" \
                    if is_clf(b) else f"{pr['Prediction']:.4g} [{pr['Lower 95%']:.3g} – {pr['Upper 95%']:.3g}]"
                with cols[i % len(cols)]:
                    st.image(render_glow(p, e, size=(360, 260)))
                    st.caption(f"**{b['target']}** {text} · {m}")

    with st.expander("🧩 Fragment contributions", expanded=True):
        st.caption("Select a row to outline it on the structure. "
                   "`std` = spread across seed models (small = robust attribution).")
        number = st.column_config.NumberColumn(format="%+.4f")
        f1, f2 = st.columns(2)
        with f1:
            st.caption("BRICS building blocks (sum of atom weights)")
            st.dataframe(exp.fragments.drop(columns="atoms"), hide_index=True, on_select="rerun",
                         selection_mode="single-row", key=frag_key, column_config={"contribution": number})
        with f2:
            st.caption("Morgan environments present in the molecule")
            if len(exp.bits):
                st.dataframe(exp.bits.drop(columns="atoms"), hide_index=True, on_select="rerun",
                             selection_mode="single-row", key=bit_key, column_config={"contribution": number})

    with st.expander("⚛️ Per-atom weights"):
        atoms = pd.DataFrame({
            "atom": range(mol.GetNumAtoms()),
            "symbol": [a.GetSymbol() for a in mol.GetAtoms()],
            "weight": exp.atom_weights,
            "std across seeds": exp.atom_std,
        })
        st.dataframe(atoms, hide_index=True)
        st.download_button("Download atom weights (CSV)", atoms.to_csv(index=False), "atom_weights.csv",
                           key=f"{key}_dl_atoms")


# ---------------------------------------------------------------- predict helpers

CATEGORY_FILE = MODELS_DIR / "admet_categories.json"


@st.cache_data(show_spinner=False, max_entries=4096)
def structure_url(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    buf = io.BytesIO()
    Draw.MolToImage(mol, size=(180, 120)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def latest_per_property(models):
    """Newest saved model for each property (models are listed newest first)"""
    latest = {}
    for p in models:
        latest.setdefault(get_bundle(p)["target"], p)
    return latest


# ---------------------------------------------------------------- predict

# Layout of the property cards, as in the ADMET-AI style report: three columns, two rows
BUCKET_LAYOUT = [["Physicochemical", "A", "D"], ["M", "E", "T"]]
TABLE_CSS = (
    "<style>"
    "table.admet{width:100%;border-collapse:collapse;font-size:0.85rem;margin-bottom:6px}"
    "table.admet th{background:#8c8c8c;color:#fff;font-weight:600;padding:5px 6px;text-align:center}"
    "table.admet td{border:1px solid #d9d9d9;padding:4px 6px;text-align:center;color:#111}"
    "table.admet tr:nth-child(even) td{background:#f4f4f4}"
    "table.admet td:first-child{font-weight:600;text-align:left}"
    "</style>"
)


def esc(text):
    return html.escape("" if text is None else str(text))


def parse_text_molecules(text):
    """(SMILES, name) per line: SMILES, optionally followed by a name. Blank lines and # comments are skipped"""
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        records.append((parts[0], parts[1].strip() if len(parts) > 1 else ""))
    return records


def read_sdf(data):
    records = []
    for i, mol in enumerate(Chem.ForwardSDMolSupplier(io.BytesIO(data))):
        if mol is None:
            records.append((None, f"record {i + 1}"))
            continue
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
        records.append((Chem.MolToSmiles(mol), name or f"record {i + 1}"))
    return records


def read_csv_records(data):
    df = pd.read_csv(io.BytesIO(data), dtype=str)
    scol = guess_smiles_column(df)
    others = [c for c in df.columns if c != scol]
    names = df[others[0]].fillna("") if others else pd.Series([""] * len(df))
    return [(None if pd.isna(s) else str(s), str(n)) for s, n in zip(df[scol], names)]


def read_upload(up):
    data, name = up.getvalue(), up.name.lower()
    if name.endswith((".sdf", ".sd")):
        return read_sdf(data)
    if name.endswith(".csv"):
        return read_csv_records(data)
    return parse_text_molecules(data.decode("utf-8", errors="replace"))


def physchem_rows(mol):
    """(label, display value, units, numeric value) computed by RDKit"""
    mw, logp = Descriptors.MolWt(mol), Descriptors.MolLogP(mol)
    hba, hbd = rdMolDescriptors.CalcNumHBA(mol), rdMolDescriptors.CalcNumHBD(mol)
    tpsa, qed = rdMolDescriptors.CalcTPSA(mol), QED.qed(mol)
    lipinski = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    stereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    return [
        ("Molecular weight", f"{mw:.2f}", "Dalton", mw),
        ("LogP", f"{logp:.2f}", "log-ratio", logp),
        ("Hydrogen bond acceptors", str(hba), "#", hba),
        ("Hydrogen bond donors", str(hbd), "#", hbd),
        ("Lipinski rule of 5 violations", str(lipinski), "# of 4", lipinski),
        ("Quantitative estimate of druglikeness (QED)", f"{qed:.2f}", "-", qed),
        ("Stereo centres", str(stereo), "#", stereo),
        ("Topological polar surface area", f"{tpsa:.2f}", "Å²", tpsa),
    ]


def pka_rows(s, ph):
    fmt = lambda v: "–" if pd.isna(v) else f"{v:.2f}"
    return [
        ("pKa, most acidic", fmt(s["most acidic pKa"]), "pKa", s["most acidic pKa"]),
        ("pKa, most basic", fmt(s["most basic pKa"]), "pKa", s["most basic pKa"]),
        (f"Ionization class, pH {ph:g}", f"{s['charge class']} ({s['dominant charge %']:.0f}%)",
         "% of molecules", s["dominant charge %"]),
        (f"Uncharged, pH {ph:g}", f"{100 * s['fraction uncharged']:.1f}", "%", 100 * s["fraction uncharged"]),
    ]


def model_row(bundle, row, label, overrides):
    """One prediction for the property cards: display strings plus numbers for the CSV"""
    prop = bundle["target"]
    if is_clf(bundle):
        _, pos = explainer.class_names(bundle)
        return dict(
            bucket=admet.category(prop, overrides), prop=label,
            pred=f"{row['Predicted class']} · {row['P(positive)']:.2f}",
            interval=f"P {row['P lower 95%']:.2f} – {row['P upper 95%']:.2f}",
            domain=row["Domain"], units=f"P({pos})",
            tip=f"Confidence {row['Confidence level']} · seed agreement {row['Agreement']:.0%}",
            cls=row["Predicted class"], num=row["P(positive)"], lo=row["P lower 95%"], hi=row["P upper 95%"],
            sim=row["Max similarity to training"],
        )
    units = transform_label(bundle["transform"], prop) if bundle["transform"] != "None" else "–"
    return dict(
        bucket=admet.category(prop, overrides), prop=label,
        pred=f"{row['Prediction']:.4g}",
        interval=f"{row['Lower 95%']:.4g} – {row['Upper 95%']:.4g}",
        domain=row["Domain"], units=units,
        tip=f"Std {row['Std (model space)']:.3f} in model space",
        cls="", num=row["Prediction"], lo=row["Lower 95%"], hi=row["Upper 95%"],
        sim=row["Max similarity to training"],
    )


def run_prediction(records, paths, add_pka, ph, overrides):
    """One result per input record: RDKit descriptors, pKa, then every chosen model"""
    results = []
    for raw, name in records:
        mol = standardize(raw) if isinstance(raw, str) else None
        results.append(dict(name=name, smiles=raw or "", mol=mol,
                            error=None if mol is not None else "Could not parse SMILES",
                            physchem=physchem_rows(mol) if mol is not None else [], props=[]))
    ok = [r for r in results if r["mol"] is not None]
    if not ok:
        return results
    smiles = [Chem.MolToSmiles(r["mol"]) for r in ok]

    if add_pka:
        pk = pka_summary(tuple(smiles), ph)
        for r, (_, s) in zip(ok, pk.iterrows()):
            if not s["error"]:
                r["physchem"] += pka_rows(s, ph)

    used = set()
    for p in paths:
        b = get_bundle(p)
        label = b["target"] if b["target"] not in used else f"{b['target']} [{p.stem}]"
        used.add(b["target"])
        out, _ = explainer.predict(b, smiles)
        for r, (_, row) in zip(ok, out.iterrows()):
            if row["Parsed"]:
                r["props"].append(model_row(b, row, label, overrides))
    return results


def summary_table(valid):
    rows = []
    for r in valid:
        row = {"Name": r["name"], "SMILES": r["smiles"]}
        for label, _, _, num in r["physchem"]:
            row[f"Physicochemical · {label}"] = num
        for m in r["props"]:
            key = f"{admet.CATEGORIES[m['bucket']][0]} · {m['prop']}"
            row[key] = m["num"]
            row[key + " low 95%"] = m["lo"]
            row[key + " high 95%"] = m["hi"]
            if m["cls"]:
                row[key + " class"] = m["cls"]
        rows.append(row)
    return pd.DataFrame(rows)


def html_table(title, colour, header, rows):
    head = "".join(f"<th>{esc(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return (f'<div style="color:{colour};font-size:1.15rem;font-weight:500;margin:6px 0 4px 0">{esc(title)}</div>'
            f'<table class="admet"><tr>{head}</tr>{body}</table>')


# Descriptors kept in the CSV but not shown in the Physicochemical table
PHYSCHEM_HIDDEN = {
    "Molecular weight", "LogP", "Hydrogen bond acceptors", "Hydrogen bond donors",
    "Lipinski rule of 5 violations", "Topological polar surface area", "Stereo centres",
}


def bucket_html(letter, res, grouped):
    if letter == "Physicochemical":
        if not res["physchem"]:
            return ""
        rows = [[esc(label), f"<b>{esc(disp)}</b>", esc(units)] for label, disp, units, _ in res["physchem"]
                if label not in PHYSCHEM_HIDDEN]
        if not rows:
            return ""
        return html_table("Physicochemical", "#4a6fd1", ["Property", "Value", "Units"], rows)
    items = grouped.get(letter, [])
    if not items:
        return ""
    rows = []
    for m in items:
        colour = "#2e7d32" if str(m["domain"]).lower().startswith("in") else "#e65100"
        rows.append([
            f'<span title="{esc(m["tip"])}">{esc(m["prop"])}</span>',
            f"<b>{esc(m['pred'])}</b>",
            esc(m["interval"]),
            f'<span style="color:{colour}">{esc(m["domain"])}</span>',
            esc(m["units"]),
        ])
    return html_table(admet.CATEGORIES[letter][0], admet.CATEGORIES[letter][1],
                      ["Property", "Prediction", "95% range", "Domain", "Units"], rows)


def render_compound(res):
    grouped = {}
    for m in res["props"]:
        grouped.setdefault(m["bucket"], []).append(m)
    c1, c2 = st.columns([1, 3])
    with c1:
        st.image(Draw.MolToImage(res["mol"], size=(300, 220)))
    with c2:
        st.markdown(f"**{res['name'] or 'Compound'}**")
        st.code(res["smiles"], language=None)
        st.caption(f"{len(res['props'])} model prediction(s) · {len(res['physchem'])} physicochemical value(s)")
    for layout_row in BUCKET_LAYOUT:
        for col, letter in zip(st.columns(3), layout_row):
            with col:
                block = bucket_html(letter, res, grouped)
                if block:
                    st.markdown(block, unsafe_allow_html=True)
    if grouped.get("Other"):
        st.markdown(bucket_html("Other", res, grouped), unsafe_allow_html=True)
    st.caption("Prediction: regression = value with 95% prediction interval; classification = predicted class · "
               "P(positive) with 95% range over seed models. Domain: In domain = close to the training set. "
               "Hover a property name for its uncertainty.")


def ad_html(res):
    """Max Tanimoto similarity of each query to its nearest training molecule, with the domain label"""
    rows = []
    for m in res["props"]:
        if m.get("sim") is None or pd.isna(m["sim"]):
            continue
        colour = {"In domain": "#2e7d32", "Borderline": "#e65100"}.get(m["domain"], "#c62828")
        rows.append([esc(m["prop"]), f"<b>{m['sim']:.2f}</b>",
                     f'<span style="color:{colour}">{esc(m["domain"])}</span>'])
    if not rows:
        return ""
    return html_table("Applicability domain", "#4a6fd1",
                      ["Model", "Highest Tanimoto similarity to a training molecule", "Domain"], rows) + (
        '<p class="note">Morgan fingerprint (radius 2, 2048 bits). In domain: ≥ 0.60 · Borderline: 0.40–0.60 · '
        'Out of domain: &lt; 0.40.</p>')


def compound_report(res):
    """Single self-contained HTML page for one compound: structure, physchem, applicability domain, cards"""
    buf = io.BytesIO()
    Draw.MolToImage(res["mol"], size=(300, 220)).save(buf, "PNG")
    img = base64.b64encode(buf.getvalue()).decode()
    grouped = {}
    for m in res["props"]:
        grouped.setdefault(m["bucket"], []).append(m)
    # Physicochemical is already the table above, so it is not repeated as a card
    cards = "".join(f'<div>{bucket_html(letter, res, grouped)}</div>'
                    for row in BUCKET_LAYOUT for letter in row if letter != "Physicochemical")
    name = res["name"] or "Compound"
    extra = bucket_html("Other", res, grouped) if grouped.get("Other") else ""
    css = ("body{font-family:Arial,sans-serif;margin:24px;color:#111}"
           ".head{display:flex;gap:20px;align-items:center;margin-bottom:12px}"
           ".grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}"
           ".grid>div{min-width:0;overflow-wrap:anywhere}"
           ".note{color:#555;font-size:0.8rem}"
           "@media print{.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}")
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        f"<title>{esc(name)} · ADMET report</title><style>{css}</style>{TABLE_CSS}</head><body>"
        f'<div class="head"><img src="data:image/png;base64,{img}" width="300">'
        f'<div><h2 style="margin:0 0 6px 0">{esc(name)}</h2><code>{esc(res["smiles"])}</code>'
        f'<p class="note">Generated {datetime.now():%Y-%m-%d %H:%M} · {len(res["props"])} model prediction(s)</p>'
        "</div></div>"
        f'{bucket_html("Physicochemical", res, grouped)}'
        f'{ad_html(res)}'
        f'<h3 style="margin-top:18px">Predictions</h3><div class="grid">{cards}</div>{extra}'
        '<p class="note">Prediction: regression = value with 95% prediction interval; classification = predicted class · '
        "P(positive) with 95% range over seed models. Domain: In domain = close to the training set. "
        "Domain uses the highest Tanimoto similarity between the query and any single training molecule.</p>"
        "</body></html>"
    )


with tab_predict:
    st.markdown(TABLE_CSS, unsafe_allow_html=True)
    pka_ok, pka_msg = pka_plugin.available()
    models = list_models()
    latest = latest_per_property(models)
    overrides = admet.load_overrides(CATEGORY_FILE)

    st.subheader("1 · Molecules")
    mode = st.radio("Input", ["Paste SMILES / TXT", "Upload SDF, TXT, SMILES or CSV", "Sketch"],
                    horizontal=True, key="pred_mode")
    records = []
    if mode == "Paste SMILES / TXT":
        example = "\n".join(f"{s} {n}" for n, s in PROFILE_EXAMPLES.items())
        text = st.text_area("One molecule per line: SMILES, optionally followed by a name", example,
                            height=150, key="pred_text")
        records = parse_text_molecules(text)
    elif mode.startswith("Upload"):
        up = st.file_uploader("SDF, TXT (one SMILES per line), SMI or CSV (SMILES column)",
                              type=["sdf", "sd", "txt", "smi", "csv"], key="pred_file")
        if up:
            records = read_upload(up)
            st.caption(f"{len(records):,} molecule(s) read from {up.name}")
    elif st_ketcher is None:
        st.warning("Sketching needs the `streamlit-ketcher` package: `pip install streamlit-ketcher`.")
    else:
        sketch_name = st.text_input("Name for the sketch", "sketch", key="pred_sketch_name")
        drawn = st_ketcher(height=420, key="pred_sketch")
        if drawn and drawn.strip():
            records = [(drawn.strip(), sketch_name)]

    st.subheader("2 · Models and options")
    if not models and not pka_ok:
        st.info("No models yet. Build in-house models in the **🛠️ Build models** tab.")
    elif not models:
        st.info("No models yet. Build in-house models in the **🛠️ Build models** tab. pKa is still available.")
    m1, m2 = st.columns([3, 1])
    chosen = m1.multiselect("Models (newest per property)", list(latest.values()),
                            default=list(latest.values()), format_func=model_label, key="pred_models")
    add_pka = m2.checkbox(f"pKa ({pka_plugin.NAME})", value=pka_ok, disabled=not pka_ok, help=pka_msg,
                          key="pred_pka")
    ph = m2.number_input("pH", 0.0, 14.0, 7.4, 0.1, key="pred_ph") if add_pka else 7.4

    with st.expander("🏷️ ADMET buckets (how properties are grouped in the cards)"):
        props = sorted({get_bundle(p)["target"] for p in models}, key=str.lower)
        table = pd.DataFrame({"Property": props, "Suggested": [admet.guess(p) for p in props],
                              "Bucket": [admet.category(p, overrides) for p in props]})
        edited = st.data_editor(table, hide_index=True, disabled=["Property", "Suggested"], key="pred_buckets",
                                column_config={"Bucket": st.column_config.SelectboxColumn(
                                    options=admet.ORDER, required=True,
                                    help=" · ".join(f"{k} = {v[0]}" for k, v in admet.CATEGORIES.items()))})
        if st.button("Save buckets"):
            admet.save_overrides(CATEGORY_FILE, {r.Property: r.Bucket for r in edited.itertuples()
                                                 if r.Bucket != r.Suggested})
            st.rerun()
        st.caption(f"Overrides are stored by property name in `{CATEGORY_FILE.name}`, so future models of "
                   "the same property keep their bucket.")

    ready = bool(records) and bool(chosen or add_pka)
    if st.button("🔮 Predict", type="primary", disabled=not ready):
        with st.spinner(f"Predicting {len(records):,} molecule(s) ..."):
            st.session_state["pred"] = dict(
                results=run_prediction(records, chosen, add_pka, ph, overrides),
                paths=[str(p) for p in chosen], ph=ph if add_pka else None)
    elif not ready:
        st.caption("Enter or upload molecules, choose at least one model or pKa, then press Predict.")

    data = st.session_state.get("pred")
    if data:
        results = data["results"]
        paths = [Path(p) for p in data["paths"]]
        valid = [r for r in results if r["mol"] is not None]
        st.subheader("3 · Predictions")
        st.caption(f"{len(valid)} of {len(results)} molecule(s) parsed · {len(paths)} model(s)"
                   + (f" · pKa at pH {data['ph']:g}" if data["ph"] is not None else ""))
        bad = [f"{i + 1}: {r['smiles'] or r['name']}" for i, r in enumerate(results) if r["error"]]
        if bad:
            st.warning("Could not parse: " + " · ".join(bad[:20]) + (" ..." if len(bad) > 20 else ""))
        if valid:
            table = summary_table(valid)
            with st.expander("📋 All molecules in one table", expanded=len(valid) > 1):
                st.dataframe(table, hide_index=True)
                st.download_button("📥 Download predictions (CSV)", table.to_csv(index=False).encode(),
                                   "admet_predictions.csv", "text/csv")
            k = 0
            if len(valid) > 1:
                labels = [f"{i + 1}. {r['name'] or r['smiles']}" for i, r in enumerate(valid)]
                k = st.selectbox("Molecule", range(len(valid)), format_func=lambda i: labels[i], key="pred_k")
            res = valid[k]
            render_compound(res)
            st.download_button("📄 Download report (HTML)", compound_report(res),
                               f"admet_report_{k + 1}.html", "text/html", key=f"pred_report_{k}")
            if ad_html(res):
                st.markdown(ad_html(res), unsafe_allow_html=True)
            if paths and st.toggle("🔬 Explain this molecule (glowing atoms and fragments)", key=f"pred_glow_{k}"):
                show_single(paths, res["smiles"], f"pred{k}")

# ---------------------------------------------------------------- pKa-Bench

PKA_EXAMPLES = {
    "Cetirizine": "OC(=O)COCCN1CCN(CC1)C(c1ccccc1)c1ccc(Cl)cc1",
    "Glycine": "NCC(=O)O",
    "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "Imatinib": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "Morphine": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5",
}
# Same fixed colour per charge state as pKa-Bench, so a state keeps its colour across molecules
CHARGE_COLOURS = {1: "#2a78d6", 0: "#eb6834", -1: "#1baf7a", 2: "#eda100", -2: "#e87ba4", 3: "#008300",
                  -3: "#4a3aa7", 4: "#e34948", -4: "#9085e9"}


@st.cache_resource(show_spinner=False, max_entries=64)
def pka_result(smiles):
    return pka_plugin.result(smiles)


def charge_text(q):
    return f"{q:+d}" if q else "0"


def speciation_figure(res, ph):
    sp = pka_plugin.speciation(res)
    fig = go.Figure()
    for q in sorted(sp["charge"].unique(), reverse=True):
        s = sp[sp["charge"] == q]
        fig.add_trace(go.Scatter(x=s["pH"], y=100 * s["fraction"], mode="lines", name=f"charge {charge_text(q)}",
                                 line=dict(width=2, color=CHARGE_COLOURS.get(q, "#7f7f7f"),
                                           dash="dash" if abs(q) >= 2 else "solid"),
                                 hovertemplate=f"charge {charge_text(q)}: %{{y:.1f}}%<extra></extra>"))
        peak = s.loc[s["fraction"].idxmax()]
        if peak["fraction"] > 0.05:
            fig.add_annotation(x=peak["pH"], y=100 * peak["fraction"], text=charge_text(q), showarrow=False,
                               yshift=10)
    fig.add_vline(x=ph, line_dash="dot", line_width=1, annotation_text=f"pH {ph:g}")
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(title="pH", range=[0, 14], dtick=1, showgrid=False)
    fig.update_yaxes(title="% of molecules", range=[0, 105])
    return compact_layout(fig, 340), sp


def show_species(res, ph):
    """Charge states at `ph` as cards (dominant microstate drawn), then every microstate above a threshold"""
    ms = res.microstates
    states = (ms.groupby("charge").agg(population=("population", "sum"), n=("smiles", "size"))
              .sort_values("population", ascending=False))
    states = states[states.population >= 0.001]
    st.caption(f"Charge states above 0.1% at pH {ph:g}, each drawn as its most stable microstate.")
    cols = st.columns(min(4, len(states)))
    for i, (q, row) in enumerate(states.iterrows()):
        top = ms[ms.charge == q].sort_values("share_in_charge", ascending=False).iloc[0]
        with cols[i % len(cols)].container(border=True):
            st.markdown(f"<span style='color:{CHARGE_COLOURS.get(q, '#7f7f7f')}'>●</span> "
                        f"**Charge {charge_text(q)}** · {100 * row.population:.1f}%", unsafe_allow_html=True)
            st.image(structure_url(top.smiles))
            st.caption(f"{int(row.n)} microstate{'s' if row.n > 1 else ''} · this one "
                       f"{100 * top.share_in_charge:.0f}% of the state")

    threshold = st.slider("Show microstates above (% population)", 0.0, 20.0, 1.0, 0.5, key="pkab_thr",
                          help="0 shows every enumerated microstate")
    view = ms[100 * ms.population >= threshold].sort_values("population", ascending=False).copy()
    view["structure"] = [structure_url(s) for s in view.smiles]
    view["population %"] = 100 * view.population
    view["share within charge state %"] = 100 * view.share_in_charge
    st.dataframe(view[["structure", "smiles", "charge", "population %", "share within charge state %"]],
                 hide_index=True, width="stretch", row_height=90,
                 column_config={"structure": st.column_config.ImageColumn(width="medium"),
                                "population %": st.column_config.NumberColumn(format="%.2f"),
                                "share within charge state %": st.column_config.NumberColumn(format="%.2f")})
    st.caption(f"{len(view)} of {len(ms)} microstates shown · {len(res.edges)} micro-transitions · "
               f"cycle RMS {res.cycle_rms:.2f}")
    st.download_button("Download all microstates (CSV)", ms.drop(columns="idx", errors="ignore").to_csv(index=False),
                       "microstates.csv", "text/csv", key="pkab_dl_ms")


with tab_pka:
    pka_ok, pka_msg = pka_plugin.available()
    if not pka_ok:
        st.warning(f"⚗️ {pka_msg}")
    else:
        info = pka_plugin.model_info()
        st.caption(f"Species, speciation and pKa from **{pka_plugin.NAME}** ({info['name']}, {info['n_models']} "
                   "ensemble members). Prediction only: pKa models are built in the separate pKa project.")
        c1, c2, c3 = st.columns([4, 1, 1])
        example = c2.selectbox("Example", ["—"] + list(PKA_EXAMPLES), key="pkab_example")
        smiles = c1.text_input("SMILES", PKA_EXAMPLES.get(example, PKA_EXAMPLES["Cetirizine"]),
                               key=f"pkab_smiles_{example}")
        ph = c3.number_input("pH", 0.0, 14.0, 7.4, 0.1, key="pkab_ph")
        if smiles:
            with st.spinner("Enumerating microstates and predicting ..."):
                base = pka_result(smiles.strip())
            if not base.ok:
                st.error(f"pKa prediction failed: {base.error}")
            else:
                res = pka_plugin.at_ph(base, ph)
                summ = res.summary()
                fmt = lambda v: "—" if pd.isna(v) else f"{v:.2f}"

                with st.expander(f"⚗️ Ionization at pH {ph:g}", expanded=True):
                    left, right = st.columns([3, 2])
                    with left:
                        st.image(pka_plugin.site_image(smiles, (520, 380), res=res))
                        st.caption("Macro pKa at the dominant ionizing atom · red = acidic group, blue = basic group")
                    with right:
                        q = summ[f"dominant charge (pH {ph:g})"]
                        st.metric(f"Dominant state at pH {ph:g}",
                                  f"{summ[f'charge class (pH {ph:g})']} ({charge_text(q)})",
                                  f"{summ[f'dominant charge % (pH {ph:g})']:.1f}% of molecules", delta_color="off")
                        m1, m2 = st.columns(2)
                        m1.metric("Most acidic pKa", fmt(summ["most acidic pKa"]))
                        m2.metric("Most basic pKa", fmt(summ["most basic pKa"]))
                        m1.metric(f"Uncharged at pH {ph:g}", f"{100 * summ[f'fraction uncharged (pH {ph:g})']:.1f}%")
                        m2.metric("Ensemble spread (max pKa std)", fmt(summ["max pKa std (ensemble)"]))
                        if not np.isnan(res.nn_similarity):
                            st.metric("Similarity to pKa training set (Tanimoto)", f"{res.nn_similarity:.2f}",
                                      res.domain, delta_color="normal" if res.domain == "In domain" else "inverse")
                        if res.cycle_rms > 0.5:
                            st.warning(f"Micro pKa are not fully consistent around thermodynamic cycles "
                                       f"(RMS {res.cycle_rms:.2f}); treat microstate ratios with caution.")

                with st.expander(f"🧬 Species at pH {ph:g}", expanded=True):
                    show_species(res, ph)

                with st.expander("📈 Speciation vs pH", expanded=True):
                    fig, sp = speciation_figure(res, ph)
                    st.plotly_chart(fig, width="stretch", key="pkab_spec")
                    wide = sp.pivot(index="pH", columns="charge", values="fraction").sort_index(axis=1, ascending=False)
                    wide.columns = [f"charge {charge_text(c)}" for c in wide.columns]
                    st.caption("% of molecules in each charge state, every 0.5 pH unit")
                    st.dataframe((100 * wide.iloc[::5]).round(2), width="stretch")

                with st.expander("📐 Macroscopic pKa", expanded=True):
                    mac = res.macro.copy()
                    mac["site"] = [f"{res.input_mol.GetAtomWithIdx(int(a)).GetSymbol()}{int(a)}" if pd.notna(a)
                                   else "" for a in mac["site_atom"]]
                    st.dataframe(mac[["transition", "pKa", "pKa_std", "type", "site", "dominant_prot",
                                      "dominant_deprot"]].rename(columns={
                                          "pKa_std": "± (ensemble std)", "dominant_prot": "protonated (dominant)",
                                          "dominant_deprot": "deprotonated (dominant)"}),
                                 hide_index=True, width="stretch",
                                 column_config={"pKa": st.column_config.NumberColumn(format="%.2f"),
                                                "± (ensemble std)": st.column_config.NumberColumn(format="%.2f")})

                with st.expander("ℹ️ About the pKa model"):
                    st.markdown(
                        "Micro pKa for every single-proton transition come from an ensemble of per-site Chemprop "
                        "D-MPNNs; microstate free energies are fitted to them so macro pKa and species "
                        "populations at any pH follow exactly. Accuracy on unseen benchmark compounds is roughly "
                        "MAE 0.8 / RMSE 1.1 log units. Macro pKa and charge-state distributions are more "
                        "reliable than tautomer ratios within a charge state; polybasic compounds can look "
                        "over-protonated below pH ~3.")
                    card = pka_plugin.PKA_DIR / "model" / "MODEL_CARD.md"
                    if card.exists():
                        st.markdown(card.read_text())

# ---------------------------------------------------------------- insights

with tab_insights:
    models = list_models()
    if not models:
        st.warning("No models yet.")
    else:
        path = st.selectbox("Model", models, format_func=model_label, key="ins_model")
        bundle = get_bundle(path)
        ins = bundle["fragment_insights"]
        st.caption(f"{model_caption(bundle)} · ranking: {bundle['insight_method']}, averaged over seed models "
                   f"(units: {trainer.score_label(bundle)})")
        if ins.empty:
            st.info("No informative fragments found.")
        else:
            n = st.slider("Fragments per side", 3, 20, 8)
            lower, raise_ = raise_lower_labels(bundle)
            for title, part in ((f"⬆️ Fragments that {raise_}", ins[ins.effect > 0]),
                                (f"⬇️ Fragments that {lower}", ins[ins.effect < 0])):
                st.subheader(title)
                part = part.reindex(part.effect.abs().sort_values(ascending=False).index).head(n)
                cols = st.columns(4)
                for i, (_, row) in enumerate(part.iterrows()):
                    with cols[i % 4]:
                        st.image(explainer.draw_bit(row.example_smiles, int(row.bit),
                                                    bundle.get("insight_featurizer", bundle["featurizer"])))
                        st.caption(f"`{row.fragment}` · effect {row.effect:+.3f} · in {row.n_molecules} cpds")
            with st.expander("Full table"):
                st.dataframe(ins.drop(columns="example_smiles", errors="ignore"), hide_index=True)
            st.caption("Drawings show the fingerprint environment (blue centre atom, yellow aromatic, "
                       "grey neighbours); only the fragment is drawn, not the training compound.")

# ---------------------------------------------------------------- library

with tab_library:
    models = list_models()
    if not models:
        st.info("No saved models.")
    else:
        rows = []
        for p in models:
            b = get_bundle(p)
            primary = PRIMARY_METRIC[b["task"]]
            mean, std = seed_stats(b, primary)
            rows.append({
                "file": p.name, "property": b["target"], "task": b["task"],
                "definition": trainer.describe_class_rule(b["target"], b["class_rule"]) if is_clf(b) else b["transform"],
                "algorithm": b["algorithm"], "features": b["featurizer"].describe(), "split": b["split"],
                "seeds": len(b["members"]), "tuned": "Optuna" if b.get("tuned") else "",
                "n": len(b["training"]), "metric": METRIC_LABELS[primary],
                "CV mean": round(mean, 3), "CV std (seeds)": round(std, 3),
                "ensemble": round(b["ensemble_metrics"][primary], 3), "created": b["created"],
            })
        lib = pd.DataFrame(rows)
        st.dataframe(lib, hide_index=True)

        fig = px.bar(lib, x="file", y="CV mean", error_y="CV std (seeds)", color="property",
                     facet_col="metric", title="Cross-validated performance (mean ± std over seeds)")
        fig.update_xaxes(matches=None, title=None, showticklabels=False)
        fig.update_yaxes(matches=None)
        st.plotly_chart(compact_layout(fig, 380, "Cross-validated performance (mean ± std over seeds)"),
                        width="stretch")

        with st.expander("🤝 Build a consensus from saved models"):
            st.caption("Combine models of the same property trained on the same compounds, with the same task "
                       "and transform or class rule (e.g. XGBoost + Gaussian Process + MPNN). Seed models are "
                       "paired by position; the consensus is evaluated on the components' out-of-fold predictions.")
            parts = st.multiselect("Components", [p for p in models if get_bundle(p)["algorithm"] != trainer.CONSENSUS],
                                   format_func=model_label, key="cons_parts")
            c1, c2 = st.columns([2, 1])
            weighting = c1.radio("Weights", consensus.WEIGHTINGS, horizontal=True, key="cons_weighting",
                                 help="Optimized: non-negative weights that minimise OOF RMSE (regression) or "
                                      "log loss (classification).")
            if len(parts) >= 2:
                bundles = [get_bundle(p) for p in parts]
                try:
                    consensus.check_compatible(bundles)
                except ValueError as e:
                    st.warning(str(e))
                else:
                    if c2.button("Build consensus", type="primary"):
                        with st.spinner("Building consensus and ranking fragments..."):
                            built = consensus.build_consensus(bundles, weighting, files=[p.stem for p in parts])
                        path = save_bundle(built, built["target"])
                        st.success(f"Saved `{path.name}`")
                        show_training_result(path)

        sel = st.selectbox("Details for", models, format_func=lambda p: p.name, key="lib_detail")
        with st.expander("Training results", expanded=False):
            show_training_result(sel)

        d1, d2 = st.columns([3, 1])
        to_delete = d1.multiselect("Delete models", models, format_func=lambda p: p.name)
        if to_delete and d2.button("🗑️ Delete", type="secondary"):
            for p in to_delete:
                p.unlink(missing_ok=True)
            st.rerun()
