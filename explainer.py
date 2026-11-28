"""Atom-level explanations of single-property ensembles, drawn as 'glowing molecules'.

Atom weights live in the additive score space: the transformed target for regression, log-odds
of the positive class for classification. Two ways of getting them per ensemble member:

* TreeSHAP (XGBoost, LightGBM): exact SHAP value of every fingerprint bit, shared equally
  among the occurrences of that bit and then among the atoms of each occurrence. Atom weights,
  absent-bit effects, descriptor effects and the bias add up exactly to the score.
* Atom removal (any model): weight_i = f(molecule) - f(molecule without atom i's environments),
  the approach of rdkit SimilarityMaps.GetAtomicWeightsForModel, batched into one predict call.
  For graph models (MPNN) the atom and its bonds are deleted from the molecular graph instead.

Ensemble explanations are the mean over seed members; the std over members shows how robust each
atom's attribution is. Weights are rendered with rdkit SimilarityMaps.GetSimilarityMapFromWeights.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import BRICS, Draw, rdDepictor
from rdkit.Chem.Draw import SimilarityMaps, rdMolDraw2D

from featurizer import standardize
from trainer import (CLASSIFICATION, TREESHAP_ALGORITHMS, mixture, model_output, model_score, model_std,
                     nearest_neighbours, tree_shap)
from transforms import inverse as inverse_transform

METHOD_SHAP = "TreeSHAP"
METHOD_REMOVAL = "Atom removal (SimilarityMaps)"

WHITE = (1.0, 1.0, 1.0)
COLOUR_SCHEMES = {
    "Red = increases, Blue = decreases": ((0.15, 0.40, 0.85), (0.85, 0.15, 0.15)),
    "Green = increases, Red = decreases": ((0.85, 0.15, 0.15), (0.10, 0.65, 0.25)),
    "Red = increases, Green = decreases": ((0.10, 0.65, 0.25), (0.85, 0.15, 0.15)),
    "Orange = increases, Purple = decreases": ((0.50, 0.25, 0.75), (0.95, 0.55, 0.05)),
}

Z95 = 1.96


def available_methods(bundle):
    if bundle["algorithm"] in TREESHAP_ALGORITHMS:
        return [METHOD_SHAP, METHOD_REMOVAL]
    return [METHOD_REMOVAL]


def class_names(bundle):
    """(negative, positive) display names for a classification bundle"""
    rule = bundle["class_rule"]
    if rule["type"] == "labels":
        return str(rule.get("negative", f"not {rule['positive']}")), str(rule["positive"])
    t = f"{rule['threshold']:g}"
    return (f"< {t}", f"≥ {t}") if rule["positive_if"] == "above" else (f"> {t}", f"≤ {t}")


@dataclass
class Explanation:
    mol: Chem.Mol
    prediction: float              # score space, ensemble mean
    atom_weights: np.ndarray       # score space, ensemble mean per atom
    atom_std: np.ndarray           # std over ensemble members per atom
    method: str
    member_scores: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bits: pd.DataFrame = field(default_factory=pd.DataFrame)
    fragments: pd.DataFrame = field(default_factory=pd.DataFrame)
    # TreeSHAP decomposition (ensemble mean): bias + atoms + absent bits + descriptors == score
    decomposition: dict = field(default_factory=dict)


def _bits_table(mol, envs, bit_values):
    """One row per fingerprint bit present in the molecule; bit_values is (members, n_bits)"""
    rows = []
    for bit, entries in envs.items():
        _, radius, atoms, bonds = entries[0]
        rows.append({
            "bit": bit,
            "fragment": Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, bondsToUse=bonds or None),
            "radius": radius,
            "count": len(entries),
            "contribution": float(bit_values[:, bit].mean()),
            "std": float(bit_values[:, bit].std()),
            "atoms": sorted({a for e in entries for a in e[2]}),
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def brics_fragments(mol):
    """Atom index tuples of the BRICS fragments (atom indices of the parent are kept)"""
    bonds = [mol.GetBondBetweenAtoms(a, b).GetIdx() for (a, b), _ in BRICS.FindBRICSBonds(mol)]
    if not bonds:
        return [tuple(range(mol.GetNumAtoms()))]
    broken = Chem.FragmentOnBonds(mol, bonds, addDummies=False)
    return list(Chem.GetMolFrags(broken, asMols=False, sanitizeFrags=False))


def fragment_table(mol, weights):
    """Sum atom weights over BRICS fragments; weights is (members, n_atoms)"""
    rows = []
    for atoms in brics_fragments(mol):
        per_member = weights[:, list(atoms)].sum(axis=1)
        rows.append({
            "fragment": Chem.MolFragmentToSmiles(mol, atomsToUse=list(atoms)),
            "contribution": float(per_member.mean()),
            "std": float(per_member.std()),
            "n_atoms": len(atoms),
            "atoms": list(atoms),
        })
    return pd.DataFrame(rows).sort_values("contribution", key=np.abs, ascending=False).reset_index(drop=True)


def _explain_member(model, algorithm, task, featurizer, mol, envs, method):
    """(score, atom weights, bit values, decomposition) for one ensemble member"""
    n_fp = featurizer.n_bits
    if method == METHOD_SHAP:
        contrib = tree_shap(model, algorithm, featurizer.transform([mol]))[0]
        bit_values = contrib[:n_fp]

        weights = np.zeros(mol.GetNumAtoms())
        for bit, entries in envs.items():
            share = bit_values[bit] / len(entries)
            for _, _, atoms, _ in entries:
                weights[atoms] += share / len(atoms)

        present = np.zeros(n_fp, dtype=bool)
        present[list(envs)] = True
        decomposition = {
            "Bias (training mean)": float(contrib[-1]),
            "Atoms (present substructures)": float(weights.sum()),
            "Absent substructures": float(bit_values[~present].sum()),
        }
        if featurizer.descriptors:
            decomposition["Whole-molecule descriptors"] = float(contrib[n_fp:-1].sum())
        return float(contrib.sum()), weights, bit_values, decomposition

    X = featurizer.atom_removed_matrix(mol, envs)
    scores = model_score(model, task, X)
    score = float(scores[0])

    # Bit-level effect: drop all occurrences of one bit at a time
    bit_list = list(envs)
    bit_values = np.zeros(n_fp)
    if bit_list:
        Xb = np.tile(X[0], (len(bit_list), 1))
        Xb[np.arange(len(bit_list)), bit_list] = 0
        bit_values[bit_list] = score - model_score(model, task, Xb)
    return score, score - scores[1:], bit_values, {}


def explain_mol(bundle, mol, method=METHOD_SHAP, member=None):
    """Ensemble explanation (mean over seeds), or a single member when `member` is an index"""
    featurizer = bundle["featurizer"]
    members = bundle["members"] if member is None else [bundle["members"][member]]
    envs = featurizer.environments(mol)

    cache = {}
    for m in members:
        if id(m["model"]) not in cache:
            cache[id(m["model"])] = _explain_member(m["model"], bundle["algorithm"], bundle["task"], featurizer,
                                                    mol, envs, method)
    parts = [cache[id(m["model"])] for m in members]
    scores = np.array([p[0] for p in parts])
    weights = np.vstack([p[1] for p in parts])
    bit_values = np.vstack([p[2] for p in parts])
    decomposition = {k: float(np.mean([p[3][k] for p in parts])) for k in parts[0][3]}

    return Explanation(
        mol=mol,
        prediction=float(scores.mean()),
        atom_weights=weights.mean(axis=0),
        atom_std=weights.std(axis=0),
        method=method,
        member_scores=scores,
        bits=_bits_table(mol, envs, bit_values),
        fragments=fragment_table(mol, weights),
        decomposition=decomposition,
    )


def explain_smiles(bundle, smiles, method=METHOD_SHAP, member=None):
    mol = standardize(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")
    return explain_mol(bundle, mol, method, member)


def confidence_level(confidence, agreement, domain):
    """High / Medium / Low from ensemble probability, member agreement and applicability domain"""
    if confidence >= 0.8 and agreement == 1:
        level = 2
    elif confidence >= 0.65 and agreement >= 0.8:
        level = 1
    else:
        level = 0
    # Ensemble spread cannot see extrapolation, so cap by applicability domain
    level = min(level, {"In domain": 2, "Borderline": 1, "Out of domain": 0}.get(domain, 2))
    return ["Low", "Medium", "High"][level]


def predict(bundle, smiles_list, per_seed=False):
    """Ensemble predictions with uncertainty and applicability domain.

    Regression columns: Prediction (original units), Lower/Upper 95% (calibrated on out-of-fold errors,
    see trainer.interval_calibration, back-transformed), Prediction (model space), Std (model space).
    The std combines the spread between seed models with any member's own predictive std (GP).
    Classification columns: P(positive), P std, P lower/upper 95%, Predicted class, Confidence
    (= max(p, 1 - p)), Agreement (fraction of seed models voting for the predicted class), Confidence level.
    """
    mols = [standardize(s) for s in smiles_list]
    ok = [i for i, m in enumerate(mols) if m is not None]
    task, transform = bundle["task"], bundle["transform"]
    seeds = [m["seed"] for m in bundle["members"]]

    out = pd.DataFrame(index=range(len(smiles_list)))
    out["Parsed"] = [m is not None for m in mols]
    out["Max similarity to training"] = np.nan
    out["Nearest training SMILES"] = None
    if not ok:
        out["Domain"] = ""
        return out, mols

    valid = [mols[i] for i in ok]
    X = bundle["featurizer"].transform(valid)
    # Deterministic members share one model object: evaluate each object once
    cache = {}
    for m in bundle["members"]:
        if id(m["model"]) not in cache:
            cache[id(m["model"])] = (model_output(m["model"], task, X), model_std(m["model"], task, X))
    outputs = np.vstack([cache[id(m["model"])][0] for m in bundle["members"]])
    mean, std = mixture(outputs, [cache[id(m["model"])][1] for m in bundle["members"]])

    sims, nn = nearest_neighbours(bundle, valid)
    out.loc[ok, "Max similarity to training"] = sims
    out.loc[ok, "Nearest training SMILES"] = bundle["training"]["SMILES"].to_numpy()[nn]
    out["Domain"] = out["Max similarity to training"].apply(domain_label)

    cols = {}
    if task == CLASSIFICATION:
        neg, pos = class_names(bundle)
        votes = outputs >= 0.5
        predicted = mean >= 0.5
        cols["P(positive)"] = mean
        cols["P std"] = std
        cols["P lower 95%"] = np.clip(mean - Z95 * std, 0, 1)
        cols["P upper 95%"] = np.clip(mean + Z95 * std, 0, 1)
        cols["Predicted class"] = np.where(predicted, pos, neg)
        cols["Confidence"] = np.maximum(mean, 1 - mean)
        cols["Agreement"] = (votes == predicted).mean(axis=0)
        if per_seed:
            cols.update({f"Seed {s} P": outputs[i] for i, s in enumerate(seeds)})
    else:
        cal = bundle.get("interval_calibration")
        half = cal["q"] * (std + cal["beta"]) if cal else Z95 * std
        cols["Prediction"] = inverse_transform(transform, mean)
        cols["Lower 95%"] = inverse_transform(transform, mean - half)
        cols["Upper 95%"] = inverse_transform(transform, mean + half)
        if transform != "None":
            cols["Prediction (model space)"] = mean
        cols["Std (model space)"] = std
        if per_seed:
            cols.update({f"Seed {s}": inverse_transform(transform, outputs[i]) for i, s in enumerate(seeds)})

    for name, values in cols.items():
        out[name] = pd.Series(values, index=ok)
    if task == CLASSIFICATION:
        out["Confidence level"] = [
            confidence_level(c, a, d) if p else ""
            for c, a, d, p in zip(out["Confidence"], out["Agreement"], out["Domain"], out["Parsed"])
        ]
    return out, mols


def domain_label(sim):
    if pd.isna(sim):
        return ""
    if sim >= 0.6:
        return "In domain"
    if sim >= 0.4:
        return "Borderline"
    return "Out of domain"


def _blend(colour, fraction):
    return tuple(WHITE[i] + (colour[i] - WHITE[i]) * fraction for i in range(3))


def draw_glow(mol, weights, size=(500, 380), scheme=next(iter(COLOUR_SCHEMES)), scale=None,
              atom_indices=False, contour_lines=0, highlight_atoms=None, glow_width=0.45):
    """Glowing-molecule PNG via rdkit SimilarityMaps.

    RDKit stretches colours to each molecule's own maximum |weight|. With a fixed `scale`
    (e.g. model-wide) the colours are faded so the glow intensity is comparable between molecules.
    """
    weights = np.asarray(weights, dtype=float)
    neg, pos = COLOUR_SCHEMES[scheme]
    max_abs = float(np.abs(weights).max()) if len(weights) else 0.0
    if scale:
        fraction = min(1.0, max_abs / scale)
        neg, pos = _blend(neg, fraction), _blend(pos, fraction)

    # Fix the depiction up front so the glow and any highlight overlay share coordinates
    mol = Chem.Mol(mol)
    if not mol.GetNumConformers():
        rdDepictor.Compute2DCoords(mol)

    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    drawer.drawOptions().addAtomIndices = atom_indices

    if mol.GetNumAtoms() < 2 or max_abs == 0:
        drawer.DrawMolecule(mol)
    else:
        # Gaussian width relative to bond length; RDKit's default (0.3) gives a thin halo
        bond = mol.GetBondWithIdx(0)
        conf = mol.GetConformer()
        bond_length = (conf.GetAtomPosition(bond.GetBeginAtomIdx())
                       - conf.GetAtomPosition(bond.GetEndAtomIdx())).Length()
        SimilarityMaps.GetSimilarityMapFromWeights(
            mol, list(weights / max_abs), draw2d=drawer, sigma=glow_width * bond_length,
            colorMap=[neg, WHITE, pos], contourLines=contour_lines,
        )
    if highlight_atoms:
        # Translucent outline of the selected fragment on top of the glow
        atoms = set(highlight_atoms)
        bonds = [b.GetIdx() for b in mol.GetBonds()
                 if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms]
        colour = (1.0, 0.8, 0.0, 0.45)
        drawer.drawOptions().clearBackground = False
        drawer.DrawMolecule(
            mol, highlightAtoms=list(atoms), highlightBonds=bonds,
            highlightAtomColors={a: colour for a in atoms}, highlightBondColors={b: colour for b in bonds},
        )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def colour_bar_html(scheme, label_neg="decreases", label_pos="increases"):
    neg, pos = COLOUR_SCHEMES[scheme]
    css = lambda c: f"rgb({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)})"
    return (
        f"<div style='display:flex;align-items:center;gap:8px;font-size:0.85em'>"
        f"<span>{label_neg}</span>"
        f"<div style='flex:1;height:12px;border-radius:6px;background:linear-gradient(90deg,"
        f"{css(neg)},white,{css(pos)})'></div><span>{label_pos}</span></div>"
    )


def draw_bit(smiles, bit, featurizer, size=(220, 180)):
    """SVG of a Morgan bit's environment in an example molecule"""
    mol = standardize(smiles)
    return Draw.DrawMorganBit(mol, bit, featurizer.bit_info(mol), useSVG=True, molSize=size)


def model_wide_scale(bundle, method, n_sample=60, quantile=0.95):
    """Typical max |atom weight| over a sample of training molecules, for comparable glows"""
    smiles = bundle["training"]["SMILES"]
    sample = smiles.sample(min(n_sample, len(smiles)), random_state=0)
    peaks = []
    for s in sample:
        mol = standardize(s)
        if mol is None or mol.GetNumAtoms() < 2:
            continue
        peaks.append(np.abs(explain_mol(bundle, mol, method).atom_weights).max())
    return float(np.quantile(peaks, quantile)) if peaks else None
