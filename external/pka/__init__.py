"""
pKa plug-in for ADMET-Bench (prediction only).

Self-contained: a copy of the pKa-Bench engine (engine/) and model bundle (model/) lives next to this
file and runs in process, so ADMET-Bench needs neither ../pKa nor ../pKa_Bench. Set ADMET_PKA_DIR to a
folder with engine/ and model/ (e.g. a newer pKa-Bench) to use that instead. pKa models are built in the
separate pKa project; ADMET-Bench never trains them, so the plug-in is kept out of Build / Insights /
Library.

API
    NAME                                    display name
    available() -> (bool, message)
    predict(smiles_list, ph) -> DataFrame   one row per ionizable site:
        smiles, atom_idx, atom, transition, pka, type (acid/base/mixed), std
    summarize(smiles_list, ph) -> DataFrame one row per compound (most acidic/basic pKa, charge class,
        dominant charge %, fraction uncharged, nearest-training similarity, domain, error)
    site_image(smiles, size) -> PNG bytes   structure with pKa labels (red acid, blue base)
    result(smiles, ph) -> engine result     microstates, macro pKa table, edges (pKa-Bench tab)
    at_ph(result, ph) -> engine result      populations at another pH, no model call
    speciation(result) -> DataFrame         charge-state fractions vs pH
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "pKa-Bench"
PKA_DIR = Path(os.environ.get("ADMET_PKA_DIR", Path(__file__).resolve().parent))
_PREDICTOR = None
_ERROR = None


def _load():
    global _PREDICTOR, _ERROR
    if _PREDICTOR is not None or _ERROR is not None:
        return _PREDICTOR
    try:
        if not (PKA_DIR / "model" / "bundle.json").exists():
            raise FileNotFoundError(f"no pKa model bundle in {PKA_DIR / 'model'}")
        import torch
        torch.set_num_threads(1)  # same rule as mpnn.py: multi-threaded torch deadlocks against XGBoost on macOS
        sys.path.insert(0, str(PKA_DIR / "engine"))
        from pka_engine import PkaPredictor
        # The engine reads model/ad_fingerprints.npz (no structures) for the applicability domain
        _PREDICTOR = PkaPredictor(str(PKA_DIR / "model"), device="cpu")
        if hasattr(_PREDICTOR, "train_smiles"):  # older engine that read training_set.tsv: hide it
            _PREDICTOR.train_smiles = _PREDICTOR.train_info = [""] * len(_PREDICTOR.train_fps)
    except Exception as e:  # missing bundle or dependency: the app runs without the plug-in
        _ERROR = f"{type(e).__name__}: {e}"
    return _PREDICTOR


def available():
    ok = _load() is not None
    return ok, (f"{NAME} model from {PKA_DIR}" if ok else f"{NAME} unavailable ({_ERROR})")


def model_info():
    import json
    with open(PKA_DIR / "model" / "bundle.json") as fh:
        return json.load(fh)


def _results(smiles_list, ph):
    return _load().predict_batch([str(s) for s in smiles_list], ph)


def predict(smiles_list, ph=7.4):
    rows = []
    for r in _results(smiles_list, ph):
        if not r.ok or r.macro is None:
            continue
        for m in r.macro.itertuples():
            atom = int(m.site_atom) if m.site_atom is not None and not pd.isna(m.site_atom) else None
            rows.append(dict(smiles=r.smiles, atom_idx=atom,
                             atom=f"{r.input_mol.GetAtomWithIdx(atom).GetSymbol()}{atom}" if atom is not None else "",
                             transition=m.transition, pka=m.pKa, type=m.type, std=m.pKa_std))
    return pd.DataFrame(rows, columns=["smiles", "atom_idx", "atom", "transition", "pka", "type", "std"])


def _site_std(macro, kind, pka):
    """Ensemble std of the macro pKa reported as most acidic/basic (same selection as the summary)"""
    if macro is None or pd.isna(pka):
        return np.nan
    m = macro[macro["type"] == kind]
    return float(m.loc[(m["pKa"] - pka).abs().idxmin(), "pKa_std"]) if len(m) else np.nan


def summarize(smiles_list, ph=7.4):
    rows = []
    for r in _results(smiles_list, ph):
        row = {"smiles": r.smiles, "error": r.error}
        if r.ok:
            s = r.summary()
            row.update({
                "most acidic pKa": s["most acidic pKa"], "most basic pKa": s["most basic pKa"],
                "most acidic pKa std": _site_std(r.macro, "acid", s["most acidic pKa"]),
                "most basic pKa std": _site_std(r.macro, "base", s["most basic pKa"]),
                "charge class": s[f"charge class (pH {ph:g})"],
                "dominant charge": s[f"dominant charge (pH {ph:g})"],
                "dominant charge %": s[f"dominant charge % (pH {ph:g})"],
                "fraction uncharged": s[f"fraction uncharged (pH {ph:g})"],
                "max pKa std": s["max pKa std (ensemble)"],
                "similarity to pKa training": s["max similarity to training"],
                "pKa domain": s["domain"],
            })
        rows.append(row)
    return pd.DataFrame(rows)


def site_image(smiles, size=(420, 300), res=None):
    """Structure with macro pKa labels; pass an engine result as `res` to skip the model call."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    r = res if res is not None else _results([smiles], 7.4)[0]
    if not r.ok:
        return None
    mol = Chem.Mol(r.input_mol)
    rdDepictor.Compute2DCoords(mol)
    notes, hl = {}, {}
    for m in r.macro[r.macro["pKa"].between(-2, 16)].itertuples():
        if m.site_atom is None or pd.isna(m.site_atom):
            continue
        i = int(m.site_atom)
        notes[i] = (notes[i] + " / " if i in notes else "") + f"{m.pKa:.1f}"
        if m.type in ("acid", "base"):
            hl[i] = (1.0, 0.78, 0.78) if m.type == "acid" else (0.74, 0.84, 1.0)
    for i, t in notes.items():
        mol.GetAtomWithIdx(i).SetProp("atomNote", t)
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    d.drawOptions().annotationFontScale = 0.8
    d.DrawMolecule(mol, highlightAtoms=list(hl), highlightAtomColors=hl, highlightBonds=[])
    d.FinishDrawing()
    return d.GetDrawingText()


def result(smiles, ph=7.4):
    """Full engine result for one compound: microstates, macro pKa, micro-transitions, nearest neighbour."""
    return _results([smiles], ph)[0]


def at_ph(res, ph):
    """Copy of an engine result with populations re-evaluated at `ph` (no model call)."""
    import copy
    from pka_engine import PkaPredictor
    return PkaPredictor.at_ph(copy.deepcopy(res), ph)


def speciation(res, ph_grid=None):
    """Charge-state fractions vs pH (long format: pH, charge, fraction) for an engine result."""
    from pka_engine import speciation as _spec
    return _spec(res.microstates, np.arange(0, 14.01, 0.1) if ph_grid is None else ph_grid)
