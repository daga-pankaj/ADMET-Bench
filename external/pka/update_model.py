"""Install a new pKa model into ADMET-Bench without any training structures.

    python3 external/pka/update_model.py ../pKa_Bench            # folder with engine/ and model/
    python3 external/pka/update_model.py ../pKa_Bench --no-ad    # also drop the applicability domain

Steps: copy engine/ and model/ into a staging folder, replace training_set.tsv (SMILES + experimental
pKa) by ad_fingerprints.npz (shuffled 2048-bit Morgan fingerprints only, for the similarity-based
applicability domain), scrub local paths from bundle.json and MODEL_CARD.md, check that no training
SMILES or pickled objects remain, compare predictions with the installed model, then swap the staging
folder in. The previous engine/ and model/ are kept in previous/ (also without training structures).
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CHECK_SMILES = {  # reference compounds for the old-vs-new comparison
    "Cetirizine": "OC(=O)COCCN1CCN(CC1)C(c1ccccc1)c1ccc(Cl)cc1",
    "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "Imatinib": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "Morphine": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5",
    "Glycine": "NCC(=O)O",
}
TEXT_SUFFIXES = {".py", ".json", ".md", ".txt", ".tsv", ".csv"}


def fail(msg):
    sys.exit(f"ERROR: {msg}")


def copy_tree(src, dst, skip=("__pycache__", "training_set.tsv")):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*skip))


def build_fingerprints(tsv, engine_dir, out):
    """Shuffled, bit-packed fingerprints with the engine's own generator; no SMILES, IDs or values"""
    sys.path.insert(0, str(engine_dir))
    from pka_engine import _AD_GEN
    from rdkit import Chem
    smiles = pd.read_csv(tsv, sep="\t")["smiles"].dropna().unique()
    bits, n_bits = [], None
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            fp = _AD_GEN.GetFingerprint(mol)
            n_bits = fp.GetNumBits()
            bits.append(np.packbits(np.array(list(fp), dtype=np.uint8)))
    fps = np.array(bits)
    np.random.default_rng().shuffle(fps)
    np.savez_compressed(out, bits=fps, n_bits=np.int32(n_bits))
    return len(fps), set(smiles)


def scrub(model_dir):
    b = model_dir / "bundle.json"
    meta = json.loads(b.read_text())
    meta.pop("source_model_dir", None)
    b.write_text(json.dumps(meta, indent=2))
    card = model_dir / "MODEL_CARD.md"
    if card.exists():
        card.write_text(re.sub(r" from `/[^`]*`", "", card.read_text()))


def leak_check(stage, train_smiles):
    """No training SMILES in any text file; checkpoints must be plain tensor state dicts"""
    import torch
    probe = {s for s in train_smiles if len(s) >= 12}  # short SMILES (e.g. "CCO") also occur as code text
    for f in stage.rglob("*"):
        if f.suffix == ".tsv" or f.name == "training_set.tsv":
            fail(f"tabular file left in bundle: {f}")
        if f.suffix in TEXT_SUFFIXES:
            text = f.read_text(errors="ignore")
            hits = [s for s in probe if s in text]
            if hits:
                fail(f"{f} contains {len(hits)} training SMILES, e.g. {hits[0]}")
            if re.search(r"/Users/|/home/|[A-Z]:\\\\", text) and f.suffix != ".py":
                fail(f"{f} still contains a local path")
        if f.suffix == ".pt":
            sd = torch.load(f, map_location="cpu", weights_only=True)
            if not all(isinstance(v, torch.Tensor) for v in sd.values()):
                fail(f"{f} holds non-tensor objects")


def predictions(pka_dir):
    """Most acidic/basic pKa for the reference compounds, run in a fresh process with the plug-in"""
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); from external import pka; "
        "ok, msg = pka.available(); assert ok, msg; "
        f"d = pka.summarize({list(CHECK_SMILES.values())!r}); "
        "print(json.dumps(d[['most acidic pKa', 'most basic pKa', 'charge class']].astype(object)"
        ".where(d.notna(), None).values.tolist()))"
    )
    out = subprocess.run([sys.executable, "-c", code, str(HERE.parents[1])], capture_output=True, text=True,
                         env={**__import__("os").environ, "ADMET_PKA_DIR": str(pka_dir)})
    if out.returncode:
        fail(f"smoke test failed for {pka_dir}:\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="folder with engine/ and model/ (e.g. ../pKa_Bench)")
    ap.add_argument("--no-ad", action="store_true", help="ship no training fingerprints (domain shows blank)")
    ap.add_argument("--yes", action="store_true", help="install without asking")
    a = ap.parse_args()

    src = a.source.resolve()
    for need in ("engine/pka_engine.py", "model/bundle.json", "model/args.json"):
        if not (src / need).exists():
            fail(f"{src / need} not found")
    if not list((src / "model").glob("model_seed*.pt")):
        fail(f"no model_seed*.pt in {src / 'model'}")

    stage = HERE / ".staging"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    copy_tree(src / "engine", stage / "engine")
    copy_tree(src / "model", stage / "model")
    train_smiles = set()
    tsv, ad = src / "model" / "training_set.tsv", stage / "model" / "ad_fingerprints.npz"
    if tsv.exists():  # exports made before pKa-Bench shipped fingerprints only
        n, train_smiles = build_fingerprints(tsv, stage / "engine", ad)
        print(f"applicability domain: {n:,} fingerprints built from training_set.tsv (not copied)")
    elif ad.exists():
        print(f"applicability domain: {len(np.load(ad)['bits']):,} fingerprints from the export")
    else:
        print("WARNING: no applicability-domain data in the source; the domain will be blank")
    if a.no_ad and ad.exists():
        ad.unlink()
        print("--no-ad: fingerprints removed; the domain will show as blank")
    scrub(stage / "model")
    leak_check(stage, train_smiles)
    print("leak check passed: no training SMILES, values, local paths or pickled objects")

    meta = json.loads((stage / "model" / "bundle.json").read_text())
    print(f"new model: {meta.get('name')} · {meta.get('n_models')} members · exported {meta.get('exported')}")
    new = predictions(stage)
    old = predictions(HERE) if (HERE / "model" / "bundle.json").exists() else [[None] * 3] * len(new)
    fmt = lambda v: "—" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)
    print(f"\n{'compound':<12}{'acidic old → new':>22}{'basic old → new':>22}   charge class (pH 7.4)")
    for name, o, nw in zip(CHECK_SMILES, old, new):
        print(f"{name:<12}{fmt(o[0]):>10} → {fmt(nw[0]):<9}{fmt(o[1]):>10} → {fmt(nw[1]):<9}   {o[2]} → {nw[2]}")

    if not a.yes and input("\nInstall this model? [y/N] ").strip().lower() != "y":
        shutil.rmtree(stage)
        print("not installed")
        return
    prev = HERE / "previous"
    shutil.rmtree(prev, ignore_errors=True)
    prev.mkdir()
    for part in ("engine", "model"):
        if (HERE / part).exists():
            shutil.move(str(HERE / part), str(prev / part))
            (prev / part / "training_set.tsv").unlink(missing_ok=True)
        shutil.move(str(stage / part), str(HERE / part))
    stage.rmdir()
    (prev / "INSTALLED_REPLACED.txt").write_text(f"replaced {datetime.now():%Y-%m-%d %H:%M}\n")
    print(f"installed. Previous engine/model kept in {prev.relative_to(HERE.parents[1])}/ "
          "— restart ADMET-Bench to load the new model.")


if __name__ == "__main__":
    main()
