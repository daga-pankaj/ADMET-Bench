#!/usr/bin/env python
"""
Protonation microstate enumerator.

1. Neutralize the input (rdMolStandardize.Uncharger; permanent charges such as quaternary N
   or nitro are kept).
2. Enumerate neutral tautomers (rdMolStandardize.TautomerEnumerator) and keep those whose
   RDKit tautomer score is within --taut-margin of the best (plus the input tautomer).
3. For each tautomer, find ionizable sites with a SMARTS library (acids lose H -> charge -1,
   bases gain H -> charge +1). Each site atom has allowed charge changes {0, -1 and/or +1}.
   If there are more than --max-sites, keep the sites whose typical pKa is closest to 7.
   Anions left after neutralization (e.g. carboxylate next to a quaternary N) are protonatable.
4. Take the Cartesian product of site states and keep total charge within the window.
5. Prune with an independent-site estimate: for a state, its log10 population deficit at a
   given pH is sum over sites of [max_option v - v(chosen)], v(delta) = delta * (pKa_typ - pH).
   States whose deficit exceeds --prune-log10 at every pH in [--ph-min, --ph-max] are dropped.
6. Deduplicate by resonance/stereo-invariant key (Mesomer hash), keeping the form with
   fewest charged atoms.

Usage:
    python enumerator.py "NCC(=O)O"
    python enumerator.py --input mols.tsv --smiles-col smiles --id-col molid --output microstates.tsv
"""
import argparse
import itertools
import sys

import numpy as np
from dataclasses import dataclass

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from sites import species_key

RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class SiteRule:
    name: str
    smarts: str      # site atom carries atom-map number 1
    kind: str        # "acid" (loses H) or "base" (gains H)
    typical_pka: float


# Order matters only for naming: the first rule that claims an atom/kind names it.
SITE_RULES = [
    # ---- acids: O-H
    SiteRule("sulfonic_acid", "[SX4](=O)(=O)[OX2H1:1]", "acid", -1.0),
    SiteRule("sulfinic_acid", "[SX3](=O)[OX2H1:1]", "acid", 2.0),
    SiteRule("phosph_acid", "[PX4][OX2H1:1]", "acid", 2.0),
    SiteRule("arsonic_acid", "[As][OX2H1:1]", "acid", 4.0),
    SiteRule("selenic_acid", "[Se][OX2H1:1]", "acid", 5.0),
    SiteRule("carboxylic_acid", "[CX3](=[O,S])[OX2H1:1]", "acid", 4.0),
    SiteRule("hydroxamic_n_oh", "[OX2H1:1][NX3]C=O", "acid", 9.0),
    SiteRule("oxime_n_oh", "[OX2H1:1][N,n]", "acid", 10.5),
    SiteRule("peroxide_oh", "[OX2H1:1][OX2]", "acid", 11.5),
    SiteRule("phenol", "[OX2H1:1]c", "acid", 9.5),
    SiteRule("enol", "[OX2H1:1][CX3]=[CX3,NX2]", "acid", 9.0),
    SiteRule("alcohol", "[OX2H1:1][CX4]", "acid", 15.5),
    # ---- acids: S-H
    SiteRule("thiophenol", "[SX2H1:1]c", "acid", 6.5),
    SiteRule("thiol", "[SX2H1:1]", "acid", 10.0),
    SiteRule("selenol", "[SeX2H1:1]", "acid", 5.5),
    # ---- acids: N-H
    SiteRule("acyl_sulfonamide", "[NX3;H1,H2:1]([SX4](=O)=O)C=O", "acid", 4.5),
    SiteRule("sulfonamide", "[NX3;H1,H2:1][SX4](=O)=O", "acid", 10.0),
    SiteRule("imide", "[NX3H1:1](C=[O,S])C=[O,S]", "acid", 9.5),
    SiteRule("amide_nh_ewg", "[NX3H1:1](C=O)[c,$(C=N),$(C#N)]", "acid", 13.0),
    SiteRule("cyanamide_nh", "[NX3;H1,H2:1]C#N", "acid", 10.0),
    SiteRule("nitramine_nh", "[NX3;H1,H2:1][N+](=O)[O-]", "acid", 6.5),
    SiteRule("hydrazone_nh", "[NX3H1;!$(N-C=O):1]-[NX2]=[C,N]", "acid", 11.0),
    SiteRule("tetrazole_nh", "[nH1:1]1nnnc1", "acid", 4.9),
    SiteRule("tetrazole_nh2", "[nH1:1]1cnnn1", "acid", 4.9),
    SiteRule("triazole_nh", "[nH1;$([nH1]1nncc1),$([nH1]1nccn1),$([nH1]1ncnc1),$([nH1]1cnnc1):1]", "acid", 10.0),
    SiteRule("aromatic_lactam_nh", "[nH1:1]c=[O,S]", "acid", 11.0),
    SiteRule("azole_nh", "[nH1:1]1[c,n][c,n][c,n][c,n]1", "acid", 14.0),
    SiteRule("aromatic_nh_ewg", "[nH1:1]", "acid", 15.0),
    # ---- acids: C-H
    SiteRule("active_methylene", "[CX4;H1,H2:1]([$(C=O),$(C#N),$(S(=O)=O),$([N+](=O)[O-])])"
                                  "[$(C=O),$(C#N),$(S(=O)=O),$([N+](=O)[O-])]", "acid", 11.0),
    SiteRule("nitroalkane", "[CX4;H1,H2:1][N+](=O)[O-]", "acid", 10.0),
    # ---- bases
    SiteRule("guanidine", "[NX2;!$(N-[O,N]);!$(N-C=O);!$(N-S(=O)=O):1]=C([NX3])[NX3]", "base", 13.0),
    SiteRule("amidine", "[NX2;!$(N-[O,N]);!$(N-C=O);!$(N-S(=O)=O);!$(N-a):1]=[CX3][NX3;!$(N-C=O)]", "base", 11.5),
    SiteRule("imine", "[NX2;!$(N-[O,N]);!$(N-C=O);!$(N-S(=O)=O):1]=[CX3]", "base", 7.0),
    SiteRule("amidoxime_amidrazone", "[NX2;$(N-[OX2,NX3]):1]=[CX3][NX3]", "base", 5.0),
    SiteRule("aliph_amine", "[NX3;H2,H1,H0;+0;!$(N-a);!$(N-[C,S,P,N]=[O,S,N]);!$(N-[#7,#8,#16]);"
                            "!$(N-C#N);!$(N-[CX3]=[CX3]):1]", "base", 10.0),
    SiteRule("aniline", "[NX3;H2,H1,H0;+0;$(N-a);!$(N-[C,S,P]=[O,S,N]);!$(N-[#7,#8,#16])]", "base", 4.5),
    SiteRule("hydrazine", "[NX3;H2,H1,H0;+0;$(N-[NX3]);!$(N-[C,S,P]=[O,S,N]);!$(N-a)]", "base", 7.5),
    SiteRule("hydroxylamine", "[NX3;H2,H1,H0;+0;$(N-[OX2]);!$(N-[C,S,P]=[O,S,N])]", "base", 5.0),
    SiteRule("hydrazone_nh2", "[NX3;H2,H1;+0;!$(N-C=O);!$(N-S(=O)=O):1]-[NX2]=[C,N]", "base", 3.0),
    SiteRule("enamine_n", "[NX3;+0;!$(N-a);!$(N-[C,S,P]=[O,S,N]);$(N-[CX3]=[CX3]):1]", "base", 5.0),
    SiteRule("azo_n", "[NX2;+0:1]=[NX2]", "base", 2.5),
    SiteRule("amide_o", "[OX1;+0:1]=[CX3][NX3]", "base", -0.5),
    SiteRule("aromatic_carbonyl_o", "[OX1;+0:1]=[c,$([CX3]-,:[c,n]),$([CX3]=[CX3]-[NX3])]", "base", 0.0),
    SiteRule("aromatic_n", "[nX2;+0;!$(n-[O-])]", "base", 4.0),
    SiteRule("n_oxide", "[OX1-:1][n+,$([NX4+]);!$([N+](=O)[O-])]", "base", 1.0),
]
# Carbonyl-O protonation (pKa < 0) is rare in training data; the site model over-predicts it and
# piles up unrealistic high-charge states (e.g. imatinib +5 at pH 2). Off by default.
CARBONYL_O_RULES = {"amide_o", "aromatic_carbonyl_o"}
ENABLE_CARBONYL_O_PROTONATION = False

_PATTERNS = []
for _r in SITE_RULES:
    if _r.name in CARBONYL_O_RULES and not ENABLE_CARBONYL_O_PROTONATION:
        continue
    _p = Chem.MolFromSmarts(_r.smarts)
    if _p is None:
        raise ValueError(f"bad SMARTS for {_r.name}: {_r.smarts}")
    _maps = [a.GetIdx() for a in _p.GetAtoms() if a.GetAtomMapNum() == 1]
    _PATTERNS.append((_r, _p, _maps[0] if _maps else 0))

_UNCHARGER = rdMolStandardize.Uncharger()


def _tautomers(mol, max_tautomers, margin):
    """Input tautomer plus enumerated tautomers scoring within `margin` of the best."""
    te = rdMolStandardize.TautomerEnumerator()
    te.SetRemoveSp3Stereo(False)
    te.SetRemoveBondStereo(False)
    try:
        res = te.Enumerate(mol)
        scored = sorted(((te.ScoreTautomer(t), Chem.Mol(t)) for t in res.tautomers),
                        key=lambda x: -x[0])
    except Exception:
        return [mol]
    if not scored:
        return [mol]
    best = scored[0][0]
    keep = [mol] + [t for sc, t in scored if sc >= best - margin]
    out, seen = [], set()
    for t in keep:
        smi = Chem.MolToSmiles(t)
        if smi not in seen:
            seen.add(smi)
            out.append(t)
    return out[:max_tautomers]


_ANION_PKA = {8: 4.0, 7: 9.0, 16: 8.0, 6: 10.0}


def find_sites(mol):
    """{atom_idx: {"deltas": {delta: typical pKa}, "names": [rule names]}}"""
    sites = {}
    for rule, patt, map_idx in _PATTERNS:
        for match in mol.GetSubstructMatches(patt, uniquify=False):
            i = match[map_idx]
            delta = -1 if rule.kind == "acid" else +1
            site = sites.setdefault(i, {"deltas": {}, "names": []})
            if delta in site["deltas"]:
                continue  # earlier, more specific rule already claimed this atom for this kind
            site["deltas"][delta] = rule.typical_pka
            site["names"].append(rule.name)
    # anions that survived neutralization (next to permanent cations) can be protonated
    for a in mol.GetAtoms():
        if a.GetFormalCharge() == -1 and a.GetAtomicNum() in _ANION_PKA:
            if any(n.GetFormalCharge() > 0 and n.GetAtomicNum() == 7 and
                   any(x.GetAtomicNum() == 8 and mol.GetBondBetweenAtoms(n.GetIdx(), x.GetIdx()).GetBondTypeAsDouble() == 2
                       for x in n.GetNeighbors()) for n in a.GetNeighbors()):
                continue  # nitro / nitramine oxygen: not a protonation site
            site = sites.setdefault(a.GetIdx(), {"deltas": {}, "names": []})
            site["deltas"].setdefault(+1, _ANION_PKA[a.GetAtomicNum()])
            site["names"].append("residual_anion")
    return sites


def _relevance(site):
    return min(abs(p - 7.0) for p in site["deltas"].values())


def _apply(mol, changes):
    rw = Chem.RWMol(mol)
    for idx, delta in changes:
        a = rw.GetAtomWithIdx(idx)
        h = a.GetTotalNumHs()
        if h + delta < 0:
            return None
        a.SetFormalCharge(a.GetFormalCharge() + delta)
        a.SetNumExplicitHs(h + delta)
        a.SetNoImplicit(True)
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def prepare_input(smiles):
    """Parsed, neutralized input molecule. Its atom indices are the ones used in each
    microstate's h_counts (tautomer enumeration and site changes keep atom order)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return _UNCHARGER.uncharge(mol)
    except Exception:
        return mol


def enumerate_microstates(smiles, max_tautomers=8, max_sites=10, charge_window=(-6, 6), taut_margin=3,
                          prune_log10=6.0, ph_range=(0.0, 14.0)):
    """Return list of dicts: smiles, charge, n_ionized, tautomer index, est_deficit (log10)."""
    mol = prepare_input(smiles)
    if mol is None:
        return []
    ph = np.arange(ph_range[0], ph_range[1] + 1e-9, 0.5)
    best = {}  # species key -> record with the fewest charged atoms
    for t_idx, taut in enumerate(_tautomers(mol, max_tautomers, taut_margin)):
        for a in taut.GetAtoms():
            a.SetNoImplicit(False)
        taut.UpdatePropertyCache(strict=False)
        sites = find_sites(taut)
        if len(sites) > max_sites:
            keep = sorted(sites, key=lambda i: _relevance(sites[i]))[:max_sites]
            sites = {i: sites[i] for i in keep}
        idxs = sorted(sites)
        options = [[0] + sorted(sites[i]["deltas"]) for i in idxs]
        # per site, per option: log10 deficit vs. the site's best option across the pH grid
        deficits = []
        for i, opts in zip(idxs, options):
            v = np.array([np.zeros_like(ph) if d == 0 else d * (sites[i]["deltas"][d] - ph) for d in opts])
            deficits.append(v.max(axis=0) - v)
        base_charge = Chem.GetFormalCharge(taut)
        for combo_idx in itertools.product(*[range(len(o)) for o in options]):
            combo = [options[k][j] for k, j in enumerate(combo_idx)]
            q = base_charge + sum(combo)
            if not (charge_window[0] <= q <= charge_window[1]):
                continue
            deficit = np.zeros_like(ph)
            for k, j in enumerate(combo_idx):
                deficit = deficit + deficits[k][j]
            est = float(deficit.min()) if len(idxs) else 0.0
            if est > prune_log10:
                continue
            m = _apply(taut, [(i, d) for i, d in zip(idxs, combo) if d != 0])
            if m is None:
                continue
            key = species_key(m)
            n_charged = sum(1 for a in m.GetAtoms() if a.GetFormalCharge() != 0)
            if key in best and best[key]["_n_charged"] <= n_charged:
                continue
            smi = Chem.MolToSmiles(m)
            order = list(m.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])
            best[key] = dict(smiles=smi, charge=q, n_ionized=sum(1 for d in combo if d != 0),
                             tautomer=t_idx, est_deficit=round(est, 2), _n_charged=n_charged,
                             # atom-level info in the (shared) input atom order, for building
                             # single-proton transitions: H count per atom and SMILES output order
                             h_counts=tuple(a.GetTotalNumHs() for a in m.GetAtoms()), smiles_order=order)
    return [{k: v for k, v in r.items() if k != "_n_charged"} for r in best.values()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("smiles", nargs="?", help="single SMILES (alternative to --input)")
    ap.add_argument("--input")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--id-col", default="molid")
    ap.add_argument("--output")
    ap.add_argument("--max-tautomers", type=int, default=8)
    ap.add_argument("--max-sites", type=int, default=10)
    ap.add_argument("--taut-margin", type=float, default=3)
    ap.add_argument("--prune-log10", type=float, default=6.0,
                    help="drop states estimated > this many log10 units below the best at every pH")
    ap.add_argument("--ph-min", type=float, default=0.0)
    ap.add_argument("--ph-max", type=float, default=14.0)
    args = ap.parse_args()

    if args.smiles:
        sites = find_sites(Chem.MolFromSmiles(args.smiles))
        print("sites:", {i: v["names"] for i, v in sites.items()})
        for r in enumerate_microstates(args.smiles, args.max_tautomers, args.max_sites, taut_margin=args.taut_margin, prune_log10=args.prune_log10, ph_range=(args.ph_min, args.ph_max)):
            print(f"{r['charge']:+d}  {r['smiles']}  (tautomer {r['tautomer']})")
        return
    if not args.input:
        sys.exit("give a SMILES or --input")
    df = pd.read_csv(args.input, sep="\t")
    rows = []
    for mid, smi in zip(df[args.id_col], df[args.smiles_col]):
        for r in enumerate_microstates(smi, args.max_tautomers, args.max_sites, taut_margin=args.taut_margin, prune_log10=args.prune_log10, ph_range=(args.ph_min, args.ph_max)):
            rows.append({args.id_col: mid, **{k: v for k, v in r.items() if k not in ("h_counts", "smiles_order")}})
    out = pd.DataFrame(rows)
    out.to_csv(args.output or sys.stdout, sep="\t", index=False)


if __name__ == "__main__":
    main()
