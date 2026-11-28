"""
pKa inference engine: SMILES -> microstates -> micro pKa -> consistent microstate free energies ->
macro pKa, microstate populations, speciation, charge state at any pH.

Used by pka_predictor.py (CLI / evaluation) and the pKa-Bench web app. Depends only on
enumerator.py, sites.py and site_model.py plus a model bundle directory containing
model_seed*.pt, args.json and bundle.json (y_mean, optional training set for the
applicability domain).

Thermodynamics (pKa units): micro pKa(A -> B) = g_B - g_A, fitted by weighted least squares;
P(s | pH) ∝ 10^(-g_s - q_s * pH); macro pKa(q -> q-1) = geff(q-1) - geff(q),
geff(q) = -log10 Σ_{s in q} 10^(-g_s).
"""
import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from enumerator import enumerate_microstates, prepare_input
from site_model import GraphCache, SiteModel, collate

RDLogger.DisableLog("rdApp.*")
CHARGE_CLASS = {1: "negative", 2: "zwitterion", 3: "neutral", 4: "positive"}
_AD_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# ---------------------------------------------------------------- microstate graph
def microstate_graph(smiles, max_states=128):
    """Enumerate microstates and single-proton transitions. Returns (states, edges); each edge is
    (i_prot, i_deprot, site index in prot SMILES, site index in deprot SMILES, input atom index)."""
    states = enumerate_microstates(smiles)
    if len(states) > max_states:
        states = sorted(states, key=lambda s: s["est_deficit"])[:max_states]
    by_charge = {}
    for i, s in enumerate(states):
        by_charge.setdefault(s["charge"], []).append(i)
    H = [np.asarray(s["h_counts"]) for s in states]
    edges = []
    for q, idx_a in by_charge.items():
        for a in idx_a:
            for b in by_charge.get(q - 1, []):
                if len(H[a]) != len(H[b]):
                    continue
                d = H[a] - H[b]
                nz = np.flatnonzero(d)
                if len(nz) == 1 and d[nz[0]] == 1:
                    atom = int(nz[0])
                    edges.append((a, b, states[a]["smiles_order"].index(atom),
                                  states[b]["smiles_order"].index(atom), atom))
    return states, edges


def edge_frame(states, edges):
    return pd.DataFrame([dict(smiles_prot=states[e[0]]["smiles"], site_prot=e[2],
                              smiles_deprot=states[e[1]]["smiles"], site_deprot=e[3]) for e in edges])


# ---------------------------------------------------------------- micro pKa model
class SiteEnsemble:
    """Ensemble of SiteModel checkpoints from a model directory."""

    def __init__(self, model_dir, device="cpu", y_mean=None):
        with open(os.path.join(model_dir, "args.json")) as fh:
            a = json.load(fh)
        bundle_json = os.path.join(model_dir, "bundle.json")
        if y_mean is None and os.path.exists(bundle_json):
            with open(bundle_json) as fh:
                y_mean = json.load(fh)["y_mean"]
        if y_mean is None:
            raise ValueError("y_mean unknown: provide bundle.json or y_mean")
        self.device = torch.device(device)
        self.models = []
        for ckpt in sorted(glob.glob(os.path.join(model_dir, "model_seed*.pt"))):
            m = SiteModel(d_h=a["hidden"], depth=a["depth"], dropout=a["dropout"], y_mean=y_mean).to(self.device)
            m.load_state_dict(torch.load(ckpt, map_location=self.device))
            m.eval()
            self.models.append(m)
        if not self.models:
            raise FileNotFoundError(f"no model_seed*.pt in {model_dir}")
        self.graphs = GraphCache()

    @torch.no_grad()
    def predict(self, df, batch_size=256):
        """df columns smiles_prot, site_prot, smiles_deprot, site_deprot -> (n_models x n) array"""
        df = df.reset_index(drop=True).assign(pKa=0.0)
        P = np.empty((len(self.models), len(df)), dtype=np.float32)
        for i in range(0, len(df), batch_size):
            A, sa, B, sb, _ = collate(df.iloc[i:i + batch_size], self.graphs, self.device)
            for k, m in enumerate(self.models):
                P[k, i:i + batch_size] = m(A, sa, B, sb).cpu().numpy()
        return P


# ---------------------------------------------------------------- thermodynamics
def solve_free_energies(n_states, edges, pka, std, sigma0=0.3):
    """Weighted least squares for g (pKa units) on the largest connected component.
    Returns g (nan outside the component) and the RMS cycle residual."""
    if n_states == 0:
        return np.array([]), np.nan
    g = np.full(n_states, np.nan)
    if not edges:
        g[0] = 0.0
        return g, 0.0
    a = np.array([e[0] for e in edges])
    b = np.array([e[1] for e in edges])
    adj = coo_matrix((np.ones(len(edges)), (a, b)), shape=(n_states, n_states))
    _, labels = connected_components(adj, directed=False)
    comp = np.bincount(labels[np.concatenate([a, b])]).argmax()
    nodes = np.flatnonzero(labels == comp)
    col = {n: k for k, n in enumerate(nodes)}
    keep = [k for k in range(len(edges)) if labels[a[k]] == comp]
    M = np.zeros((len(keep), len(nodes)))
    y = np.zeros(len(keep))
    w = 1.0 / np.sqrt(np.asarray(std)[keep] ** 2 + sigma0 ** 2)
    for r, k in enumerate(keep):
        M[r, col[b[k]]] = 1.0
        M[r, col[a[k]]] = -1.0
        y[r] = pka[k]
    sol, *_ = np.linalg.lstsq((M * w[:, None])[:, 1:], y * w, rcond=None)  # gauge: g(first node) = 0
    gc = np.concatenate([[0.0], sol])
    g[nodes] = gc
    return g, float(np.sqrt(np.mean((M @ gc - y) ** 2)))


def _lse10(x):
    x = np.asarray(x, dtype=float)
    m = x.max()
    return m + np.log10(np.sum(10 ** (x - m)))


def _n_charged(smiles, sign):
    mol = Chem.MolFromSmiles(smiles)
    return sum(1 for a in mol.GetAtoms() if np.sign(a.GetFormalCharge()) == sign)


def charge_class(smiles):
    mol = Chem.MolFromSmiles(smiles)
    q = Chem.GetFormalCharge(mol)
    if q < 0:
        return 1
    if q > 0:
        return 4
    return 2 if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()) else 3


def microstate_table(states, g, ph=7.4):
    ok = ~np.isnan(g)
    st = pd.DataFrame([dict(idx=i, smiles=s["smiles"], charge=s["charge"]) for i, s in enumerate(states)])[ok].copy()
    st["g"] = g[ok]
    geff = st.groupby("charge")["g"].apply(lambda v: -_lse10(-v.to_numpy()))
    st["share_in_charge"] = 10 ** (-(st["g"] - st["charge"].map(geff)))
    logw = -st["g"] - st["charge"] * ph
    st["population"] = 10 ** (logw - _lse10(logw.to_numpy()))
    return st.sort_values(["charge", "g"], ascending=[False, True]).reset_index(drop=True), geff


def macro_table(states, edges, g, geff, st):
    """Macro pKa per charge transition with acid/base type and dominant ionizing atom."""
    share = dict(zip(st["idx"], st["share_in_charge"]))
    rows = []
    for q in sorted(geff.index, reverse=True):
        if q - 1 not in geff.index:
            continue
        hi = st[st["charge"] == q].iloc[0]["smiles"]
        lo = st[st["charge"] == q - 1].iloc[0]["smiles"]
        lost_pos = _n_charged(hi, 1) - _n_charged(lo, 1)
        gained_neg = _n_charged(lo, -1) - _n_charged(hi, -1)
        kind = "base" if lost_pos > 0 >= gained_neg else "acid" if gained_neg > 0 >= lost_pos else "mixed"
        cand = [(share.get(e[0], 0) * share.get(e[1], 0), e[4]) for e in edges
                if states[e[0]]["charge"] == q and e[0] in share and e[1] in share]
        atom = max(cand)[1] if cand else None
        rows.append(dict(transition=f"{q}>>{q - 1}", q_from=q, pKa=float(geff[q - 1] - geff[q]),
                         type=kind, site_atom=atom, dominant_prot=hi, dominant_deprot=lo))
    return pd.DataFrame(rows)


def speciation(st, ph_grid=None):
    """Fraction of each charge state over pH (long format: pH, charge, fraction)."""
    ph_grid = np.arange(0, 14.01, 0.1) if ph_grid is None else ph_grid
    out = []
    for ph in ph_grid:
        logw = -st["g"].to_numpy() - st["charge"].to_numpy() * ph
        p = 10 ** (logw - _lse10(logw))
        for q, f in pd.Series(p).groupby(st["charge"].to_numpy()).sum().items():
            out.append(dict(pH=round(float(ph), 2), charge=int(q), fraction=float(f)))
    return pd.DataFrame(out)


AD_FILE = "ad_fingerprints.npz"


def write_ad_fingerprints(smiles, path):
    """Applicability-domain file: shuffled, bit-packed Morgan fingerprints of the training molecules.
    No SMILES, IDs or pKa values, so a deployed model never carries training structures."""
    bits, n_bits = [], _AD_GEN.GetFingerprint(Chem.MolFromSmiles("C")).GetNumBits()
    for s in dict.fromkeys(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            bits.append(np.packbits(np.array(list(_AD_GEN.GetFingerprint(mol)), dtype=np.uint8)))
    bits = np.array(bits)
    np.random.default_rng().shuffle(bits)
    np.savez_compressed(path, bits=bits, n_bits=np.int32(n_bits))
    return len(bits)


def load_ad_fingerprints(path):
    d = np.load(path)
    n_bits, fps = int(d["n_bits"]), []
    for row in d["bits"]:
        fp = DataStructs.ExplicitBitVect(n_bits)
        fp.SetBitsFromList(np.flatnonzero(np.unpackbits(row)[:n_bits]).tolist())
        fps.append(fp)
    return fps


def domain_label(sim):
    if sim is None or np.isnan(sim):
        return ""
    return "In domain" if sim >= 0.6 else "Borderline" if sim >= 0.4 else "Out of domain"


# ---------------------------------------------------------------- predictor
@dataclass
class PkaResult:
    smiles: str
    input_mol: object = None
    error: str = ""
    states: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    g: np.ndarray = None
    cycle_rms: float = float("nan")
    macro: pd.DataFrame = None
    microstates: pd.DataFrame = None
    ph: float = 7.4
    nn_similarity: float = float("nan")  # similarity only: training structures are never exposed

    @property
    def ok(self):
        return not self.error

    @property
    def domain(self):
        return domain_label(self.nn_similarity)

    def summary(self):
        """Headline numbers at self.ph."""
        st = self.microstates
        dom = st.sort_values("population", ascending=False).iloc[0]
        by_q = st.groupby("charge")["population"].sum()
        uncharged = st[[charge_class(s) == 3 for s in st["smiles"]]]["population"].sum()
        m = self.macro if self.macro is not None else pd.DataFrame()
        acids = m[(m["type"] == "acid") & m["pKa"].between(-2, 16)].sort_values("pKa") if len(m) else m
        bases = m[(m["type"] == "base") & m["pKa"].between(-2, 16)].sort_values("pKa", ascending=False) if len(m) else m
        pick = lambda d, i: float(d["pKa"].iloc[i]) if len(d) > i else np.nan
        return {
            "most acidic pKa": pick(acids, 0), "2nd acidic pKa": pick(acids, 1),
            "most basic pKa": pick(bases, 0), "2nd basic pKa": pick(bases, 1),
            f"dominant charge (pH {self.ph:g})": int(by_q.idxmax()),
            f"dominant charge % (pH {self.ph:g})": round(100 * float(by_q.max()), 1),
            f"charge class (pH {self.ph:g})": CHARGE_CLASS[charge_class(dom["smiles"])],
            f"dominant microstate (pH {self.ph:g})": dom["smiles"],
            f"dominant microstate % (pH {self.ph:g})": round(100 * float(dom["population"]), 1),
            f"fraction uncharged (pH {self.ph:g})": round(float(uncharged), 4),
            "max pKa std (ensemble)": float(m["pKa_std"].max()) if len(m) else np.nan,
            "n microstates": len(st), "cycle RMS": round(self.cycle_rms, 3),
            "max similarity to training": round(self.nn_similarity, 3) if not np.isnan(self.nn_similarity) else np.nan,
            "domain": self.domain,
        }


class PkaPredictor:
    def __init__(self, model_dir, device="cpu", max_states=128, y_mean=None):
        self.ensemble = SiteEnsemble(model_dir, device, y_mean)
        self.max_states = max_states
        ad = os.path.join(model_dir, AD_FILE)
        self.train_fps = load_ad_fingerprints(ad) if os.path.exists(ad) else []

    def _nearest(self, mol):
        if not self.train_fps or mol is None:
            return np.nan
        return float(max(DataStructs.BulkTanimotoSimilarity(_AD_GEN.GetFingerprint(mol), self.train_fps)))

    def _finish(self, res, P):
        """Solve thermodynamics for the ensemble mean and for each member (uncertainty)."""
        mean, std = P.mean(0), P.std(0)
        g, rms = solve_free_energies(len(res.states), res.edges, mean, std)
        res.g, res.cycle_rms = g, rms
        st, geff = microstate_table(res.states, g, res.ph)
        res.microstates = st
        res.macro = macro_table(res.states, res.edges, g, geff, st)
        if len(res.macro):
            per_model = []
            for k in range(P.shape[0]):
                gk, _ = solve_free_energies(len(res.states), res.edges, P[k], std)
                _, ek = microstate_table(res.states, gk, res.ph)
                per_model.append([ek.get(q - 1, np.nan) - ek.get(q, np.nan) for q in res.macro["q_from"]])
            res.macro["pKa_std"] = np.nanstd(np.array(per_model), axis=0)
        return res

    def predict_batch(self, smiles_list, ph=7.4, progress=None):
        results = []
        for i, smi in enumerate(smiles_list):
            res = PkaResult(smiles=smi, ph=ph)
            res.input_mol = prepare_input(smi) if isinstance(smi, str) else None
            if res.input_mol is None:
                res.error = "could not parse SMILES"
            else:
                try:
                    res.states, res.edges = microstate_graph(smi, self.max_states)
                    if not res.states:
                        res.error = "no microstates generated"
                except Exception as e:  # enumeration failure on exotic input
                    res.error = f"enumeration failed: {e}"
                res.nn_similarity = self._nearest(res.input_mol)
            results.append(res)
            if progress:
                progress((i + 1) / len(smiles_list) * 0.5, f"enumerated {i + 1}/{len(smiles_list)}")
        frames, owners = [], []
        for k, r in enumerate(results):
            if r.ok and r.edges:
                frames.append(edge_frame(r.states, r.edges))
                owners += [k] * len(r.edges)
        P_all = self.ensemble.predict(pd.concat(frames, ignore_index=True)) if frames else None
        owners = np.asarray(owners)
        for k, r in enumerate(results):
            if not r.ok:
                continue
            P = P_all[:, owners == k] if P_all is not None and r.edges else np.zeros((len(self.ensemble.models), 0))
            self._finish(r, P)
            if progress:
                progress(0.5 + (k + 1) / len(results) * 0.5, f"solved {k + 1}/{len(results)}")
        return results

    def predict(self, smiles, ph=7.4):
        return self.predict_batch([smiles], ph)[0]

    @staticmethod
    def at_ph(res, ph):
        """Re-evaluate populations of an existing result at another pH (no model call)."""
        st, _ = microstate_table(res.states, res.g, ph)
        res.microstates, res.ph = st, ph
        return res
