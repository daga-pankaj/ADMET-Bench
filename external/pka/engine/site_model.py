"""Per-site pKa model shared by training (baseline_site_chemprop.py) and inference (pka_engine.py).

SiteModel: a chemprop D-MPNN encodes the protonated (A) and deprotonated (B) microstate; the readout
[h_site(A), h_site(B), mean_atoms(A)] goes through an FFN to the micro pKa of the A -> B transition.
"""
import numpy as np
import torch
from chemprop import featurizers, nn as cnn
from chemprop.data import BatchMolGraph
from rdkit import Chem


class GraphCache:
    def __init__(self):
        self.feat = featurizers.SimpleMoleculeMolGraphFeaturizer()
        self.cache = {}

    def __call__(self, smi):
        if smi not in self.cache:
            self.cache[smi] = self.feat(Chem.MolFromSmiles(smi))
        return self.cache[smi]


def collate(df, graphs, device):
    def side(col, site_col):
        mgs = [graphs(s) for s in df[col]]
        offsets = np.cumsum([0] + [mg.V.shape[0] for mg in mgs[:-1]])
        bmg = BatchMolGraph(mgs)
        bmg.to(device)
        site = torch.as_tensor(offsets + df[site_col].to_numpy(), dtype=torch.long, device=device)
        return bmg, site

    A, sa = side("smiles_prot", "site_prot")
    B, sb = side("smiles_deprot", "site_deprot")
    y = torch.as_tensor(df["pKa"].to_numpy().copy(), dtype=torch.float32, device=device)
    return A, sa, B, sb, y


class SiteModel(torch.nn.Module):
    def __init__(self, d_h=300, depth=4, dropout=0.1, y_mean=6.0):
        super().__init__()
        self.mp = cnn.BondMessagePassing(d_h=d_h, depth=depth, dropout=dropout)
        self.agg = cnn.MeanAggregation()
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(3 * d_h, d_h), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(d_h, d_h), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(d_h, 1),
        )
        self.y_mean = y_mean

    def forward(self, A, sa, B, sb):
        HA, HB = self.mp(A), self.mp(B)
        z = torch.cat([HA[sa], HB[sb], self.agg(HA, A.batch)], dim=1)
        return self.ffn(z).squeeze(-1) + self.y_mean
