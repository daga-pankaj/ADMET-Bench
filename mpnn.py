"""Directed message-passing neural network (Chemprop D-MPNN) with a scikit-learn style interface.

The model reads featurized molecular graphs (chemprop MolGraph) instead of fingerprint vectors and
learns its own representation. Training is a plain PyTorch loop (Adam + Noam learning-rate schedule,
as in Chemprop) so no Lightning logs or checkpoints are written.

Atom removal for explanations deletes a node and its bonds from the graph, the graph analogue of
removing an atom's fingerprint environments.
"""
import os

import numpy as np
import torch
from chemprop import featurizers, nn as cnn
from chemprop.data.collate import BatchMolGraph
from chemprop.data.molgraph import MolGraph

# Set ADMET_GPU=1 to train on CUDA when available; trained weights are always moved back to CPU
DEVICE = "cuda" if os.environ.get("ADMET_GPU", "0") == "1" and torch.cuda.is_available() else "cpu"

# PyTorch and XGBoost/LightGBM ship separate OpenMP runtimes; once the boosters have run, a
# multi-threaded torch op deadlocks (macOS). Single-threaded torch avoids that at a modest cost.
torch.set_num_threads(1)

PREDICT_BATCH = 512


def _object_array(items):
    # Assign one by one: MolGraph is a tuple, which numpy would otherwise unpack into columns
    arr = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        arr[i] = item
    return arr


def remove_atom(mg, atom):
    """Molecular graph without one node and its edges (a lone atom is zeroed instead)"""
    if len(mg.V) == 1:
        return MolGraph(np.zeros_like(mg.V), mg.E, mg.edge_index, mg.rev_edge_index)
    keep = (mg.edge_index != atom).all(axis=0)
    new_pos = np.cumsum(keep) - 1
    edge_index = mg.edge_index[:, keep]
    edge_index = edge_index - (edge_index > atom)
    return MolGraph(np.delete(mg.V, atom, axis=0), mg.E[keep], edge_index, new_pos[mg.rev_edge_index[keep]])


class GraphFeaturizer:
    """Chemprop molecular graphs, a drop-in for featurizer.Featurizer when the model reads graphs.

    There are no fingerprint bits, so `environments` is empty and explanations are atom-level only.
    """

    n_bits = 0
    descriptors = False

    def __init__(self):
        self._f = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_f"] = None
        return state

    @property
    def f(self):
        if self._f is None:
            self._f = featurizers.SimpleMoleculeMolGraphFeaturizer()
        return self._f

    def describe(self):
        return "molecular graph (learned features)"

    def transform(self, mols):
        return _object_array([self.f(m) for m in mols])

    def environments(self, mol):
        return {}

    def atom_removed_matrix(self, mol, envs=None):
        """Row 0 is the intact graph; row i+1 has atom i removed"""
        mg = self.f(mol)
        return _object_array([mg] + [remove_atom(mg, i) for i in range(mol.GetNumAtoms())])


class MPNNModel:
    """Chemprop D-MPNN regressor or binary classifier on GraphFeaturizer output"""

    def __init__(self, task="regression", seed=42, epochs=50, depth=3, hidden=300, ffn_hidden=300,
                 ffn_layers=1, dropout=0.0, batch_size=64, max_lr=1e-3):
        self.task = task
        self.seed = seed
        self.epochs = epochs
        self.depth = depth
        self.hidden = hidden
        self.ffn_hidden = ffn_hidden
        self.ffn_layers = ffn_layers
        self.dropout = dropout
        self.batch_size = batch_size
        self.max_lr = max_lr
        self.y_mean, self.y_std = 0.0, 1.0
        self._net = None
        self._weights = None

    @property
    def classifier(self):
        return self.task == "classification"

    def get_params(self):
        keys = ("task", "seed", "epochs", "depth", "hidden", "ffn_hidden", "ffn_layers", "dropout",
                "batch_size", "max_lr")
        return {k: getattr(self, k) for k in keys}

    # Pickle weights as NumPy arrays; the torch modules are rebuilt on first use after loading
    def __getstate__(self):
        state = self.__dict__.copy()
        if self._net is not None:
            state["_weights"] = {k: v.detach().cpu().numpy() for k, v in self._net.state_dict().items()}
        state["_net"] = None
        return state

    def _build(self):
        f = featurizers.SimpleMoleculeMolGraphFeaturizer()
        ffn = cnn.BinaryClassificationFFN if self.classifier else cnn.RegressionFFN
        return torch.nn.ModuleDict({
            "mp": cnn.BondMessagePassing(d_v=f.atom_fdim, d_e=f.bond_fdim, d_h=self.hidden, depth=self.depth,
                                         dropout=self.dropout),
            "agg": cnn.NormAggregation(),
            "ffn": ffn(input_dim=self.hidden, hidden_dim=self.ffn_hidden, n_layers=self.ffn_layers,
                       dropout=self.dropout),
        })

    @property
    def net(self):
        if self._net is None:
            self._net = self._build()
            if self._weights is not None:
                self._net.load_state_dict({k: torch.from_numpy(v) for k, v in self._weights.items()})
                self._weights = None
            self._net.eval()
        return self._net

    def _forward(self, net, graphs, device):
        bmg = BatchMolGraph(list(graphs))
        bmg.to(device)
        H = net["mp"](bmg)
        # Raw output: regression in scaled units, classification as logits
        return net["ffn"].train_step(net["agg"](H, bmg.batch)).squeeze(-1)

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        y = np.asarray(y, dtype=np.float32)
        if not self.classifier:
            self.y_mean, self.y_std = float(y.mean()), float(y.std()) or 1.0
            y = (y - self.y_mean) / self.y_std

        net = self._build().to(DEVICE)
        n = len(y)
        steps_per_epoch = int(np.ceil(n / self.batch_size))
        warmup, total = 2 * steps_per_epoch, max(self.epochs * steps_per_epoch, 2 * steps_per_epoch + 1)
        init_lr, final_lr = self.max_lr / 10, self.max_lr / 10

        def noam(step):
            # Linear warm-up to max_lr, then exponential decay to final_lr (relative to max_lr)
            if step < warmup:
                return (init_lr + (self.max_lr - init_lr) * step / warmup) / self.max_lr
            return (final_lr / self.max_lr) ** ((step - warmup) / (total - warmup))

        opt = torch.optim.Adam(net.parameters(), lr=self.max_lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, noam)
        loss_fn = torch.nn.BCEWithLogitsLoss() if self.classifier else torch.nn.MSELoss()
        target = torch.from_numpy(y).to(DEVICE)

        net.train()
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                loss = loss_fn(self._forward(net, X[idx], DEVICE), target[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()

        self._net = net.cpu().eval()
        self._weights = None
        return self

    def _raw(self, X):
        net = self.net
        with torch.no_grad():
            out = [self._forward(net, X[i:i + PREDICT_BATCH], "cpu").numpy()
                   for i in range(0, len(X), PREDICT_BATCH)]
        return np.concatenate(out) if out else np.zeros(0)

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self._raw(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        if self.classifier:
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
        return self._raw(X) * self.y_std + self.y_mean
