import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

DESCRIPTOR_NAMES = [name for name, _ in Descriptors._descList]

# Keep descriptor values inside float32 range (Ipc and friends overflow)
_DESC_CLIP = 1e10

_fragment_chooser = rdMolStandardize.LargestFragmentChooser()


def standardize(smiles):
    """Parse SMILES and keep the largest fragment (strips salts/solvents). None if unparsable."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return _fragment_chooser.choose(mol)


class Featurizer:
    """Morgan fingerprints (optionally + RDKit descriptors) with atom-level bookkeeping.

    Fingerprint features are the only ones that can be mapped back onto atoms; descriptors
    describe the whole molecule.
    """

    def __init__(self, radius=2, n_bits=2048, counts=True, descriptors=False):
        self.radius = radius
        self.n_bits = n_bits
        self.counts = counts
        self.descriptors = descriptors
        self._gen = None

    # Fingerprint generators are not picklable; rebuild after loading
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_gen"] = None
        return state

    @property
    def gen(self):
        if self._gen is None:
            self._gen = rdFingerprintGenerator.GetMorganGenerator(radius=self.radius, fpSize=self.n_bits)
        return self._gen

    @property
    def feature_names(self):
        names = [f"Morgan_{i}" for i in range(self.n_bits)]
        if self.descriptors:
            names += DESCRIPTOR_NAMES
        return names

    def describe(self):
        kind = "count" if self.counts else "bit"
        text = f"Morgan r={self.radius}, {self.n_bits} {kind}s"
        return text + " + RDKit descriptors" if self.descriptors else text

    def fingerprint_counts(self, mol):
        return self.gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)

    def descriptor_vector(self, mol):
        values = Descriptors.CalcMolDescriptors(mol, missingVal=0.0)
        arr = np.array([values[n] for n in DESCRIPTOR_NAMES], dtype=np.float64)
        arr = np.nan_to_num(arr, nan=0.0, posinf=_DESC_CLIP, neginf=-_DESC_CLIP)
        return np.clip(arr, -_DESC_CLIP, _DESC_CLIP).astype(np.float32)

    def _assemble(self, counts, desc):
        fp = counts if self.counts else (counts > 0).astype(np.float32)
        return np.concatenate([fp, desc], axis=-1) if desc is not None else fp

    def transform(self, mols):
        """Feature matrix for a list of RDKit mols"""
        rows = []
        for mol in mols:
            desc = self.descriptor_vector(mol) if self.descriptors else None
            rows.append(self._assemble(self.fingerprint_counts(mol), desc))
        return np.vstack(rows) if rows else np.zeros((0, len(self.feature_names)), dtype=np.float32)

    def environments(self, mol):
        """Map each set fingerprint bit to its atom environments.

        Returns {bit: [(center, radius, atom_ids, bond_ids), ...]}, one entry per occurrence,
        so len(entries) equals the bit's count.
        """
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateBitInfoMap()
        self.gen.GetCountFingerprint(mol, additionalOutput=ao)

        envs = {}
        for bit, occurrences in ao.GetBitInfoMap().items():
            entries = []
            for center, radius in occurrences:
                atoms, bonds = {center}, []
                if radius > 0:
                    bonds = list(Chem.FindAtomEnvironmentOfRadiusN(mol, radius, center))
                    for b in bonds:
                        bond = mol.GetBondWithIdx(b)
                        atoms.update((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
                entries.append((center, radius, sorted(atoms), bonds))
            envs[bit] = entries
        return envs

    def bit_info(self, mol):
        """RDKit-style bitInfo dict {bit: ((center, radius), ...)} for Draw.DrawMorganBit"""
        return {bit: tuple((c, r) for c, r, _, _ in entries) for bit, entries in self.environments(mol).items()}

    def atom_removed_matrix(self, mol, envs=None):
        """Features of the molecule followed by one row per atom with that atom's environments removed.

        Same idea as rdkit SimilarityMaps.GetMorganFingerprint(mol, atomId): every fingerprint
        occurrence that touches the atom is subtracted. Descriptors are held at the full-molecule value.
        Row 0 is the intact molecule; row i+1 has atom i removed.
        """
        envs = envs if envs is not None else self.environments(mol)
        counts = self.fingerprint_counts(mol)
        desc = self.descriptor_vector(mol) if self.descriptors else None

        n_atoms = mol.GetNumAtoms()
        removed = np.tile(counts, (n_atoms, 1))
        for bit, entries in envs.items():
            for _, _, atoms, _ in entries:
                removed[atoms, bit] -= 1

        all_counts = np.vstack([counts[None, :], removed])
        if desc is not None:
            desc = np.tile(desc, (n_atoms + 1, 1))
        return self._assemble(all_counts, desc)
