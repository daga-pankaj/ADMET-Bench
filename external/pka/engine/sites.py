"""Atom-level helpers for protonation microstates.

- map_microstates(a, b): heavy-atom mapping between two microstates of the same molecule,
  ignoring charges, H counts, and bond orders (so tautomers/resonance forms map).
- proton_site(a_smiles, b_smiles): atom in microstate a that loses a proton going to b
  (b has one fewer proton).
- species_key(smiles): resonance-invariant key (RDKit Mesomer hash) for comparing microstates.
"""
from rdkit import Chem
from rdkit.Chem import rdMolHash


def _skeleton(mol):
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(True)
        a.SetIsAromatic(False)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    return m


def map_microstates(mol_a, mol_b):
    """Return tuple t with t[i] = index in mol_b of atom i of mol_a, or None."""
    if mol_a.GetNumAtoms() != mol_b.GetNumAtoms():
        return None
    match = _skeleton(mol_b).GetSubstructMatch(_skeleton(mol_a))
    return match if len(match) == mol_a.GetNumAtoms() else None


def proton_site(a_smiles, b_smiles):
    """Atom index (in a) that loses a proton in a -> b, plus the number of atoms whose H count
    changed (1 = clean single-site transition, >1 = coupled tautomeric rearrangement).
    Returns (None, 0) if the microstates cannot be mapped or no atom loses H."""
    a, b = Chem.MolFromSmiles(a_smiles), Chem.MolFromSmiles(b_smiles)
    if a is None or b is None:
        return None, 0
    mp = map_microstates(a, b)
    if mp is None:
        return None, 0
    lost, changed = [], 0
    for i, j in enumerate(mp):
        ai, bj = a.GetAtomWithIdx(i), b.GetAtomWithIdx(j)
        dh = ai.GetTotalNumHs() - bj.GetTotalNumHs()
        if dh != 0:
            changed += 1
        if dh > 0:
            lost.append((i, ai.GetFormalCharge() - bj.GetFormalCharge()))
    if not lost:
        return None, changed
    # prefer the atom whose own charge drops by one (true deprotonation center)
    lost.sort(key=lambda t: t[1] != 1)
    return lost[0][0], changed


def species_key(smiles):
    """Resonance- and stereo-invariant key (stereo is irrelevant to protonation state)."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else Chem.Mol(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return rdMolHash.MolHash(mol, rdMolHash.HashFunction.Mesomer)
