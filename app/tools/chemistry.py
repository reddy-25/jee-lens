"""Chemistry tools built on RDKit: element data and molecule properties from SMILES."""

from __future__ import annotations

from typing import Any

from app.tools.base import Tool, ToolError

# Pauling electronegativities for elements JEE uses; RDKit does not ship them.
PAULING = {
    "H": 2.20,
    "Li": 0.98,
    "Be": 1.57,
    "B": 2.04,
    "C": 2.55,
    "N": 3.04,
    "O": 3.44,
    "F": 3.98,
    "Na": 0.93,
    "Mg": 1.31,
    "Al": 1.61,
    "Si": 1.90,
    "P": 2.19,
    "S": 2.58,
    "Cl": 3.16,
    "K": 0.82,
    "Ca": 1.00,
    "Sc": 1.36,
    "Ti": 1.54,
    "V": 1.63,
    "Cr": 1.66,
    "Mn": 1.55,
    "Fe": 1.83,
    "Co": 1.88,
    "Ni": 1.91,
    "Cu": 1.90,
    "Zn": 1.65,
    "Ga": 1.81,
    "Ge": 2.01,
    "As": 2.18,
    "Se": 2.55,
    "Br": 2.96,
    "Kr": 3.00,
    "Rb": 0.82,
    "Sr": 0.95,
    "Ag": 1.93,
    "Cd": 1.69,
    "Sn": 1.96,
    "Sb": 2.05,
    "Te": 2.10,
    "I": 2.66,
    "Xe": 2.60,
    "Cs": 0.79,
    "Ba": 0.89,
    "Pt": 2.28,
    "Au": 2.54,
    "Hg": 2.00,
    "Pb": 2.33,
}

_ORDER = [
    "1s",
    "2s",
    "2p",
    "3s",
    "3p",
    "4s",
    "3d",
    "4p",
    "5s",
    "4d",
    "5p",
    "6s",
    "4f",
    "5d",
    "6p",
    "7s",
    "5f",
    "6d",
    "7p",
]
_CAPACITY = {"s": 2, "p": 6, "d": 10, "f": 14}
# Common exceptions to the Aufbau filling order.
_EXCEPTIONS = {
    24: "[Ar] 3d5 4s1",
    29: "[Ar] 3d10 4s1",
    42: "[Kr] 4d5 5s1",
    47: "[Kr] 4d10 5s1",
    79: "[Xe] 4f14 5d10 6s1",
}


def electron_configuration(z: int) -> str:
    if z in _EXCEPTIONS:
        return _EXCEPTIONS[z]
    parts, left = [], z
    for orbital in _ORDER:
        if left <= 0:
            break
        n = min(left, _CAPACITY[orbital[-1]])
        parts.append(f"{orbital}{n}")
        left -= n
    return " ".join(parts)


def element_tool() -> Tool:
    async def run(symbol: str) -> dict[str, Any]:
        from rdkit import Chem

        table = Chem.GetPeriodicTable()
        sym = symbol.strip().capitalize()
        try:
            z = table.GetAtomicNumber(sym)
        except Exception as exc:
            raise ToolError(f"unknown element {symbol!r}") from exc
        if z <= 0:
            raise ToolError(f"unknown element {symbol!r}")
        return {
            "symbol": sym,
            "atomic_number": z,
            "atomic_mass": round(table.GetAtomicWeight(z), 4),
            "valence_electrons": table.GetNOuterElecs(z),
            "electron_configuration": electron_configuration(z),
            "pauling_electronegativity": PAULING.get(sym),
            "covalent_radius_angstrom": table.GetRcovalent(z),
        }

    return Tool(
        name="element_info",
        description=(
            "Periodic table data for an element symbol (e.g. Fe, Cl): atomic number, atomic mass, valence "
            "electrons, ground-state electron configuration, Pauling electronegativity, covalent radius. Use for "
            "molar masses, oxidation states, d-electron counts and periodic trends."
        ),
        parameters={
            "type": "object",
            "properties": {"symbol": {"type": "string", "description": "element symbol, e.g. Mn"}},
            "required": ["symbol"],
        },
        handler=run,
        tags=("chemistry",),
    )


def molecule_tool() -> Tool:
    async def run(smiles: str) -> dict[str, Any]:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
        from rdkit.Chem.EnumerateStereoisomers import (
            EnumerateStereoisomers,
            StereoEnumerationOptions,
        )

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ToolError(f"invalid SMILES {smiles!r}")
        formula = rdMolDescriptors.CalcMolFormula(mol)
        counts: dict[str, int] = {}
        for atom in Chem.AddHs(mol).GetAtoms():
            counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
        c, h, n = counts.get("C", 0), counts.get("H", 0), counts.get("N", 0)
        halogens = sum(counts.get(x, 0) for x in ("F", "Cl", "Br", "I"))
        options = StereoEnumerationOptions(onlyUnassigned=True, maxIsomers=256, unique=True)
        stereo = len(list(EnumerateStereoisomers(mol, options=options)))
        return {
            "smiles": Chem.MolToSmiles(mol),
            "formula": formula,
            "molar_mass": round(Descriptors.MolWt(mol), 3),  # type: ignore[attr-defined]
            "degree_of_unsaturation": (2 * c + 2 + n - h - halogens) / 2 if c else None,
            "rings": rdMolDescriptors.CalcNumRings(mol),
            "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "chiral_centers": len(
                Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
            ),
            "stereoisomers": stereo,
            "h_bond_donors": rdMolDescriptors.CalcNumHBD(mol),
            "h_bond_acceptors": rdMolDescriptors.CalcNumHBA(mol),
            "formal_charge": Chem.GetFormalCharge(mol),
        }

    return Tool(
        name="molecule_info",
        description=(
            "Properties of an organic molecule from its SMILES string with RDKit: molecular formula, molar mass, "
            "degree of unsaturation, rings, aromatic rings, chiral centres, number of stereoisomers, H-bond "
            "donors/acceptors, formal charge. Use for isomer counts, IUPAC-structure checks and reaction products."
        ),
        parameters={
            "type": "object",
            "properties": {"smiles": {"type": "string", "description": "SMILES, e.g. CC(O)C(=O)O"}},
            "required": ["smiles"],
        },
        handler=run,
        tags=("chemistry",),
    )
