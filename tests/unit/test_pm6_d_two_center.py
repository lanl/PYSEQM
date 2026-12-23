"""PM6 two-center integrals of a d atom with its neighbours, against MOPAC's own values.

These caught the sign of the m = +-2 (dz2 d(x2-y2) | px px) integrals for a d atom with an s,p atom (visible only when a
third atom breaks the bond's axial symmetry: bent SO2) and the missing clamp of fluorine's negative hpp (OSF2: 3.5 kcal/mol).
"""

import json
from pathlib import Path

import pytest
import torch

from seqm.ElectronicStructure import Electronic_Structure
from seqm.Molecule import Molecule
from seqm.seqm_functions.constants import Constants
from seqm.seqm_functions.hcore import hcore

DATA = Path(__file__).resolve().parents[1] / "data"
VALENCE = {8: 6, 9: 7, 16: 6, 17: 7}
ATOMIC_NUMBER = {"O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17}
EV_TO_KCAL = 23.061  # MOPAC's, with OLDFPC

TWO_CENTER = json.loads((DATA / "mopac_pm6_two_center_integrals.json").read_text())["cases"]
HYPERVALENT = json.loads((DATA / "mopac_pm6_hypervalent_hf.json").read_text())["molecules"]


@pytest.mark.parametrize("case", TWO_CENTER, ids=[c["name"] for c in TWO_CENTER])
def test_two_center_integrals_match_mopac(device, case):
    torch.set_default_dtype(torch.float64)
    species = case["species"]
    odd = sum(VALENCE[z] for z in species) % 2 == 1
    parameters = {
        "method": "PM6",
        "scf_eps": 1.0e-8,
        "scf_converger": [1],
        "pair_outer_cutoff": 1.0e10,
        "UHF": True,
    }
    coordinates = torch.tensor(
        [[[0.0, 0.0, 0.0], case["second_atom_position"]]], dtype=torch.float64, device=device
    )
    molecule = Molecule(
        Constants().to(device),
        parameters,
        coordinates,
        torch.tensor([species], device=device),
        charges=torch.tensor([0], device=device),
        mult=torch.tensor([2 if odd else 1], device=device),
    ).to(device)
    w = hcore(molecule)[1].detach().cpu()
    # with d orbitals w is flat and holds the transposed 45x45 block of the one pair
    w = w.view(-1, 45, 45)[0].T if molecule.has_d else w[0]

    # rows: the packed orbital pairs of the second atom, columns those of the first
    rows, columns = case["shape"]
    expected = torch.tensor(case["w"], dtype=torch.float64)
    assert (w[:rows, :columns] - expected).abs().max() < 2.0e-6


@pytest.mark.parametrize("name", list(HYPERVALENT))
def test_heats_of_formation_of_hypervalent_molecules_match_mopac(device, name):
    torch.set_default_dtype(torch.float64)
    atoms = HYPERVALENT[name]["atoms"]
    parameters = {
        "method": "PM6",
        "scf_eps": 1.0e-11,
        "scf_converger": [1],
        "pair_outer_cutoff": 1.0e10,
        "analytical_gradient": [False],
    }
    species = torch.tensor([[ATOMIC_NUMBER[a[0]] for a in atoms]], device=device)
    coordinates = torch.tensor([[a[1:] for a in atoms]], dtype=torch.float64, device=device)
    molecule = Molecule(Constants().to(device), parameters, coordinates, species).to(device)
    Electronic_Structure(parameters).to(device)(molecule)
    assert float(molecule.Hf) * EV_TO_KCAL == pytest.approx(HYPERVALENT[name]["hf_kcal"], abs=2.0e-4)
