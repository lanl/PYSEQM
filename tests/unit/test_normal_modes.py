import math

import pytest
import torch

import seqm.seqm_functions.diat_overlap_PM6_SP as overlap_module
import seqm.seqm_functions.fock as fock_module
import seqm.seqm_functions.two_elec_two_center_int as two_center_module
from seqm.basics import Force
from seqm.Molecule import Molecule
from seqm.seqm_functions.constants import Constants


@pytest.fixture(autouse=True)
def _uncompiled_kernels(monkeypatch):
    """MD tests leave compiled kernels enabled module-wide; the Hessian needs double backward, which they lack."""
    monkeypatch.setattr(two_center_module, "_rotate_sp_integrals_dispatch", None)
    monkeypatch.setattr(fock_module, "_fock_sp_dispatch", None)
    monkeypatch.setattr(overlap_module, "_set_dispatch", None)


def _frequencies(device, species, coordinates, capsys):
    parameters = {
        "method": "AM1",
        "scf_eps": 1.0e-12,
        "scf_converger": [2, 0.0],
        "scf_backward": 2,
        "normal modes": True,
        "sp2": [False],
        "eig": False,
        "pair_outer_cutoff": 1.0e10,
        "torch_compile": False,
    }
    species = torch.tensor([species], device=device)
    coordinates = torch.tensor([coordinates], dtype=torch.float64, device=device)
    molecule = Molecule(Constants().to(device), parameters, coordinates, species).to(device)
    Force(parameters).to(device)(molecule)
    lines = capsys.readouterr().out.splitlines()
    return [float(line.split()[-1]) for line in lines if line.strip().startswith("Mode")]


@pytest.mark.parametrize(
    "coordinates",
    [
        [[-2.34, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.17, 0.0, 0.0]],  # bonds along -x
        [[0.0, 0.0, -2.34], [0.0, 0.0, 0.0], [0.0, 0.0, -1.17]],
        [[-2.34 / 3**0.5] * 3, [0.0, 0.0, 0.0], [-1.17 / 3**0.5] * 3],
    ],
)
def test_linear_molecule_keeps_its_bending_modes(device, capsys, coordinates):
    """CO2 has 3N-5 = 4 vibrations, the bend is doubly degenerate, and the orientation does not matter."""
    frequencies = _frequencies(device, [8, 8, 6], coordinates, capsys)
    assert len(frequencies) == 4
    torch.testing.assert_close(
        torch.tensor(frequencies),
        torch.tensor([400.940253, 400.940253, 1553.326561, 2689.681793]),
        rtol=0.0,
        atol=1.0e-3,
    )


def test_saddle_point_has_an_imaginary_frequency(device, capsys):
    """Planar NH3 is the top of the inversion barrier: one imaginary mode, reported as a negative frequency."""
    angles = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
    coordinates = [[0.0, 0.0, 0.0]] + [[math.cos(a), math.sin(a), 0.0] for a in angles]
    frequencies = _frequencies(device, [7, 1, 1, 1], coordinates, capsys)
    assert len(frequencies) == 6
    assert frequencies[0] < -100.0 and all(f > 1000.0 for f in frequencies[1:])
    assert frequencies[1] == pytest.approx(frequencies[2], abs=1.0e-3)  # D3h: degenerate in-plane bends
