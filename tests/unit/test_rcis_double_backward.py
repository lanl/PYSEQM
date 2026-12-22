"""Second derivatives through the implicit RCIS backward (create_graph=True).

Training on excited-state forces needs d/dtheta of dE_S1/dR. Before the fix, the RCIS backward returned a
constant under create_graph and these derivatives were silently wrong while the S0 ones were right.
"""

import warnings

import pytest
import torch

from seqm.basics import Energy
from seqm.Molecule import Molecule
from seqm.seqm_functions.constants import Constants

from ..reference_data import AM1_AND_OM2_METHODS

_LEARNED = ["U_ss", "U_pp", "beta_s", "beta_p", "g_ss", "g_sp", "g_pp", "g_p2", "h_sp"]


def _seqm_parameters(method, learned=True):
    parameters = {
        "method": method,
        "scf_eps": 1.0e-10,
        "scf_converger": [1],
        "scf_backward": 1,
        "cis_backward": True,
        "elements": [0, 1, 6, 7, 8],
        "Hf_flag": False,
        "eig": True,
        "pair_outer_cutoff": 1.0e10,
        "excited_states": {"n_states": 3, "method": "cis", "tolerance": 1.0e-10, "make_best_guess": False},
        "active_state": 1,
    }
    if learned:
        parameters["learned"] = list(_LEARNED)
    return parameters


def _projected_force(device, species, coordinates, method, table, direction, state, create_graph):
    parameters = _seqm_parameters(method)
    molecule = Molecule(Constants().to(device), parameters, coordinates.clone(), species,
                        learned_parameters=table).to(device)
    molecule.coordinates.requires_grad_(True)
    out = Energy(parameters).to(device)(molecule, learned_parameters=table, all_terms=True, do_force=False)
    energy = out[1] if state == 1 else out[2] + out[3]     # Etot is the active (S1) state; Eelec + Enuc is S0
    force = -torch.autograd.grad(energy.sum(), molecule.coordinates, create_graph=create_graph)[0]
    return (force * direction).sum()


@pytest.mark.parametrize("method", AM1_AND_OM2_METHODS)
@pytest.mark.parametrize("state", [0, 1])
@pytest.mark.parametrize("name", ["U_pp", "beta_s"])
def test_parameter_derivative_of_projected_force_matches_finite_difference(
    device, methanal_batch_data, method, state, name
):
    species, coordinates = methanal_batch_data
    species, coordinates = species[:1], coordinates[:1]
    stock = Molecule(Constants().to(device), _seqm_parameters(method, learned=False), coordinates, species).to(device).parameters
    generator = torch.Generator().manual_seed(0)
    base = {k: (stock[k] * (1 + 0.02 * torch.randn(stock[k].shape, generator=generator).to(device))).detach()
            for k in _LEARNED}
    direction = torch.randn(coordinates.shape, generator=generator).to(device)
    atom = 0 if name == "U_pp" else int((species[0] == 1).nonzero()[0])   # heavy atom for U_pp, H for beta_s

    table = {k: v.clone().requires_grad_(True) for k, v in base.items()}
    projected = _projected_force(device, species, coordinates, method, table, direction, state, True)
    autograd_value = torch.autograd.grad(projected, table[name])[0][atom]

    step = 1.0e-4 * abs(float(base[name][atom]))
    values = []
    for sign in (1.0, -1.0):
        shifted = {k: v.clone() for k, v in base.items()}
        shifted[name][atom] += sign * step
        values.append(_projected_force(device, species, coordinates, method, shifted, direction, state, False))
    finite_difference = (values[0] - values[1]) / (2 * step)

    torch.testing.assert_close(autograd_value, finite_difference.detach(), rtol=1.0e-4, atol=1.0e-6)


def test_create_graph_through_amplitudes_warns(device, methane_molecule_data):
    from seqm.seqm_functions import rcis_solver

    species, coordinates = methane_molecule_data
    parameters = _seqm_parameters("AM1", learned=False)
    molecule = Molecule(Constants().to(device), parameters, coordinates.clone(), species).to(device)
    molecule.coordinates.requires_grad_(True)
    captured = {}
    original = rcis_solver.attach_implicit_rcis

    def capture(*args, **kwargs):
        captured["out"] = original(*args, **kwargs)
        return captured["out"]

    rcis_solver.attach_implicit_rcis = capture
    try:
        Energy(parameters).to(device)(molecule, all_terms=True, do_force=False)
    finally:
        rcis_solver.attach_implicit_rcis = original
    amplitudes = captured["out"][1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.autograd.grad((amplitudes[:, 0, 0] ** 2).sum(), molecule.coordinates, create_graph=True)
    assert any("only first-order" in str(w.message) for w in caught)


def _weighted_root_force(device, species, coordinates, table, weights, direction, create_graph):
    """direction . -d(sum weights * w_n)/dR, the excitation energies taken from the implicit RCIS Function."""
    from seqm.seqm_functions import rcis_solver

    parameters = _seqm_parameters("AM1")
    molecule = Molecule(Constants().to(device), parameters, coordinates.clone(), species,
                        learned_parameters=table).to(device)
    molecule.coordinates.requires_grad_(True)
    captured = {}
    original = rcis_solver.attach_implicit_rcis

    def capture(*args, **kwargs):
        captured["out"] = original(*args, **kwargs)
        return captured["out"]

    rcis_solver.attach_implicit_rcis = capture
    try:
        Energy(parameters).to(device)(molecule, learned_parameters=table, all_terms=True, do_force=False)
    finally:
        rcis_solver.attach_implicit_rcis = original
    evals = captured["out"][0]
    force = -torch.autograd.grad((weights * evals).sum(), molecule.coordinates, create_graph=create_graph)[0]
    return (force * direction).sum()


def test_root_selection_with_different_counts_per_molecule(device, methanal_batch_data):
    """Roots {0, 2} of one molecule and {1} of the other: the compacted lanes are padded for the second."""
    species, coordinates = methanal_batch_data
    species, coordinates = species[:2], coordinates[:2]
    stock = Molecule(Constants().to(device), _seqm_parameters("AM1", learned=False), coordinates, species).to(device).parameters
    base = {k: stock[k].detach().clone() for k in _LEARNED}
    weights = torch.tensor([[1.0, 0.0, -0.5], [0.0, 2.0, 0.0]], device=device)
    direction = torch.randn(coordinates.shape, generator=torch.Generator().manual_seed(1)).to(device)
    atom = 0

    table = {k: v.clone().requires_grad_(True) for k, v in base.items()}
    projected = _weighted_root_force(device, species, coordinates, table, weights, direction, True)
    autograd_value = torch.autograd.grad(projected, table["U_pp"])[0][atom]

    step = 1.0e-4 * abs(float(base["U_pp"][atom]))
    values = []
    for sign in (1.0, -1.0):
        shifted = {k: v.clone() for k, v in base.items()}
        shifted["U_pp"][atom] += sign * step
        values.append(_weighted_root_force(device, species, coordinates, shifted, weights, direction, False))
    finite_difference = (values[0] - values[1]) / (2 * step)

    torch.testing.assert_close(autograd_value, finite_difference.detach(), rtol=1.0e-4, atol=1.0e-6)
