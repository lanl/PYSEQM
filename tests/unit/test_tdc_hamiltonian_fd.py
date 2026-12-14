import os
from types import SimpleNamespace

import pytest
import torch

import seqm.dynamics.tdc_hamiltonian_fd as tdc
from seqm.dynamics.tdc_hamiltonian_fd import compute_tdc_hamiltonian_fd, directional_cis_hamiltonian
from seqm.ElectronicStructure import Electronic_Structure
from seqm.Molecule import Molecule
from seqm.seqm_functions.constants import Constants
from seqm.seqm_functions.read_xyz import read_xyz

from ..reference_data import OMX_METHODS

N_STATES = 4


def _run_cis(method, species, coordinates, device):
    par = {
        "method": method,
        "scf_eps": 1.0e-9,
        "scf_converger": [1],
        "excited_states": {"n_states": N_STATES, "method": "cis", "tolerance": 1.0e-8},
        "nonadiabatic": {"compute_nac": True, "states": list(range(1, N_STATES + 1))},
        "active_state": 1,
    }
    mol = Molecule(Constants().to(device), par, coordinates, species).to(device)
    mol.verbose = False
    Electronic_Structure(par).to(device)(mol)
    return mol


def _inputs(mol, species, dt=1.0e-5):
    vel = torch.randn(
        mol.coordinates.shape, generator=torch.Generator().manual_seed(1), dtype=mol.coordinates.dtype
    )
    vel = vel.to(mol.coordinates.device) * (species > 0).unsqueeze(-1)
    nad = SimpleNamespace(_dtnact=dt, damp=None, timestep=0.1)
    return nad, {"cis_amp": mol.cis_amplitudes, "energies": mol.cis_energies}, vel, torch.zeros_like(vel)


def _methane_pair(methane_molecule_data):
    species, coordinates = methane_molecule_data
    displaced = coordinates.clone()
    displaced[0, 0, 0] += 0.5
    return torch.cat((species, species)), torch.cat((coordinates, displaced))


@pytest.mark.parametrize("method", OMX_METHODS)
def test_tdc_matches_nac_dot_v(device, methane_molecule_data, method):
    species, coordinates = _methane_pair(methane_molecule_data)
    mol = _run_cis(method, species, coordinates, device)
    nad, cache, vel, acc = _inputs(mol, species)
    tau = compute_tdc_hamiltonian_fd(nad, mol, cache, {}, vel, acc)

    expected = torch.zeros_like(tau)
    for i in range(N_STATES):
        for j in range(i + 1, N_STATES):
            expected[:, i, j] = (mol.nac[(i, j)] * vel).sum(dim=(1, 2))
    expected = expected - expected.mT
    scale = expected.abs().max()
    assert (tau - expected).abs().max() < 1.0e-6 * scale

    # An incomplete dA/dt (a missing term) shows up as an asymmetric H before symmetrization hides it.
    X = mol.cis_amplitudes.view(2, N_STATES, int(mol.nocc[0]), -1)
    H = directional_cis_hamiltonian(nad, mol, X, vel, acc)
    assert (H - H.mT).abs().max() < 1.0e-9 * scale


def test_chunking_and_degenerate_gaps(device, methane_molecule_data, monkeypatch):
    species, coordinates = methane_molecule_data
    mol = _run_cis("AM1", species, coordinates, device)
    nad, cache, vel, acc = _inputs(mol, species)
    full = compute_tdc_hamiltonian_fd(nad, mol, cache, {}, vel, acc)

    monkeypatch.setattr(tdc, "getMemUse", lambda *args, **kwargs: (True, 2))  # one state per chunk
    assert (
        compute_tdc_hamiltonian_fd(nad, mol, cache, {}, vel, acc) - full
    ).abs().max() < 1.0e-10 * full.abs().max()

    cache["energies"] = torch.zeros_like(cache["energies"])  # exactly degenerate: finite and antisymmetric
    tau = compute_tdc_hamiltonian_fd(nad, mol, cache, {}, vel, acc)
    assert torch.isfinite(tau).all() and torch.equal(tau, -tau.mT)


def _cis_overlap(S, X0, X1):
    """<CIS_I|CIS'_J> for singlet CIS from determinants of the MO overlap S = C^T C' (occupied rows/cols first)."""
    nocc, nvirt = X0.shape[1:]
    M, Svo, Sov, Svv = S[:nocc, :nocc], S[nocc:, :nocc], S[:nocc, nocc:], S[nocc:, nocc:]
    row, col = (M.expand(nocc, nvirt, nocc, nocc).clone() for _ in range(2))  # [i, a] / [j, b] replacements
    both = M.expand(nocc, nvirt, nocc, nvirt, nocc, nocc).clone()
    for i in range(nocc):
        row[i, :, i] = Svo
        col[i, :, :, i] = Sov.T
        for j in range(nocc):
            for a in range(nvirt):
                for b in range(nvirt):
                    both[i, a, j, b, i, :] = Svo[a]
                    both[i, a, j, b, :, j] = Sov[:, b]
                    both[i, a, j, b, i, j] = Svv[a, b]
    cross = torch.einsum("Iia,Jjb,ia,jb->IJ", X0, X1, torch.det(row), torch.det(col))
    return torch.det(M) * torch.einsum("Iia,Jjb,iajb->IJ", X0, X1, torch.det(both)) + cross


def test_tdc_matches_wavefunction_overlap(device, repo_root):
    species, coordinates = read_xyz([os.fspath(repo_root / "tests" / "data" / "methanal.1.xyz")])
    species = torch.as_tensor(species, dtype=torch.int64, device=device)
    coordinates = torch.as_tensor(coordinates, dtype=torch.float64, device=device)
    mol = _run_cis("AM1", species, coordinates, device)
    nad, cache, vel, acc = _inputs(mol, species)
    tau = compute_tdc_hamiltonian_fd(nad, mol, cache, {}, vel, acc)[0].cpu()

    nocc = int(mol.nocc[0])
    nvirt = mol.cis_amplitudes.shape[2] // nocc

    def state(mol_):
        return mol_.molecular_orbitals[0, :, : nocc + nvirt].cpu(), mol_.cis_amplitudes[0].view(
            N_STATES, nocc, nvirt
        ).cpu()

    C0, X0 = state(mol)
    h = 5.0e-5  # near-degenerate states rotate quickly, so larger steps show O(h^2) truncation error
    overlaps = []
    for sign in (1, -1):
        C1, X1 = state(_run_cis("AM1", species, coordinates + sign * h * vel, device))
        O = _cis_overlap(C0.T @ C1, X0, X1)
        overlaps.append(O * torch.sign(O.diagonal()))  # fix the arbitrary phase of each displaced state
    reference = (overlaps[0] - overlaps[1]) / (2.0 * h)
    offdiag = ~torch.eye(N_STATES, dtype=torch.bool)
    assert (tau - reference)[offdiag].abs().max() < 2.0e-4 * reference[offdiag].abs().max()
