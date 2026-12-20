import os

import pytest
import torch

from seqm.ElectronicStructure import Electronic_Structure
from seqm.Molecule import Molecule
from seqm.seqm_functions.constants import Constants
from seqm.seqm_functions.hcore import orthogonalized_overlap_between_geometries
from seqm.seqm_functions.nac import calc_nac
from seqm.seqm_functions.rcis_batch import packone_batch
from seqm.seqm_functions.read_xyz import read_xyz

from .test_tdc_hamiltonian_fd import N_STATES, _cis_overlap

METHODS = ("AM1", "OM1", "OM2", "OM3")


def _run(method, species, coordinates, device):
    par = {
        "method": method,
        "scf_eps": 1.0e-10,
        "scf_converger": [1],
        "excited_states": {"n_states": N_STATES, "method": "cis", "tolerance": 1.0e-9},
        "nonadiabatic": {"compute_nac": True, "states": list(range(1, N_STATES + 1))},
        "active_state": 1,
    }
    mol = Molecule(Constants().to(device), par, coordinates, species).to(device)
    mol.verbose = False
    Electronic_Structure(par).to(device)(mol)
    return mol


def _nac(mol, etf_corrected):
    pairs = [(i, j) for i in range(1, N_STATES + 1) for j in range(i + 1, N_STATES + 1)]
    out = calc_nac(
        mol,
        mol.cis_amplitudes,
        mol.cis_energies,
        mol.dm,
        None,
        None,
        pairs,
        etf_corrected=etf_corrected,
        w=mol.w,
        e_mo=mol.e_mo,
    )
    return {(i - 1, j - 1): out[0, k] for k, (i, j) in enumerate(pairs)}


@pytest.mark.parametrize("method", METHODS)
def test_full_nac_matches_lowdin_wavefunction_overlap(device, repo_root, method):
    """nac.v with D_IJ . S_A^x equals d/dt <CIS_I(0)|CIS_J(t)> built from S(R)^-1/2 S(R,R') S(R')^-1/2."""
    torch.set_default_dtype(torch.float64)
    species, coordinates = read_xyz([os.fspath(repo_root / "tests" / "data" / "methanal.1.xyz")])
    species = torch.as_tensor(species, dtype=torch.int64, device=device)
    coordinates = torch.as_tensor(coordinates, dtype=torch.float64, device=device)
    vel = torch.randn(coordinates.shape, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    vel = vel.to(device)

    mol = _run(method, species, coordinates, device)
    base, full = _nac(mol, True), _nac(mol, False)
    nocc = int(mol.nocc[0])
    nvirt = mol.cis_amplitudes.shape[2] // nocc

    def pack(S):
        return packone_batch(S, 4 * mol.nHeavy[0], mol.nHydro[0], int(mol.norb[0].item()))

    def state(m):
        return m.molecular_orbitals[0, :, : nocc + nvirt].cpu(), m.cis_amplitudes[0].view(
            N_STATES, nocc, nvirt
        ).cpu()

    C0, X0 = state(mol)
    h = 5.0e-5
    overlaps = []
    for sign in (1, -1):
        moved = coordinates + sign * h * vel
        C1, X1 = state(_run(method, species, moved, device))
        S = orthogonalized_overlap_between_geometries(mol, coordinates, moved, pack_fn=pack)[0].cpu()
        O = _cis_overlap(C0.T @ S @ C1, X0, X1)
        overlaps.append(O * torch.sign(O.diagonal()))
    reference = (overlaps[0] - overlaps[1]) / (2.0 * h)

    scale = reference.abs().max()
    for i in range(N_STATES):
        for j in range(i + 1, N_STATES):
            with_term = (full[(i, j)] * vel).sum().cpu()
            without = (base[(i, j)] * vel).sum().cpu()
            sign = torch.sign(with_term * reference[i, j])
            assert abs(sign * with_term - reference[i, j]) < 1.0e-3 * scale
            assert abs(with_term - without) > 1.0e-3 * abs(reference[i, j])  # the term is not negligible
