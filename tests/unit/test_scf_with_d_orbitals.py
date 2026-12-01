"""PM6 SCF with d orbitals: open-shell (UHF) support and the shared two-center Fock arrangement."""

import math

import pytest
import torch

from seqm.basics import Energy
from seqm.ElectronicStructure import Electronic_Structure
from seqm.Molecule import Molecule
from seqm.seqm_functions import fock as fock_module
from seqm.seqm_functions.build_two_elec_one_center_int_D import calc_integral
from seqm.seqm_functions.constants import Constants
from seqm.seqm_functions.hcore import hcore
from seqm.seqm_functions.make_dm_guess import make_dm_guess

EV_TO_KCAL = 23.061  # MOPAC's, with OLDFPC


def _bent(center, ligand, r, angle):
    """Planar AX2 with bond length r and X-A-X angle in degrees."""
    half = math.radians(angle) / 2
    return [center, ligand, ligand], [
        [0.0, 0.0, 0.0],
        [r * math.sin(half), r * math.cos(half), 0.0],
        [-r * math.sin(half), r * math.cos(half), 0.0],
    ]


# species are ordered as Molecule requires: d-shell atoms first, then other heavy atoms, then H
SO = ([16, 8], [[0.0, 0.0, 0.0], [1.48, 0.0, 0.0]])
CL2 = ([17, 17], [[0.0, 0.0, 0.0], [1.90, 0.0, 0.0]])
PH2 = _bent(15, 1, 1.42, 92)
SO2 = _bent(16, 8, 1.44, 119)
SIH3 = ([14, 1, 1, 1], [[0.0, 0.0, 0.0], [1.48, 0.0, 0.0], [-0.74, 1.28, 0.0], [-0.74, -1.28, 0.3]])


def _molecule(device, systems, charges, multiplicities, uhf=True, **parameters):
    """One molecule per system; shorter ones are padded with Z = 0."""
    torch.set_default_dtype(torch.float64)
    size = max(len(species) for species, _ in systems)
    species = torch.tensor([s + [0] * (size - len(s)) for s, _ in systems], device=device)
    xyz = torch.tensor([x + [[0.0, 0.0, 0.0]] * (size - len(x)) for _, x in systems], device=device)
    options = {
        "method": "PM6", "scf_eps": 1.0e-10, "scf_converger": [1], "sp2": [False], "pair_outer_cutoff": 1.0e10,
        "eig": True, "analytical_gradient": [False], "UHF": uhf, **parameters,
    }  # fmt: skip
    kwargs = {"charges": torch.tensor(charges, device=device)}
    if uhf:
        kwargs["mult"] = torch.tensor(multiplicities, device=device)
    return Molecule(Constants().to(device), options, xyz, species, **kwargs).to(device), options


def _solve(device, *args, **kwargs):
    molecule, options = _molecule(device, *args, **kwargs)
    Electronic_Structure(options).to(device)(molecule)
    return molecule


# MOPAC 23.0.1, "PM6 OLDFPC UHF 1SCF PRECISE" in the given spin state; heats of formation in kcal/mol
@pytest.mark.parametrize(
    "system, charge, multiplicity, mopac_hf",
    [
        pytest.param(PH2, 0, 2, 35.19262, id="PH2-doublet"),
        pytest.param(SO, 0, 3, -7.37744, id="SO-triplet"),
        pytest.param(CL2, 1, 2, 247.08097, id="Cl2+-doublet"),
        pytest.param(SIH3, 0, 2, 53.68469, id="SiH3-doublet"),
    ],
)
def test_open_shell_d_orbitals_match_mopac(device, system, charge, multiplicity, mopac_hf):
    molecule = _solve(device, [system], [charge], [multiplicity])
    assert molecule.has_d
    assert float(molecule.Hf) * EV_TO_KCAL == pytest.approx(mopac_hf, abs=2.0e-3)


def test_closed_shell_unrestricted_equals_restricted_with_d_orbitals(device):
    restricted = _solve(device, [SO2], [0], [1], uhf=False)
    unrestricted = _solve(device, [SO2], [0], [1], uhf=True)
    torch.testing.assert_close(unrestricted.Etot, restricted.Etot, rtol=0, atol=1.0e-8)


def test_a_mixed_batch_matches_the_molecules_run_alone(device):
    """Different sizes (padded), charges and spin states in one batch."""
    systems, charges, multiplicities = [SO, PH2, SO2], [0, 0, 1], [3, 2, 2]
    batch = _solve(device, systems, charges, multiplicities)
    for i, system in enumerate(systems):
        alone = _solve(device, [system], [charges[i]], [multiplicities[i]])
        torch.testing.assert_close(batch.Etot[i], alone.Etot[0], rtol=0, atol=1.0e-7)


def test_open_shell_d_forces_match_finite_differences(device):
    species, xyz = PH2
    xyz = (
        torch.tensor(xyz) + 0.02 * torch.randn(len(xyz), 3, generator=torch.Generator().manual_seed(5))
    ).tolist()

    def energy_and_force(coordinates):
        molecule, options = _molecule(
            device, [(species, coordinates)], [0], [2], scf_eps=1.0e-12, scf_backward=1
        )
        Electronic_Structure(options).to(device)(molecule)
        return float(molecule.Etot), molecule.force[0]

    force = energy_and_force(xyz)[1]
    step = 1.0e-4
    for atom in range(3):
        for axis in range(3):
            plus, minus = [r[:] for r in xyz], [r[:] for r in xyz]
            plus[atom][axis] += step
            minus[atom][axis] -= step
            slope = (energy_and_force(plus)[0] - energy_and_force(minus)[0]) / (2 * step)
            assert float(force[atom, axis]) == pytest.approx(-slope, abs=2.0e-5)


def test_density_guess_for_open_shell_d_orbitals(device):
    molecule, options = _molecule(device, [PH2, SO], [0, 0], [2, 3])
    reference = _solve(device, [PH2, SO], [0, 0], [2, 3])
    for mix in (False, True):
        guess, _ = make_dm_guess(
            molecule, options, mix_homo_lumo=mix, mix_coeff=0.0, overwrite_existing_dm=True
        )
        if mix:  # diagonalizing the Fock matrix gives each spin exactly nocc electrons
            traces = guess.diagonal(dim1=-2, dim2=-1).sum(-1)
            torch.testing.assert_close(traces, molecule.nocc.to(traces.dtype), rtol=0, atol=1.0e-10)
        Electronic_Structure(options).to(device)(molecule, P0=guess)
        torch.testing.assert_close(molecule.Etot, reference.Etot, rtol=0, atol=1.0e-8)


def test_fock_with_and_without_a_prepared_two_center_agree(device):
    """``fock`` called once builds its own two-center data; the SCF prepares it once and passes it in."""
    molecule, _ = _molecule(device, [SO2], [0], [1], uhf=False)
    molecule.w = hcore(molecule)[1]
    p, n, nbf = molecule.parameters, molecule.molsize, 9
    generator = torch.Generator().manual_seed(1)
    A = torch.rand(1, nbf * n, nbf * n, generator=generator, dtype=torch.float64)
    P = (A + A.transpose(1, 2)).to(device)
    M = torch.rand(n * n, nbf, nbf, generator=generator, dtype=torch.float64).to(device)
    d_args = (p["s_orb_exp_tail"], p["p_orb_exp_tail"], p["d_orb_exp_tail"])
    W = calc_integral(*d_args, molecule.Z, p["F0SD"], p["G2SD"])
    prepared = fock_module.prepare_two_center(
        molecule.w, molecule.maskd, molecule.mask, molecule.idxi, molecule.idxj, molecule.Z, True
    )

    def fock(two_center):
        return fock_module.fock(
            1, n, P, M, molecule.maskd, molecule.mask, molecule.idxi, molecule.idxj, molecule.w, W, p["g_ss"],
            p["g_pp"], p["g_sp"], p["g_p2"], p["h_sp"], True, *d_args, molecule.Z, p["F0SD"], p["G2SD"], two_center,
        )  # fmt: skip

    torch.testing.assert_close(fock(None), fock(prepared), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "system, uhf, mult", [(SO2, False, 1), (PH2, True, 2)], ids=["closed-shell", "open-shell"]
)
def test_implicit_scf_backward_with_d_orbitals_matches_direct_backprop(device, system, uhf, mult):
    """The adjoint rebuilds the problem with fresh copies of w, so a stale two-center arrangement would drop its gradient.

    The energy is stationary in the density, so a general functional of the density is differentiated instead.
    """
    learned = ["g_ss", "g_pp", "g_sp", "g_p2", "h_sp", "U_ss", "beta_s", "F0SD", "G2SD"]

    def gradients(scf_backward):
        molecule, options = _molecule(
            device,
            [system],
            [0],
            [mult],
            uhf,
            scf_backward=scf_backward,
            elements=[0, 1, 8, 15, 16],
            Hf_flag=False,
        )
        table = {n: molecule.parameters[n].detach().clone().requires_grad_(True) for n in learned}
        options["learned"] = learned
        kwargs = {"mult": molecule.mult} if uhf else {}
        molecule = Molecule(
            Constants().to(device), options, molecule.coordinates, molecule.species, charges=molecule.tot_charge,
            learned_parameters=table, **kwargs,
        )  # fmt: skip
        energy = Energy(options).to(device)
        captured = {}
        energy.hamiltonian.register_forward_hook(lambda module, args, out: captured.update(P=out[2]))
        energy(molecule, learned_parameters=table, all_terms=True)
        P = captured["P"]
        weights = torch.randn(P.shape, generator=torch.Generator().manual_seed(3), dtype=P.dtype).to(device)
        grads = torch.autograd.grad((P * weights).sum(), list(table.values()), allow_unused=True)
        return [torch.zeros_like(t) if g is None else g for g, t in zip(grads, table.values())]

    for implicit, direct in zip(gradients(1), gradients(2)):
        torch.testing.assert_close(implicit, direct, rtol=1.0e-4, atol=1.0e-6)
