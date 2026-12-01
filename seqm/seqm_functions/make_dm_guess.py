# This file is required for SEDACS
import torch

from seqm.basics import Pack_Parameters

from .build_two_elec_one_center_int_D import calc_integral
from .diag import (
    DEGEN_EIGENSOLVER,
    _apply_padding_eigen_shifts,
    _zero_padding_eigenvalues,
    construct_P,
    degen_symeig,
    pytorch_symeig,
)  # sym_eig_trunc, sym_eig_trunc1, pseudo_diag
from .fock_u_batch import fock_u_batch
from .hcore import hcore
from .omx_utils import get_orbital_zetas
from .pack import pack, unpack
from .packd import packd, unpackd

CHECK_DEGENERACY = False


def _initial_density_guess(molecule, tore, nmol):
    orb_dim = 9 if molecule.has_d else 4
    P0 = torch.zeros(
        molecule.nmol * molecule.molsize * molecule.molsize,
        orb_dim,
        orb_dim,
        dtype=molecule.coordinates.dtype,
        device=molecule.coordinates.device,
    )
    heavy = molecule.Z > 1
    P0[molecule.maskd[heavy], 0, 0] = tore[molecule.Z[heavy]] / 4.0
    P0[molecule.maskd, 1, 1] = P0[molecule.maskd, 0, 0]
    P0[molecule.maskd, 2, 2] = P0[molecule.maskd, 0, 0]
    P0[molecule.maskd, 3, 3] = P0[molecule.maskd, 0, 0]
    P0[molecule.maskd[molecule.Z == 1], 0, 0] = 1.0
    return (
        P0.reshape(nmol, molecule.molsize, molecule.molsize, orb_dim, orb_dim)
        .transpose(2, 3)
        .reshape(nmol, orb_dim * molecule.molsize, orb_dim * molecule.molsize)
    )


def make_dm_guess(
    molecule,
    seqm_parameters,
    mix_homo_lumo=False,
    mix_coeff=0.4,
    learned_parameters=None,
    overwrite_existing_dm=False,
    assignDM=True,
):
    nmol = molecule.nHeavy.shape[0]
    if not torch.is_tensor(molecule.dm) or overwrite_existing_dm:
        P = _initial_density_guess(molecule, molecule.const.tore, nmol)
        if molecule.nocc.dim() == 2:
            P = torch.stack((0.5 * P, 0.5 * P), dim=1)
        if assignDM:
            molecule.dm = P
    else:
        P = molecule.dm
    if molecule.nocc.dim() != 2 or not mix_homo_lumo:
        return P, None

    # Break the alpha/beta symmetry: mix the alpha HOMO with the LUMO of the Fock matrix built from this guess
    sym_eigh = degen_symeig.apply if DEGEN_EIGENSOLVER else pytorch_symeig
    packpar = (
        molecule.packpar
        if seqm_parameters is molecule.seqm_parameters
        else Pack_Parameters(seqm_parameters).to(molecule.coordinates.device)
    )
    if callable(learned_parameters):
        learned_parameters = learned_parameters(molecule.species, molecule.coordinates)
    parameters, _, _ = packpar(molecule.Z, learned_params=learned_parameters)

    if molecule.has_d:
        zetas, zetap, zetad = parameters["zeta_s"], parameters["zeta_p"], parameters["zeta_d"]
        F0SD, G2SD = parameters["F0SD"], parameters["G2SD"]
        W = calc_integral(
            parameters["s_orb_exp_tail"],
            parameters["p_orb_exp_tail"],
            parameters["d_orb_exp_tail"],
            molecule.Z,
            F0SD,
            G2SD,
            open_shell=True,
        )
    else:
        zetas, zetap = get_orbital_zetas(parameters, molecule.method)
        zetad = torch.zeros_like(zetas)
        F0SD = G2SD = torch.zeros_like(parameters["U_ss"])
        W = molecule.coordinates.new_zeros(1)

    M, w, *_ = hcore(molecule)
    x = fock_u_batch(
        nmol,
        molecule.molsize,
        P,
        M,
        molecule.maskd,
        molecule.mask,
        molecule.idxi,
        molecule.idxj,
        w,
        W,
        parameters["g_ss"],
        parameters["g_pp"],
        parameters["g_sp"],
        parameters["g_p2"],
        parameters["h_sp"],
        molecule.has_d,
        zetas,
        zetap,
        zetad,
        molecule.Z,
        F0SD,
        G2SD,
    )

    nheavyatom = molecule.nHeavy.repeat_interleave(2)
    nH = molecule.nHydro.repeat_interleave(2)
    nsuper = molecule.nSuperHeavy.repeat_interleave(2)  # atoms with d orbitals; none without d
    nocc = molecule.nocc.flatten()
    x_orig_shape = x.shape
    if molecule.has_d:
        x0 = packd(x, nsuper, nheavyatom, nH)
    else:
        x0 = pack(x, nheavyatom, nH)

    norb = nheavyatom * 4 + nH + 9 * nsuper
    has_padding = _apply_padding_eigen_shifts(x0, norb)
    try:
        e0, v = sym_eigh(x0)
    except Exception:
        if torch.isnan(x0).any():
            print("isnan(x0) in DM guess", x0)
        e0, v = sym_eigh(x0)

    e = x.new_zeros(x0.shape[0], x.shape[-1])
    e[..., : x0.shape[1]] = e0
    e = _zero_padding_eigenvalues(e, norb, has_padding).reshape(x_orig_shape[:3])
    v = v.reshape(x_orig_shape[0], 2, v.shape[1], v.shape[2])

    homo_idx = (molecule.nocc[:, :1, None] - 1).expand(-1, v.shape[-1], -1)
    lumo_idx = homo_idx + 1
    v_homo = v[:, 0].gather(2, homo_idx)
    v_lumo = v[:, 0].gather(2, lumo_idx)
    v[:, 0].scatter_(2, homo_idx, (1 - mix_coeff) * v_homo + mix_coeff * v_lumo)

    v_flat = v.flatten(0, 1)
    if CHECK_DEGENERACY:
        t = torch.stack(list(map(lambda a, b, n: construct_P(a, b, n), e, v_flat, nocc)))
    else:
        t = torch.stack([a[:, :n] @ a[:, :n].T for a, n in zip(v_flat, nocc)])

    if molecule.has_d:
        P = unpackd(t, nsuper, nheavyatom, nH, x.shape[-1]).reshape(x_orig_shape)
    else:
        P = unpack(t, nheavyatom, nH, x.shape[-1]).reshape(x_orig_shape)
    if assignDM:
        molecule.dm = P
    return P, v
