import torch

from .fock import (
    D_NBF,
    DEFAULT_NBF,
    TRIL_IDX_9,
    _assemble,
    _blocks,
    _cached_index,
    _d_one_center_contract,
    _pack_d,
    add_two_center,
    prepare_two_center,
)


def fock_u_batch(
    nmol,
    molsize,
    P0,
    M,
    maskd,
    mask,
    idxi,
    idxj,
    w,
    W,
    gss,
    gpp,
    gsp,
    gp2,
    hsp,
    has_d,
    zetas,
    zetap,
    zetad,
    Z,
    F0SD,
    G2SD,
    two_center=None,
):
    """
    Unrestricted Fock matrices of shape (nmol, 2, nbf*molsize, nbf*molsize), nbf = 9 with d orbitals, else 4.

    P0: (nmol, 2, nbf*molsize, nbf*molsize), the alpha and beta densities
    M: Hcore as atom-pair blocks (nmol*molsize**2, nbf, nbf), see hcore.py
    W: one-center d integrals of the d atoms, (2, n_d, 243), from ``calc_integral(open_shell=True)``
    two_center: from ``fock.prepare_two_center``; built here when absent
    """
    nbf = D_NBF if has_d else DEFAULT_NBF
    P_spin = _blocks(P0.transpose(0, 1), nmol, molsize, nbf)
    P_tot = P_spin.sum(0)
    F = M.expand(2, -1, -1, -1).clone()

    if two_center is None:
        two_center = prepare_two_center(w, maskd, mask, idxi, idxj, Z, has_d, store_exchange=False)
    F = _one_center_u(F, P_tot, P_spin, maskd, gss, gpp, gsp, gp2, hsp)
    if has_d:
        F = _d_contrib_one_center_u(F, P_tot, P_spin, W, two_center.d_blocks)
    add_two_center(F, P_tot, P_spin, -1.0, two_center)
    return _assemble(F, nmol, molsize, nbf).transpose(0, 1)


def _one_center_u(F, Ptot, P_spin, maskd, gss, gpp, gsp, gp2, hsp):
    """
    Adds the intra-atomic (one-center) two-electron contributions.
    """
    Ptot_d = Ptot[maskd].unsqueeze(0)  # (npairs, nbf, nbf)
    Pspin_d = P_spin[:, maskd]  # (2, npairs, nbf, nbf)
    P_opp_spin_d = Pspin_d[[1, 0]]

    # precompute p‐shell populations
    Pptot = Ptot_d[..., 1, 1] + Ptot_d[..., 2, 2] + Ptot_d[..., 3, 3]  # (npairs,)
    Pspin_ptot = Pspin_d[..., 1, 1] + Pspin_d[..., 2, 2] + Pspin_d[..., 3, 3]  # (2, npairs)

    # temporary container for alpha/beta contributions
    tmp = torch.zeros_like(Pspin_d)  # (2, npairs, nbf, nbf)

    # F(s,s)
    tmp[..., 0, 0] = P_opp_spin_d[..., 0, 0] * gss + Pptot * gsp - Pspin_ptot * hsp
    pp_fac_d = gpp - gp2
    sp_fac = hsp + gsp
    pp_fac_off = gpp + gp2

    # 2) (p,p) diagonal for i=1,2,3
    for i in (1, 2, 3):
        tmp[..., i, i] = (
            Ptot_d[..., 0, 0] * gsp
            - Pspin_d[..., 0, 0] * hsp
            + P_opp_spin_d[..., i, i] * gpp
            + (Pptot - Ptot_d[..., i, i]) * gp2
            - 0.5 * (Pspin_ptot - Pspin_d[..., i, i]) * pp_fac_d
        )

    # 3) (s,p) and (p,s)
    for i in (1, 2, 3):
        tmp[..., 0, i] = 2 * Ptot_d[..., 0, i] * hsp - Pspin_d[..., 0, i] * sp_fac

    # 4) (p,p*) off‐diagonals
    for i, j in ((1, 2), (1, 3), (2, 3)):
        tmp[..., i, j] = Ptot_d[..., i, j] * pp_fac_d - 0.5 * Pspin_d[..., i, j] * pp_fac_off

    F[:, maskd] += tmp
    return F


def _d_contrib_one_center_u(F, P_tot, P_spin, W, blocks):
    """Adds the one-center d-orbital terms: F_sigma += J[P_total] - 1/2 K[P_sigma]. ``blocks``, W: the d atoms'."""
    i0, i1 = _cached_index(TRIL_IDX_9, F.device)
    J = _d_one_center_contract(W[0], _pack_d(P_tot, blocks))
    K = _d_one_center_contract(W[1], _pack_d(P_spin, blocks))
    F[:, blocks[:, None], i1, i0] += J - 0.5 * K
    return F
