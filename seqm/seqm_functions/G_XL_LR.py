import torch

from .fock import fock


def G(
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
    """Two-electron part of the restricted Fock matrix of the density P0: F(P) = Hcore + G(P)."""
    return fock(
        nmol, molsize, P0, torch.zeros_like(M), maskd, mask, idxi, idxj, w, W, gss, gpp, gsp, gp2, hsp, has_d,
        zetas, zetap, zetad, Z, F0SD, G2SD, two_center,
    )  # fmt: skip
