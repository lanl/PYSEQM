from typing import NamedTuple, Optional

import torch

from seqm.utils.torch_compile import optional_compile_function

from .constants import has_d_shell

# ——— Constants —————————————————————————————————————————————————————————
# fmt: off
# Basis function counts
DEFAULT_NBF = 4  # s,p basis
D_NBF = 9  # s,p,d basis

# Precompute lower-triangle indices for packing (including diagonal)
TRIL_IDX_4 = torch.tril_indices(DEFAULT_NBF, DEFAULT_NBF, offset=0)
TRIL_IDX_9 = torch.tril_indices(D_NBF, D_NBF, offset=0)
UPPER_IDX0_4 = torch.tensor([0, 0, 1, 0, 1, 2, 0, 1, 2, 3], dtype=torch.long)
UPPER_IDX1_4 = torch.tensor([0, 1, 1, 2, 2, 2, 3, 3, 3, 3], dtype=torch.long)
# Weight tensor to scale the lower-triangle elements by 2
WEIGHT_10 = torch.tensor([1.0,
                          2.0, 1.0,
                          2.0, 2.0, 1.0,
                          2.0, 2.0, 2.0, 1.0])

WEIGHT_45 = torch.tensor([1.0,
                          2.0, 1.0,
                          2.0, 2.0, 1.0,
                          2.0, 2.0, 2.0, 1.0,
                          2.0, 2.0, 2.0, 2.0, 1.0,
                          2.0, 2.0, 2.0, 2.0, 2.0, 1.0,
                          2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0,
                          2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0,
                          2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0])
# Mapping for the one-center d-orbital two-electron integrals (W) -> local F contributions.
# Each tuple is (FLocal_column, [W_idxs], [Pnew_idxs])
D_FLOCAL_MAP = [
    (0, [0, 1, 2, 3, 4], [14, 20, 27, 35, 44]),
    (1, [5, 6, 7, 8], [11, 18, 22, 38]),
    (2, [9, 10, 11, 12, 13, 14, 15, 16], [10, 14, 20, 21, 25, 27, 35, 44]),
    (3, [17, 18, 19, 20], [12, 23, 31, 37]),
    (4, [21, 22, 23], [33, 36, 42]),
    (5, [24, 25, 26, 27, 28, 29, 30, 31], [10, 14, 20, 21, 25, 27, 35, 44]),
    (6, [32, 33, 34], [16, 24, 30]),
    (7, [35, 36, 37, 38], [15, 19, 26, 43]),
    (8, [39, 40, 41, 42], [28, 32, 34, 41]),
    (9, [43, 44, 45, 46, 47, 48], [14, 20, 21, 27, 35, 44]),
    (10, [49, 50, 51, 52, 53, 54], [2, 5, 10, 20, 25, 35]),
    (11, [55, 56, 57, 58, 59], [1, 11, 18, 22, 38]),
    (12, [60, 61, 62, 63, 64], [3, 12, 23, 31, 37]),
    (13, [65, 66, 67], [13, 16, 30]),
    (14, [68, 69, 70, 71, 72, 73, 74, 75, 76, 77], [0, 2, 5, 9, 14, 20, 21, 27, 35, 44]),
    (15, [78, 79, 80, 81, 82], [7, 15, 19, 26, 43]),
    (16, [83, 84, 85, 86, 87], [6, 13, 16, 24, 30]),
    (17, [88, 89, 90], [17, 29, 39]),
    (18, [91, 92, 93, 94, 95], [1, 11, 18, 22, 38]),
    (19, [96, 97, 98, 99, 100], [7, 15, 19, 26, 43]),
    (
        20,
        [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112],
        [0, 2, 5, 9, 10, 14, 20, 21, 25, 27, 35, 44],
    ),
    (21, [113, 114, 115, 116, 117, 118, 119, 120, 121], [2, 5, 9, 14, 20, 21, 27, 35, 44]),
    (22, [122, 123, 124, 125, 126], [1, 11, 18, 22, 38]),
    (23, [127, 128, 129, 130, 131], [3, 12, 23, 31, 37]),
    (24, [132, 133, 134, 135], [6, 16, 24, 30]),
    (25, [136, 137, 138, 139, 140, 141], [2, 5, 10, 20, 25, 35]),
    (26, [142, 143, 144, 145, 146], [7, 15, 19, 26, 43]),
    (27, [147, 148, 149, 150, 151, 152, 153, 154, 155, 156], [0, 2, 5, 9, 14, 20, 21, 27, 35, 44]),
    (28, [157, 158, 159, 160, 161], [8, 28, 32, 34, 41]),
    (29, [162, 163, 164], [17, 29, 39]),
    (30, [165, 166, 167, 168, 169], [6, 13, 16, 24, 30]),
    (31, [170, 171, 172, 173, 174], [3, 12, 23, 31, 37]),
    (32, [175, 176, 177, 178, 179], [8, 28, 32, 34, 41]),
    (33, [180, 181, 182, 183], [4, 33, 36, 42]),
    (34, [184, 185, 186, 187, 188], [8, 28, 32, 34, 41]),
    (
        35,
        [189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200],
        [0, 2, 5, 9, 10, 14, 20, 21, 25, 27, 35, 44],
    ),
    (36, [201, 202, 203, 204], [4, 33, 36, 42]),
    (37, [205, 206, 207, 208, 209], [3, 12, 23, 31, 37]),
    (38, [210, 211, 212, 213, 214], [1, 11, 18, 22, 38]),
    (39, [215, 216, 217], [17, 29, 39]),
    (40, [218], [40]),
    (41, [219, 220, 221, 222, 223], [8, 28, 32, 34, 41]),
    (42, [224, 225, 226, 227], [4, 33, 36, 42]),
    (43, [228, 229, 230, 231, 232], [7, 15, 19, 26, 43]),
    (44, [233, 234, 235, 236, 237, 238, 239, 240, 241, 242], [0, 2, 5, 9, 14, 20, 21, 27, 35, 44]),
]

# D_FLOCAL_MAP as flat (column, W index, P index) lists: one gather, one product and one index_add
D_FLOCAL_FLAT = tuple(
    torch.tensor(idx, dtype=torch.long)
    for idx in zip(*((col, w, p) for col, ws, ps in D_FLOCAL_MAP for w, p in zip(ws, ps)))
)

K_ind_9 = torch.tensor([
    [ 0, 1, 3, 6,10,15,21,28,36],
    [ 1, 2, 4, 7,11,16,22,29,37],
    [ 3, 4, 5, 8,12,17,23,30,38],
    [ 6, 7, 8, 9,13,18,24,31,39],
    [10,11,12,13,14,19,25,32,40],
    [15,16,17,18,19,20,26,33,41],
    [21,22,23,24,25,26,27,34,42],
    [28,29,30,31,32,33,34,35,43],
    [36,37,38,39,40,41,42,43,44]
], dtype=torch.long )
K_ind_4 = torch.tensor([
    [0,1,3,6],
    [1,2,4,7],
    [3,4,5,8],
    [6,7,8,9]
], dtype=torch.long)
# Exchange gather for the s,p two-center block: K[i,j] = sum_{n,s} w[ind[i,n], ind[j,s]] * P[n,s].
# Rows of the (16, 16) index grids enumerate (i, j), columns enumerate (n, s).
K_ROW_4 = K_ind_4[:, None, :, None].expand(4, 4, 4, 4).reshape(16, 16)
K_COL_4 = K_ind_4[None, :, None, :].expand(4, 4, 4, 4).reshape(16, 16)
K_ROW_9 = K_ind_9[:, None, :, None].expand(9, 9, 9, 9).reshape(81, 81)
K_COL_9 = K_ind_9[None, :, None, :].expand(9, 9, 9, 9).reshape(81, 81)
EMAT_SCALE_4 = torch.tensor([
    [1.0, 2.0, 2.0, 2.0],
    [0.0, 1.0, 2.0, 2.0],
    [0.0, 0.0, 1.0, 2.0],
    [0.0, 0.0, 0.0, 1.0],
])
# fmt: on
P_INDEX_3 = torch.tensor([1, 2, 3], dtype=torch.long)
P_OFF_I = torch.tensor([1, 1, 2], dtype=torch.long)
P_OFF_J = torch.tensor([2, 3, 3], dtype=torch.long)

_WEIGHT_CACHE = {}
_INDEX_CACHE = {}
_fock_sp_dispatch = None


def enable_fock_compile(mode=None, **options):
    """Compile the restricted s,p Fock kernel used repeatedly in SCF."""
    global _fock_sp_dispatch

    compile_options = dict(options)
    if mode is not None:
        compile_options["mode"] = mode

    _fock_sp_dispatch = optional_compile_function(
        _fock_sp_kernel, compile_options=compile_options, label="fock.restricted_sp"
    )


def _cached_tensor(base, device, dtype=None):
    key = (id(base), device, dtype or base.dtype)
    cached = _WEIGHT_CACHE.get(key)
    if cached is None:
        cached = base.to(device=device, dtype=(dtype or base.dtype))
        _WEIGHT_CACHE[key] = cached
    return cached


def _cached_index(base, device):
    key = (id(base), device)
    cached = _INDEX_CACHE.get(key)
    if cached is None:
        cached = base.to(device=device)
        _INDEX_CACHE[key] = cached
    return cached


# ——— Main fock function ——————————————————————————————————————————————


def fock(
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
    Construct the Fock matrix for an s,p (4 orbitals per atom) or s,p,d (9 orbitals per atom) basis.

    ``two_center`` (from :func:`prepare_two_center`) holds the geometry-only arrangement of ``w``. Pass it when ``fock``
    is called repeatedly for one geometry. When absent, a single call does not store the exchange gather, which it
    would not use again.
    """
    if two_center is None:
        two_center = prepare_two_center(w, maskd, mask, idxi, idxj, Z, has_d, store_exchange=False)
    if not has_d:
        kernel = _fock_sp_dispatch or _fock_sp_kernel
        return kernel(nmol, molsize, P0, M, maskd, gss, gpp, gsp, gp2, hsp, two_center)

    P = _blocks(P0, nmol, molsize, D_NBF)
    F = _one_center(M.clone(), P, maskd, gss, gpp, gsp, gp2, hsp)
    F = _d_contrib_one_center(F, P, W, two_center.d_blocks)
    add_two_center(F, P, P, -0.5, two_center)
    return _assemble(F, nmol, molsize, D_NBF)


def _blocks(P, nmol, molsize, nbf):
    """Atom-pair blocks of full matrices: (..., nmol, nbf*molsize, nbf*molsize) -> (..., nmol*molsize**2, nbf, nbf)."""
    lead = P.shape[:-3]
    return P.reshape(*lead, nmol, molsize, nbf, molsize, nbf).transpose(-3, -2).reshape(*lead, -1, nbf, nbf)


def _assemble(F, nmol, molsize, nbf):
    """Inverse of :func:`_blocks`, filling in the triangle of F that was not built."""
    lead, nrs = F.shape[:-3], nbf * molsize
    F_full = F.view(*lead, nmol, molsize, molsize, nbf, nbf).transpose(-3, -2).reshape(*lead, nmol, nrs, nrs)
    F_full += F_full.triu(1).transpose(-1, -2)
    return F_full


def _fock_sp_kernel(nmol, molsize, P0, M, maskd, gss, gpp, gsp, gp2, hsp, two_center):
    """Restricted s,p Fock build, without data-dependent shapes so that it can be compiled."""
    P = _blocks(P0, nmol, molsize, DEFAULT_NBF)
    F = _one_center(M.clone(), P, maskd, gss, gpp, gsp, gp2, hsp)
    add_two_center(F, P, P, -0.5, two_center)
    return _assemble(F, nmol, molsize, DEFAULT_NBF)


# ——— Helper: one-center —————————————————————————————————————————————


def _one_center(F, P, maskd, gss, gpp, gsp, gp2, hsp):
    """
    Adds the intra-atomic (one-center) two-electron contributions.
    """
    Pdiag = P[maskd]
    Pss = Pdiag[..., 0, 0]
    Pptot = Pdiag[..., 1, 1] + Pdiag[..., 2, 2] + Pdiag[..., 3, 3]

    # precompute factors
    sp_fac_1 = gsp - 0.5 * hsp
    sp_fac_2 = 1.5 * hsp - 0.5 * gsp
    pp_fac_d = 1.25 * gp2 - 0.25 * gpp
    pp_fac_off = 0.75 * gpp - 1.25 * gp2

    tmp = torch.zeros_like(Pdiag)

    # F(s,s)
    tmp[:, 0, 0] = 0.5 * Pss * gss + Pptot * sp_fac_1

    i = _cached_index(P_INDEX_3, P.device)
    Pp_all = Pdiag[:, i, i]
    tmp[:, i, i] = (
        (Pss * sp_fac_1).unsqueeze(-1)
        + 0.5 * Pp_all * gpp.unsqueeze(-1)
        + (Pptot.unsqueeze(-1) - Pp_all) * pp_fac_d.unsqueeze(-1)
    )
    tmp[:, 0, i] = Pdiag[:, 0, i] * sp_fac_2.unsqueeze(-1)
    ij_0 = _cached_index(P_OFF_I, P.device)
    ij_1 = _cached_index(P_OFF_J, P.device)
    tmp[:, ij_0, ij_1] = Pdiag[:, ij_0, ij_1] * pp_fac_off.unsqueeze(-1)

    F[maskd] += tmp
    return F


# ——— Helper: one-center with d-orbitals —————————————————————————————


def _d_one_center_contract(W, Pnew):
    """Contract the one-center d integrals W (n, 243) with packed densities Pnew (..., n, 45) into (..., n, 45)."""
    col, w_idx, p_idx = (_cached_index(t, Pnew.device) for t in D_FLOCAL_FLAT)
    out = torch.zeros_like(Pnew)
    out.index_add_(-1, col, W[:, w_idx] * Pnew[..., p_idx])
    return out


def _pack_d(P, blocks):
    """Lower triangles of the d-atom blocks of P (..., nblocks, 9, 9), off-diagonals doubled: (..., len(blocks), 45)."""
    i0, i1 = _cached_index(TRIL_IDX_9, P.device)
    return P[..., blocks, :, :][..., i0, i1] * _cached_tensor(WEIGHT_45, P.device, P.dtype)


def _d_contrib_one_center(F, P, W, blocks):
    """Adds the one-center d-orbital terms; ``blocks`` are the diagonal blocks of the d atoms, W their integrals."""
    i0, i1 = _cached_index(TRIL_IDX_9, P.device)
    F[blocks[:, None], i1, i0] += _d_one_center_contract(W, _pack_d(P, blocks))
    return F


# ——— Two-center terms (J & K), one kernel for every basis and spin treatment ———————
#
# w[pair, kl, mn] holds (kl|mn) over the packed lower triangle of each atom (10 entries for s,p; 45 with d). In the
# s,p,d basis w is one flat tensor: the 10x10 blocks of the pairs without a d atom, then the 45x45 blocks of the d
# pairs, so no pair carries more than it needs. What depends only on the geometry is arranged once per SCF solve and
# reused.

_BASIS_TABLES = {
    DEFAULT_NBF: (TRIL_IDX_4, WEIGHT_10, K_ROW_4, K_COL_4),
    D_NBF: (TRIL_IDX_9, WEIGHT_45, K_ROW_9, K_COL_9),
}


class _PairGroup(NamedTuple):
    """Pairs sharing one basis size: atom/pair block indices, integrals, and (optionally) the exchange gather."""

    nbf: int
    atom_i: torch.Tensor
    atom_j: torch.Tensor
    pair: torch.Tensor
    w: torch.Tensor
    wx: Optional[torch.Tensor] = None


class TwoCenter(NamedTuple):
    """Geometry-only data for the two-center terms; tensors only, so torch.compile does not recompile per geometry."""

    groups: tuple
    has_d: bool
    d_blocks: Optional[torch.Tensor] = None  # diagonal blocks of the atoms with a d shell, in atom order


def _exchange_matrix(g):
    """(npairs, nbf**2, nbf**2): w arranged so that the exchange of a pair is one mat-vec with its P block."""
    if g.wx is not None:
        return g.wx
    row, col = (_cached_index(t, g.w.device) for t in _BASIS_TABLES[g.nbf][2:])
    return g.w[:, row, col]


def _split_pairs(atom_has_d, idxi, idxj):
    """Indices of the pairs without and with a d atom, in the order they are stored in the flat w."""
    pair_d = atom_has_d[idxi] | atom_has_d[idxj]
    return (~pair_d).nonzero().squeeze(1), pair_d.nonzero().squeeze(1)


def pair_ss_integral(w, Z, idxi, idxj, has_d):
    """(ss|ss) of every pair, shape (npairs,)."""
    if not has_d:
        return w[..., 0, 0]
    sp, dp = _split_pairs(has_d_shell(Z), idxi, idxj)
    n_sp = sp.numel() * 100
    out = w.new_empty(idxi.shape[0])
    out[sp] = w[:n_sp].view(-1, 10, 10)[:, 0, 0]
    out[dp] = w[n_sp:].view(-1, 45, 45)[:, 0, 0]
    return out


def prepare_two_center(w, maskd, mask, idxi, idxj, Z, has_d, store_exchange=True):
    """
    Arrange w for :func:`add_two_center`. In the s,p,d basis the pairs without a d atom are handled in the s,p basis;
    only pairs with a d atom use 45x45 blocks.

    ``store_exchange`` keeps the exchange gather, about 3x the size of w, for repeated Fock builds; pass False for one.
    """
    ai, aj = maskd[idxi], maskd[idxj]
    d_blocks = None
    if not has_d:
        groups = [_PairGroup(DEFAULT_NBF, ai, aj, mask, w)]
    else:
        atom_has_d = has_d_shell(Z)
        d_blocks = maskd[atom_has_d]
        sp, dp = _split_pairs(atom_has_d, idxi, idxj)
        n_sp = (
            sp.numel() * 100
        )  # w is flat: the s,p blocks of the pairs without a d atom, then the d pairs' blocks
        groups = [
            _PairGroup(DEFAULT_NBF, ai[sp], aj[sp], mask[sp], w[:n_sp].view(-1, 10, 10)),
            _PairGroup(D_NBF, ai[dp], aj[dp], mask[dp], w[n_sp:].view(-1, 45, 45)),
        ]
    groups = [g for g in groups if g.pair.numel() > 0]
    if store_exchange:
        groups = [g._replace(wx=_exchange_matrix(g)) for g in groups]
    return TwoCenter(tuple(groups), has_d, d_blocks)


def _pair_group_terms(P_coulomb, P_exchange, exchange_scale, g):
    """J blocks for atoms i and j, and K blocks for the pairs, one per spin of P_exchange (S, nblocks, nbf, nbf)."""
    nbf, w = g.nbf, g.w
    tril, weight, _, _ = _BASIS_TABLES[nbf]
    i0, i1 = _cached_index(tril, w.device)
    weight = _cached_tensor(weight, w.device, w.dtype)

    # Coulomb: J_A[n] = sum_m P_A[m] w[m, n] and J_B[m] = sum_n w[m, n] P_B[n], on the doubled lower triangles
    PA = P_coulomb[g.atom_i][:, i1, i0] * weight
    PB = P_coulomb[g.atom_j][:, i1, i0] * weight
    sumA = w.new_zeros(w.shape[0], nbf, nbf)
    sumB = torch.zeros_like(sumA)
    sumA[:, i1, i0] = torch.bmm(PA.unsqueeze(1), w).squeeze(1)
    sumB[:, i1, i0] = torch.bmm(w, PB.unsqueeze(2)).squeeze(2)

    # Exchange: K[i, j] = sum_{n,s} w[ind[i,n], ind[j,s]] P[n, s], one mat-vec per pair with the spins as columns
    Px = (exchange_scale * P_exchange[:, g.pair]).flatten(2).permute(1, 2, 0)
    K = torch.bmm(_exchange_matrix(g), Px).reshape(w.shape[0], nbf, nbf, -1)
    return sumA, sumB, K.permute(3, 0, 1, 2)


def _top_left(t, nbf):
    return t if t.shape[-1] == nbf else t[..., :nbf, :nbf]


def add_two_center(F, P_coulomb, P_exchange, exchange_scale, two_center):
    """
    Add the two-center Coulomb and exchange terms to ``F`` in place.

    F:           (nblocks, nbf, nbf) restricted, or (2, nblocks, nbf, nbf) for alpha and beta
    P_coulomb:   (nblocks, nbf, nbf) total density
    P_exchange:  the density whose exchange F feels, shaped like F
    exchange_scale: -0.5 for the restricted total density, -1 for the spin densities
    """
    restricted = F.dim() == 3
    for g in two_center.groups:
        P_x = _top_left(P_exchange, g.nbf)
        sumA, sumB, K = _pair_group_terms(
            _top_left(P_coulomb, g.nbf), P_x[None] if restricted else P_x, exchange_scale, g
        )
        for spin in range(K.shape[0]):
            # F[spin] is taken here: once one view of F is modified in place, a view made earlier cannot be
            F_spin = _top_left(F if restricted else F[spin], g.nbf)
            F_spin.index_add_(0, g.atom_i, sumB)
            F_spin.index_add_(0, g.atom_j, sumA)
            F_spin.index_add_(0, g.pair, K[spin])
    return F
