import torch

from .pack import pack, unpack
from .packd import packd, unpackd

CHECK_DEGENERACY = False
# flag to control whether consider degeneracy when constructing the density matrix
# if no, then occupied orbitals are from 0, 1, ..., nocc-1
# if yes, then equal contributions are used for degenarated orbitals near fermi level

DEGEN_EIGENSOLVER = True
# flag whether or not to use eigensolver that's differentiable for degenerate
# eigenpairs (keep option to use default pytorch solver for sanity checks)
DEGEN_THRESHOLD = torch.finfo(torch.float).eps ** 0.6
# threshold below which to consider eigenpairs degenerate

# Padded orbital eigenvalue shift parameters
PADDING_EIGENSHIFT_START_FACTOR = 1.0
PADDING_EIGENSHIFT_INCREMENT = 0.005  # dx increment for eigenvalue shifts


def shift_padding_orbitals(x0, norb):
    """Return ``x0`` with the padded orbitals shifted above the physical spectrum so they cannot mix with it.

    The padded block is zero, hence decoupled, so the (detached) shifts only place its eigenvalues.
    """
    if isinstance(norb, int):
        return x0
    size = x0.shape[1]
    if bool((norb == size).all()):  # nothing is padded
        return x0
    with torch.no_grad():
        a = x0.diagonal(dim1=1, dim2=2)
        ri = torch.linalg.vector_norm(x0, ord=1, dim=2) - a.abs()
        hN = (a + ri).max(dim=1)[0]
        dE = hN - (a - ri).min(dim=1)[0]
        k = torch.arange(size, device=x0.device)[None, :] - norb[:, None]  # index among the padded orbitals
        factor = PADDING_EIGENSHIFT_START_FACTOR + (k + 1).clamp_min(0) * PADDING_EIGENSHIFT_INCREMENT
        shift = (factor.to(x0.dtype) * dE[:, None] + hN[:, None]) * (k >= 0)
    return torch.diagonal_scatter(x0, x0.diagonal(dim1=1, dim2=2) + shift, dim1=1, dim2=2)


def zero_padding_eigenvalues(e, norb):
    if isinstance(norb, int):
        return e
    return torch.where(
        torch.arange(e.shape[-1], device=e.device)[None, :] < norb[:, None], e, torch.zeros_like(e)
    )


BUCKET_RATIO = 1.25  # molecules share a bucket if within this size factor of its largest
BUCKET_MIN_SIZE = 48  # smaller matrices are launch-bound: padding them is cheaper than another call


def _size_buckets(sizes):
    """Group molecule indices by size so padding to a bucket's largest adds at most ~BUCKET_RATIO**3 work."""
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    buckets, top = [], None
    for i in order:
        eff = max(sizes[i], BUCKET_MIN_SIZE)
        if top is None or eff * BUCKET_RATIO < top:
            buckets.append([])
            top = eff
        buckets[-1].append(i)
    return buckets


def _bucketed_eigh(x0, norb, sym_eigh):
    """Batched ``eigh`` of packed matrices ``x0`` (B, n, n) with ``norb`` physical orbitals each.

    Molecules of very different size are diagonalized in size buckets instead of all padded to the largest.
    """
    size = x0.shape[1]
    if isinstance(norb, int):
        return sym_eigh(x0)
    sizes = norb.tolist()
    if min(sizes) == size:  # nothing is padded
        return sym_eigh(x0)
    buckets = _size_buckets(sizes)
    if len(buckets) == 1:
        return sym_eigh(shift_padding_orbitals(x0, norb))

    e = x0.new_zeros(x0.shape[:2])
    v = torch.eye(size, dtype=x0.dtype, device=x0.device).expand(x0.shape).clone()
    for ids in buckets:
        m = max(sizes[i] for i in ids)
        idx = torch.tensor(ids, device=x0.device)
        xb = shift_padding_orbitals(x0[idx, :m, :m], norb[idx])
        eb, vb = sym_eigh(xb)
        e[idx, :m] = eb
        v[idx, :m, :m] = vb
    return e, v


def _occupied_density(e, v, nocc):
    if isinstance(nocc, int):
        if CHECK_DEGENERACY:
            nocc_tensor = torch.tensor(nocc, device=e.device)
            return torch.stack([construct_P(ei, vi, nocc_tensor) for ei, vi in zip(e, v)])
        occupied = v[:, :, :nocc]
        return 2.0 * torch.matmul(occupied, occupied.transpose(1, 2))
    if CHECK_DEGENERACY:
        return torch.stack(list(map(lambda a, b, n: construct_P(a, b, n), e, v, nocc)))
    if nocc.numel() == 1 or torch.equal(nocc, nocc[:1].expand_as(nocc)):
        occupied = v[:, :, : int(nocc[0].item())]
        return 2.0 * torch.matmul(occupied, occupied.transpose(1, 2))
    return 2.0 * torch.stack(
        list(map(lambda a, n: torch.matmul(a[:, :n], a[:, :n].transpose(0, 1)), v, nocc))
    )


def construct_P(e, v, nocc):
    # e: eigenvalue, sorted, ascending
    # v: eigenvector
    # nocc: int
    if e.dtype == torch.float32:
        atol = 1.0e-7
    elif e.dtype == torch.float64:
        atol = 1.0e-14
    cond = (e - e[nocc - 1]).abs() <= atol
    if cond[nocc:].any():
        c = torch.nonzero(cond)
        indx1 = c[0].item()
        indx2 = c[-1].item() + 1
        nd = indx2 - indx1
        coeff = torch.ones(1, indx2, device=e.device, dtype=e.dtype)
        coeff[0, indx1:] = (nocc.type(torch.double) - indx1) / nd
        t = 2.0 * torch.matmul(coeff * v[:, :indx2], v[:, :indx2].transpose(0, 1))
    else:
        t = 2.0 * torch.matmul(v[:, :nocc], v[:, :nocc].transpose(0, 1))
    return t


def _pack_orbitals(x, counts):
    nSuperHeavy, nHeavy, nH = counts
    return pack(x, nHeavy, nH) if nSuperHeavy is None else packd(x, nSuperHeavy, nHeavy, nH)


def _unpack_orbitals(t, counts, size):
    nSuperHeavy, nHeavy, nH = counts
    return unpack(t, nHeavy, nH, size) if nSuperHeavy is None else unpackd(t, nSuperHeavy, nHeavy, nH, size)


def _sym_eig_trunc(x, counts, nocc, eig_only):
    """Diagonalize Fock matrices x: (N, N), (B, N, N), or unrestricted (B, 2, N, N).

    ``counts = (nSuperHeavy | None, nHeavy, nH)``. Returns ``(e, v)`` if ``eig_only`` else ``(e, P, v)``,
    differentiable (to second order) through the eigensolver.
    """
    sym_eigh = degen_symeig.apply if DEGEN_EIGENSOLVER else pytorch_symeig

    if x.dim() == 2:
        e0, v = sym_eigh(_pack_orbitals(x, counts))
        e = torch.nn.functional.pad(e0, (0, x.shape[0] - e0.shape[0]))
        if eig_only:
            return e, v
        t = construct_P(e, v, nocc) if CHECK_DEGENERACY else 2.0 * v[:, :nocc] @ v[:, :nocc].transpose(0, 1)
        return e, _unpack_orbitals(t, counts, x.shape[-1]), v

    unrestricted = x.dim() == 4
    if unrestricted:  # (alpha, beta) are diagonalized as 2B matrices
        counts = tuple(None if c is None else c.repeat_interleave(2) for c in counts)
        nocc = nocc.flatten()
    nSuperHeavy, nHeavy, nH = counts
    norb = 4 * nHeavy + nH + (0 if nSuperHeavy is None else 9 * nSuperHeavy)

    x0 = _pack_orbitals(x, counts)
    try:
        e0, v = _bucketed_eigh(x0, norb, sym_eigh)
    except RuntimeError as err:
        if torch.isnan(x0).any():
            raise RuntimeError("sym_eigh failed with NaN in input matrix") from err
        raise RuntimeError(f"sym_eigh failed: {err}") from err
    e = zero_padding_eigenvalues(torch.nn.functional.pad(e0, (0, x.shape[-1] - e0.shape[-1])), norb)

    P = None if eig_only else _unpack_orbitals(_occupied_density(e, v, nocc), counts, x.shape[-1])
    if unrestricted:
        e = e.reshape(x.shape[:3])
        v = v.reshape(x.shape[0], 2, v.shape[1], v.shape[2])
        P = None if P is None else P.reshape(x.shape)
    return (e, v) if eig_only else (e, P, v)


def sym_eig_trunc(x, nheavyatom, nH, nocc, eig_only=False, nSuperHeavy=None):
    """
    Eigendecomposition of symmetric Fock matrices with padding-aware handling.

    Input:
    x: Fock matrix, (N, N), (B, N, N) or unrestricted (B, 2, N, N)
    nheavyatom: number of sp atoms
    nH: number of s atoms (hydrogens)
    nocc: number of occupied orbitals
    nSuperHeavy: number of spd atoms; None (default) for the sp basis. Used by PM6 when d orbitals are present.
    Output:
    e: eigenvalues
    P: density matrix (omitted if ``eig_only``)
    v: eigenvectors
    """
    return _sym_eig_trunc(x, (nSuperHeavy, nheavyatom, nH), nocc, eig_only)


def pytorch_symeig(A):
    """
    Effectively only a wrapper around pytorch's standard eigh
    (for testing, sanity checks, and comparison)
    """
    eival, eivec = torch.linalg.eigh(A, UPLO="U")
    return eival, eivec


class degen_symeig(torch.autograd.Function):
    """
    Eigensolver with custom backward for degenerate eigenvectors
    !!! ONLY APPLICABLE IF FINAL RESULT DOESN'T EXPLICITLY DEPEND
                   ON DEGENERATE EIGENVECTORS !!!
    !!! BEWARE: REMOVED SANITY CHECKS FOR PERFORMANCE REASONS !!!


    This Function computes the symmetric eigendecomposition
    A = V Λ Vᵀ in the forward pass, and in the backward pass returns
    ∂L/∂A from given (∂L/∂Λ, ∂L/∂V) while dropping any ill-posed
    gradient components arising from nearly-equal eigenvalues.

    Notes
    -----
    If Δᵢⱼ = λᵢ – λⱼ and |Δᵢⱼ| ≤ ε (the global DEGEN_THRESHOLD), then
    1/Δᵢⱼ is set to zero so that gradients through those degenerate
    eigenspaces are dropped. Concretely:

    ∂L =  V diag(∂L/∂Λ) Vᵀ + V (Δ⁻¹ ∘ (Vᵀ ∂L/∂V))_sym Vᵀ

    where “∘” is elementwise, Δ⁻¹_{ii}=0, and Δ⁻¹_{ij}=1/(λᵢ−λⱼ).

    Based on idea in M.F. Kasim, arXiv:2011.04366 (2020)
    """

    @staticmethod
    def forward(ctx, A):
        try:
            eival, eivec = torch.linalg.eigh(A, UPLO="U")
        except:
            print(A)
            raise ValueError("PROBLEMS with torch.linalg.eigh\n {} !!!".format(A))
        ctx.save_for_backward(eival, eivec)
        return eival, eivec

    @staticmethod
    def backward(ctx, grad_eival, grad_eivec):
        eival, eivec = ctx.saved_tensors
        eivecT = eivec.transpose(-2, -1).conj()
        if grad_eivec is not None:
            delta = eival.unsqueeze(-2) - eival.unsqueeze(-1)
            # remove parallel and degenerate part of eigenvector deriv

            # idx = torch.abs(delta) <= DEGEN_THRESHOLD
            # delta[idx] = torch.inf
            # delta_inv = delta.pow(-1)

            idx = torch.abs(delta) > DEGEN_THRESHOLD
            delta_inv = torch.zeros_like(delta)
            delta_inv[idx] = delta[idx].reciprocal()

            dC_proj = delta_inv * torch.matmul(eivecT, grad_eivec)

            CdCCT = torch.matmul(eivec, torch.matmul(dC_proj, eivecT))
        else:
            CdCCT = torch.zeros_like(eivec)

        dA = CdCCT

        if grad_eival is not None:
            CdLCT = torch.matmul(eivec, grad_eival.unsqueeze(-1) * eivecT)
            dA = dA + CdLCT

        dA = (dA + dA.transpose(-2, -1).conj()) * 0.5
        return dA
