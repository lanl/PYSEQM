"""Analytic CIS time-derivative couplings between all states from one directional CPHF solve.

Only the integral derivatives are central finite differences along the nuclear velocity. With the noncanonical CIS
operator A(T) = F_vv T - T F_oo + Co^T K(R) Cv, R = Co T Cv^T, differentiating A X_J = w_J X_J gives
<I|dJ/dt> = X_I^T (dA/dt) X_J / (w_J - w_I), with dA/dt at fixed T in the parallel-transport MO gauge
(dCo = Cv U, dCv = -Co U^T; U from a single CPHF solve, dF_vv = Cv^T dF Cv and dF_oo = Co^T dF Co since F_ov = 0).
"""

import torch

from seqm.seqm_functions.anal_grad import _build_omx_ortho_fd_cache
from seqm.seqm_functions.cg_solver import conjugate_gradient_batch
from seqm.seqm_functions.constants import a0, overlap_cutoff
from seqm.seqm_functions.excited_state_utils import getMemUse
from seqm.seqm_functions.hcore import overlap_kernel_data
from seqm.seqm_functions.om2_hcore import _symmetric_pair_blocks, build_omx_pair_context, omx_cor_difference
from seqm.seqm_functions.omx_utils import OMX_METHODS, blocks_to_dense, dense_to_blocks, get_orbital_zetas
from seqm.seqm_functions.rcis_batch import (
    _uniform_molecule_dimensions,
    make_A_times_zvector_batched,
    makeA_pi_batched,
    packone_batch,
)
from seqm.seqm_functions.two_elec_two_center_int import two_elec_two_center_int as TETCI


def build_fd_displaced_geometries(
    molecule, vel_old, acc_old, dtnact, damp=None, langevin_c1=None, langevin_c2=None
):
    R = molecule.coordinates.detach()
    vel_eff = vel_old.clone()
    if damp is not None:
        if langevin_c1 is None or langevin_c2 is None:
            raise RuntimeError("Langevin TD-NAC requires langevin_c1 and langevin_c2.")
        noise = torch.randn_like(vel_old)
        vel_eff = langevin_c1 * vel_eff + langevin_c2 * noise

    # Technically R+dtnact = R_old + vel_old*(dtmd+dtnact) + 0.5*acc_old*(dtmd+dtnact)**2
    # = R_old + vel_old*dtmd + 0.5*acc_old*dtmd**2 + vel_old*dtnact + acc_old*dtmd*dtnact + 0.5*acc_old*dtnact**2
    # = R + vel_old*dtnact + acc_old*dtmd*dtnact + 0.5*acc_old*dtnact**2.
    # But NEXMD strangely ignores acc_old*dtmd*dtnact and keeps 0.5*acc_old*dtnact**2 term, so we do the same for consistency.
    vel_eff = vel_eff + 0.5 * acc_old * dtnact
    disp = vel_eff * dtnact
    return R + disp, R - disp


def _pair_geometry_from_coords(mol, coords):
    flat = coords.reshape(-1, 3)
    Xij = flat[mol.idxj] - flat[mol.idxi]  # match Parser orientation (mol.xij)
    dist = torch.linalg.norm(Xij, dim=1)
    if torch.any(dist <= 0.0):
        raise RuntimeError("Encountered zero interatomic distance in TD-NAC finite difference.")
    xij = Xij / dist.unsqueeze(1)
    rij = dist / a0
    return xij, rij


def _directional_omx_derivatives(mol, xij_plus, rij_plus, xij_minus, rij_minus, dtnact):
    npairs = xij_plus.shape[0]
    dtype = xij_plus.dtype
    device = xij_plus.device

    if npairs == 0:
        empty_mat = torch.zeros((0, 4, 4), dtype=dtype, device=device)
        empty_w = torch.zeros((0, 10, 10), dtype=dtype, device=device)
        return empty_mat.clone(), empty_w, empty_mat.clone(), empty_mat.clone()

    idxi_ = torch.cat((mol.idxi, mol.idxi), dim=0)
    idxj_ = torch.cat((mol.idxj, mol.idxj), dim=0)
    ni_ = torch.cat((mol.ni, mol.ni), dim=0)
    nj_ = torch.cat((mol.nj, mol.nj), dim=0)
    xij_ = torch.cat((xij_plus, xij_minus), dim=0)
    rij_ = torch.cat((rij_plus, rij_minus), dim=0)

    # Mirror the OMx finite-difference path used by omx_fd in anal_grad.py.
    ctx = build_omx_pair_context(
        mol, method=mol.method, idxi=idxi_, idxj=idxj_, ni=ni_, nj=nj_, xij=xij_, rij=rij_
    )
    pair = ctx["pair"]
    pair_resonance_t = (ctx["pair_resonance"][:npairs] - ctx["pair_resonance"][npairs:]) / (2.0 * dtnact)
    w_t = (pair["w"][:npairs] - pair["w"][npairs:]) / (2.0 * dtnact)
    e1b_t = (pair["e1b"][:npairs] - pair["e1b"][npairs:]) / (2.0 * dtnact)
    e2a_t = (pair["e2a"][:npairs] - pair["e2a"][npairs:]) / (2.0 * dtnact)
    return pair_resonance_t, w_t, e1b_t, e2a_t


def _directional_overlap_derivative(mol, xij_plus, rij_plus, xij_minus, rij_minus, dtnact):
    npairs = xij_plus.shape[0]
    dtype = xij_plus.dtype
    device = xij_plus.device

    zeta_s, zeta_p = get_orbital_zetas(mol.parameters, mol.method)
    zeta = torch.cat((zeta_s.unsqueeze(1), zeta_p.unsqueeze(1)), dim=1)
    beta = mol.parameters["beta"]
    overlap_fn, overlap_args, *_ = overlap_kernel_data(mol)

    di_plus = torch.zeros((npairs, 4, 4), dtype=dtype, device=device)
    di_minus = torch.zeros_like(di_plus)

    mask_plus = rij_plus <= overlap_cutoff
    mask_minus = rij_minus <= overlap_cutoff
    if mask_plus.any():
        di_plus[mask_plus] = overlap_fn(
            mol.ni[mask_plus],
            mol.nj[mask_plus],
            xij_plus[mask_plus],
            rij_plus[mask_plus],
            zeta[mol.idxi][mask_plus],
            zeta[mol.idxj][mask_plus],
            *overlap_args,
        )
    if mask_minus.any():
        di_minus[mask_minus] = overlap_fn(
            mol.ni[mask_minus],
            mol.nj[mask_minus],
            xij_minus[mask_minus],
            rij_minus[mask_minus],
            zeta[mol.idxi][mask_minus],
            zeta[mol.idxj][mask_minus],
            *overlap_args,
        )

    overlap_t = (di_plus - di_minus) / (2.0 * dtnact)
    overlap_t[..., 0, 0] *= beta[mol.idxi, 0] + beta[mol.idxj, 0]
    overlap_t[..., 0, 1:] *= beta[mol.idxi, 0:1] + beta[mol.idxj, 1:2]
    overlap_t[..., 1:, 0] *= beta[mol.idxi, 1:2] + beta[mol.idxj, 0:1]
    overlap_t[..., 1:, 1:] *= beta[mol.idxi, 1:2, None] + beta[mol.idxj, 1:2, None]
    return overlap_t


def _directional_tetci_derivative(mol, xij_plus, rij_plus, xij_minus, rij_minus, dtnact):
    npairs = xij_plus.shape[0]

    zeta_s, zeta_p = get_orbital_zetas(mol.parameters, mol.method)
    rep = lambda x: torch.cat([x, x], dim=0)
    ni_ = rep(mol.ni)
    nj_ = rep(mol.nj)
    Z_ = rep(mol.Z)
    idxi_ = rep(mol.idxi)
    idxj_ = rep(mol.idxj)
    zeta_s_ = rep(zeta_s)
    zeta_p_ = rep(zeta_p)
    g_ss_ = rep(mol.parameters["g_ss"])
    g_pp_ = rep(mol.parameters["g_pp"])
    g_p2_ = rep(mol.parameters["g_p2"])
    h_sp_ = rep(mol.parameters["h_sp"])
    rho_core_ = rep(mol.parameters["rho_core"])

    rij_ = torch.cat([rij_plus, rij_minus], dim=0)
    xij_ = torch.cat([xij_plus, xij_minus], dim=0)

    w_, e1b_, e2a_, _, _, _, _ = TETCI(
        mol.const,
        idxi_,
        idxj_,
        ni_,
        nj_,
        xij_,
        rij_,
        Z_,
        zeta_s_,
        zeta_p_,
        None,
        None,
        None,
        None,
        g_ss_,
        g_pp_,
        g_p2_,
        h_sp_,
        None,
        None,
        rho_core_,
        None,
        None,
        mol.method,
        mol.has_d,
    )

    w_t = (w_[:npairs] - w_[npairs:]) / (2.0 * dtnact)
    e1b_t = (e1b_[:npairs] - e1b_[npairs:]) / (2.0 * dtnact)
    e2a_t = (e2a_[:npairs] - e2a_[npairs:]) / (2.0 * dtnact)
    return w_t, e1b_t, e2a_t


def directional_integral_derivatives(nad, molecule, vel_old, acc_old):
    """``(overlap_t, w_t, e1b_t, e2a_t, ortho_cache, vel_eff)``; the last two are only set for OM2/OM3."""
    dtnact = nad._dtnact
    R_plus, R_minus = build_fd_displaced_geometries(
        molecule,
        vel_old,
        acc_old,
        dtnact,
        damp=nad.damp,
        langevin_c1=getattr(nad, "langevin_c1", None),
        langevin_c2=getattr(nad, "langevin_c2", None),
    )
    ortho_cache = vel_eff = None
    xij_plus, rij_plus = _pair_geometry_from_coords(molecule, R_plus)
    xij_minus, rij_minus = _pair_geometry_from_coords(molecule, R_minus)
    if molecule.method in OMX_METHODS:
        pair_resonance_t, w_t, e1b_t, e2a_t = _directional_omx_derivatives(
            molecule, xij_plus, rij_plus, xij_minus, rij_minus, dtnact
        )
        overlap_t = 2.0 * pair_resonance_t
        if molecule.method in {"OM2", "OM3"}:
            Xij = molecule.xij * molecule.rij.unsqueeze(1) * a0
            mos = molecule.molecular_orbitals
            ortho_cache = _build_omx_ortho_fd_cache(
                molecule,
                Xij,
                molecule.ni,
                molecule.nj,
                molecule.idxi,
                molecule.idxj,
                molecule.method,
                mos.dtype,
                mos.device,
            )
            vel_eff = (R_plus - R_minus) / (2.0 * dtnact)
    else:
        overlap_t = _directional_overlap_derivative(
            molecule, xij_plus, rij_plus, xij_minus, rij_minus, dtnact
        )
        w_t, e1b_t, e2a_t = _directional_tetci_derivative(
            molecule, xij_plus, rij_plus, xij_minus, rij_minus, dtnact
        )
    return overlap_t, w_t, e1b_t, e2a_t, ortho_cache, vel_eff


def _omx_ortho_hamiltonian_derivative(mol, cache, vel_eff):
    """Product rule on ``om2_hcore._add_betor_cor_dense_``: -ft1 (S B^T + B S^T) + ft2 (D S^T + S D^T), D = S*dcor."""
    nmol, N = int(mol.nmol), int(mol.molsize)
    mask, pm = mol.mask, mol.pair_molid
    a, b = (mask // N) % N, mask % N
    S5, B5, pi, pj = cache["S5"], cache["B5"], cache["pi"], cache["pj"]
    v_ab = vel_eff[:, :N][pm, a] - vel_eff[:, :N][pm, b]
    dS5 = _symmetric_pair_blocks(mol, torch.einsum("pk,pkxy->pxy", v_ab, cache["S_x"]))
    dB5 = _symmetric_pair_blocks(mol, torch.einsum("pk,pkxy->pxy", v_ab, cache["B_x"]))
    S2, B2, dS2, dB2 = (blocks_to_dense(t) for t in (S5, B5, dS5, dB5))

    def sym_product(X, Y, dX, dY):  # d(X Y^T) + transpose
        T = dX @ Y.transpose(-1, -2) + X @ dY.transpose(-1, -2)
        return dense_to_blocks(T + T.transpose(-1, -2), N)[pm, a, b]

    ft1 = 0.25 * (pi["gval1"] + pj["gval1"])
    hdot = -ft1[:, None, None] * sym_product(S2, B2, dS2, dB2)

    psx = cache["pair_core_semi_x"]
    if psx is not None:
        c0, c1 = S5.new_zeros(psx.shape[0], 3, 4), S5.new_zeros(psx.shape[0], 3, 4)
        c0[:, :, 0], c1[:, :, 0] = psx[:, :, 0, 0], psx[:, :, 0, 1]
        heavy_a = (mol.species[pm, a] > 1).to(S5.dtype)[:, None, None]
        heavy_b = (mol.species[pm, b] > 1).to(S5.dtype)[:, None, None]
        c0[:, :, 1:] = ((psx[:, :, 2, 0] + 2 * psx[:, :, 3, 0]) / 3)[:, :, None] * heavy_a
        c1[:, :, 1:] = ((psx[:, :, 2, 1] + 2 * psx[:, :, 3, 1]) / 3)[:, :, None] * heavy_b
        dcor = S5.new_zeros(nmol, N, N, 4)
        dcor[pm, a, b] = torch.einsum("pk,pkc->pc", v_ab, c0)
        dcor[pm, b, a] = torch.einsum("pk,pkc->pc", v_ab, c1)
        F, dF = omx_cor_difference(mol.om2_COR), omx_cor_difference(dcor)
        D2, dD2 = blocks_to_dense(S5 * F), blocks_to_dense(dS5 * F + S5 * dF)
        ft2 = 0.0625 * (pi["gval2"] + pj["gval2"])
        hdot = hdot + ft2[:, None, None] * sym_product(D2, S2, dD2, dS2)
    return blocks_to_dense(_symmetric_pair_blocks(mol, hdot))


# Below this gap (eV) the Davidson tolerance (mixing ~ tol/gap) leaves a pair numerically unresolved.
TDC_GAP_FLOOR_EV = 1.0e-5

_ONE_CENTER = ("g_ss", "g_sp", "g_pp", "g_p2", "h_sp")


def _two_electron_derivative(mol, R, w_t):
    """``dG(R)/dt`` at fixed ``R``: the two-electron kernel with ``w -> dw`` and the (static) one-center terms off."""
    zero = {k: torch.zeros_like(mol.parameters[k]) for k in _ONE_CENTER}
    return makeA_pi_batched(mol, R, w_t, parameters=zero)


def _explicit_fock_derivative(mol, P, overlap_t, w_t, e1b_t, e2a_t, ortho_cache, vel_eff):
    """Packed AO matrix ``dh/dt + dG(P)/dt`` at fixed closed-shell density ``P``."""
    nmol, N = int(mol.nmol), int(mol.molsize)
    nHeavy, nHydro, norb, _ = _uniform_molecule_dimensions(mol)
    blocks = P.new_zeros(nmol * N * N, 4, 4)
    blocks.index_add_(0, mol.mask, 0.5 * overlap_t)
    blocks.index_add_(0, mol.mask_l, 0.5 * overlap_t.transpose(-1, -2))
    for atom, e in ((mol.idxi, e1b_t), (mol.idxj, e2a_t)):  # e1b/e2a store only the upper triangle
        blocks.index_add_(0, mol.maskd[atom], e.triu() + e.triu(1).transpose(-1, -2))
    h = blocks_to_dense(blocks.view(nmol, N, N, 4, 4))
    if ortho_cache is not None:
        h = h + _omx_ortho_hamiltonian_derivative(mol, ortho_cache, vel_eff)
    h = packone_batch(h, 4 * nHeavy, nHydro, norb).view(nmol, norb, norb)
    return h + _two_electron_derivative(mol, P.unsqueeze(1), w_t).squeeze(1)


def _solve_directional_cphf(mol, Cocc, Cvirt, dF_bar, tolerance):
    """Solve ``(e_a - e_i) z + 2 Co^T G(Z + Z^T) Cv = -Co^T dFbar Cv`` for ``z[i, a] = U[a, i]``."""
    nmol, nocc, nvirt = Cocc.shape[0], Cocc.shape[2], Cvirt.shape[2]
    e = mol.e_mo
    ea_ei = e[:, nocc : nocc + nvirt].unsqueeze(1) - e[:, :nocc].unsqueeze(2)
    rhs = -(Cocc.transpose(1, 2) @ dF_bar @ Cvirt).reshape(nmol, -1)
    denom = ea_ei.reshape(nmol, -1)

    def apply(z):
        return make_A_times_zvector_batched(mol, z, mol.w, ea_ei, Cocc, Cvirt)

    z = conjugate_gradient_batch(apply, rhs, denom, max_iter=500, tol=tolerance, x0=rhs / denom)
    return z.view(nmol, nocc, nvirt)


def _apply_dA(mol, X, z, dF, w_t, Cocc, Cvirt):
    """``dA/dt`` at fixed amplitudes applied to every CIS vector ``X [nmol, nstates, nocc, nvirt]``."""
    nstates = X.shape[1]
    Co, Cv = Cocc.unsqueeze(1), Cvirt.unsqueeze(1)
    dFvv, dFoo = Cv.mT @ dF.unsqueeze(1) @ Cv, Co.mT @ dF.unsqueeze(1) @ Co
    z = z.unsqueeze(1)
    # Every chunk sends 2n roots (R, dR) through the two-electron kernel; size it like Davidson does.
    chunk = max(1, getMemUse(X.dtype, X.device, mol, 2 * nstates)[1] // 2)
    out = torch.empty_like(X)
    for s in range(0, nstates, chunk):
        T = X[:, s : s + chunk]
        n = T.shape[1]
        R = Co @ T @ Cv.mT
        dR = Cv @ (z.mT @ T) @ Cv.mT - Co @ (T @ z.mT) @ Co.mT  # dCo T Cv^T + Co T dCv^T
        K = 2.0 * makeA_pi_batched(mol, torch.cat((R, dR), dim=1), mol.w)
        KR, KdR = K[:, :n], K[:, n:]
        Kdot = 2.0 * _two_electron_derivative(mol, R, w_t)
        out[:, s : s + chunk] = (
            T @ dFvv
            - dFoo @ T
            + Co.mT @ (KdR + Kdot) @ Cv
            + z @ (Cv.mT @ KR @ Cv)  # dCo^T K(R) Cv
            - (Co.mT @ KR @ Co) @ z  # Co^T K(R) dCv
        )
    return out


def directional_cis_hamiltonian(nad, molecule, X, vel_old, acc_old):
    """``H[I, J] = X_I^T (dA/dt) X_J`` for ``X [nmol, nstates, nocc, nvirt]`` (not symmetrized)."""
    overlap_t, w_t, e1b_t, e2a_t, ortho_cache, vel_eff = directional_integral_derivatives(
        nad, molecule, vel_old, acc_old
    )
    nocc, nvirt = X.shape[2:]
    C = molecule.molecular_orbitals
    Cocc, Cvirt = C[:, :, :nocc], C[:, :, nocc : nocc + nvirt]
    P = 2.0 * Cocc @ Cocc.transpose(1, 2)
    dF_bar = _explicit_fock_derivative(molecule, P, overlap_t, w_t, e1b_t, e2a_t, ortho_cache, vel_eff)
    tol = molecule.seqm_parameters["excited_states"]["tolerance"]
    z = _solve_directional_cphf(molecule, Cocc, Cvirt, dF_bar, tol)
    dP = torch.einsum("Nmi,Nia,Nna->Nmn", Cocc, z, Cvirt)
    dP = 2.0 * (dP + dP.transpose(1, 2))
    dF = dF_bar + makeA_pi_batched(molecule, dP.unsqueeze(1), molecule.w, allSymmetric=True).squeeze(1)
    AdotX = _apply_dA(molecule, X, z, dF, w_t, Cocc, Cvirt)
    return torch.einsum("Nkia,Nlia->Nkl", X, AdotX)


@torch.no_grad()
def compute_tdc_hamiltonian_fd(nad, molecule, cache_new, learned_parameters, vel_old, acc_old, validate=True):
    """``tau[I, J] = <I|dJ/dt>`` between all CIS states, ``[nmol, nstates, nstates]``.

    Gaps are clamped to at least ``TDC_GAP_FLOOR_EV`` in magnitude (sign of ``J - I`` kept, so ``tau`` stays
    antisymmetric); the diagonal is zero.
    """
    amp, energies = cache_new["cis_amp"], cache_new["energies"]
    if validate:
        if molecule.nocc.dim() != 1:
            raise NotImplementedError(
                "hamiltonian_fd TD-NAC currently supports restricted closed-shell only."
            )
        if amp.dim() != 3:
            raise NotImplementedError(
                "hamiltonian_fd TD-NAC currently supports CIS amplitudes only, not RPA."
            )
    if getattr(molecule, "w", None) is None or getattr(molecule, "e_mo", None) is None:
        raise ValueError("hamiltonian_fd TD-NAC requires molecule.w and molecule.e_mo.")

    nmol = int(molecule.nmol)
    _, _, norb, nocc = _uniform_molecule_dimensions(molecule)
    nstates, nov = amp.shape[1:]
    nvirt = nov // nocc
    if nov != nocc * nvirt or norb < nocc + nvirt:
        raise ValueError(f"Inconsistent CIS dimensions: nocc={nocc}, nov={nov}, norb={norb}")
    if nstates < 2:
        raise RuntimeError("At least two excited states are required for TD-NAC.")
    if energies.shape[1] < nstates:
        raise ValueError("Energies tensor has fewer states than cis_amp.")

    H = directional_cis_hamiltonian(nad, molecule, amp.view(nmol, nstates, nocc, nvirt), vel_old, acc_old)
    H = 0.5 * (H + H.mT)
    e = energies[:, :nstates]
    gap = e.unsqueeze(1) - e.unsqueeze(2)  # w_J - w_I
    order = torch.arange(nstates, device=e.device)
    upper = torch.sign((order - order.unsqueeze(1)).to(e.dtype))  # +1 for J > I, 0 on the diagonal
    gap = torch.where(gap.abs() < TDC_GAP_FLOOR_EV, TDC_GAP_FLOOR_EV * upper, gap)
    return H / (gap + (upper == 0)) * (upper != 0)
