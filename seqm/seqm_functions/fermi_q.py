import torch

from .diag import sym_eig_trunc
from .pack import unpack


# @torch.jit.script
def Fermi_Q(H0, T, Nocc, nHeavy, nHydro, kB):
    """
    Fermi operator expansion, eigenapirs [QQ,e], and entropy S_Ent
    """
    max_iter = 64
    if H0.dtype == torch.float64:
        occ_tol = 1e-9
        tiny = 1e-30
    elif H0.dtype == torch.float32:
        occ_tol = 1e-5
        tiny = 1e-20
    else:
        raise RuntimeError("H0 must be float32 or float64")

    device, dtype = H0.device, H0.dtype

    e, QQ = sym_eig_trunc(H0, nHeavy, nHydro, Nocc, eig_only=True)

    # [B, M] eigenvalues (trim to match eigenvectors count)
    n_states = QQ.shape[-1]
    e = e[..., :n_states]

    beta = 1.0 / (kB * T)  # Temp in Kelvin
    norb = nHeavy * 4 + nHydro

    mu = (e.gather(1, Nocc.unsqueeze(0).T - 1) + e.gather(1, Nocc.unsqueeze(0).T)) / 2

    # Build per-molecule orbital mask (valid columns per molecule)
    ar = torch.arange(n_states, device=device).unsqueeze(0)  # [1,M]
    Occ_mask_bool = ar < norb.unsqueeze(1)  # [B,M]
    Occ_mask = Occ_mask_bool.to(dtype)  # [B,M], matches original dtype

    # Newton iterations for μ so that sum_i f_i(μ) == Nocc
    Fe_vec = None
    Nocc_f = Nocc.to(dtype)  # [B], for arithmetic
    for _ in range(max_iter):
        Fe_raw = torch.sigmoid(-beta * (e - mu))  # [B,M]
        Fe_vec = Fe_raw * Occ_mask  # apply mask once
        Occ_sum = Fe_vec.sum(dim=1)  # [B]
        dOcc = (beta * Fe_vec * (1.0 - Fe_vec)).sum(dim=1).clamp_min(tiny)  # [B]

        err = (Nocc_f - Occ_sum).abs()
        if bool((err <= occ_tol).all()):
            break

        delta = (Nocc_f - Occ_sum) / dOcc  # [B]
        mu = mu + delta.unsqueeze(1)  # [B,1]

    # Density matrix D0 (then unpack to block form), same semantics as original
    X = QQ * Fe_vec.unsqueeze(1)  # [B,norb_full,M]
    D0 = X @ QQ.transpose(1, 2)  # [B,norb_full,norb_full]
    D0 = 2.0 * unpack(D0, nHeavy.to(torch.long), nHydro.to(torch.long), H0.shape[-1])

    # Entropy -kB*sum(f ln f + (1-f) ln(1-f)) with f = sigmoid(-x); ln f = -softplus(x) stays finite when f underflows
    x = torch.where(Occ_mask > 0, beta * (e - mu), 0.0)
    softplus = torch.nn.functional.softplus
    S_terms = kB * (torch.sigmoid(-x) * softplus(x) + torch.sigmoid(x) * softplus(-x))
    S = (S_terms * Occ_mask).sum(dim=1)  # [B]

    return D0, S, QQ, e, Fe_vec, mu, Occ_mask
