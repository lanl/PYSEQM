"""Shared bookkeeping and utility functions for excited-state solvers."""

import psutil
import torch


def gather_new_subspace(V, vstart, vend, done=None):
    """Gather newly added rows, padding only when batch subspaces differ."""
    delta = vend - vstart
    if done is not None:
        delta = delta.masked_fill(done, 0)
    max_v = int(delta.max().item())
    if max_v == 0:
        return None, None, None, None

    nmol = V.shape[0]
    rel_idx = torch.arange(max_v, device=V.device).unsqueeze(0)
    abs_idx = rel_idx + vstart.unsqueeze(1)
    batch_idx = torch.arange(nmol, device=V.device).unsqueeze(1).expand(-1, max_v)
    mask = rel_idx < delta.unsqueeze(1)
    rows, cols = mask.nonzero(as_tuple=True)
    if rows.numel() == mask.numel():
        return V[batch_idx, abs_idx, :], batch_idx, abs_idx, None

    gathered = torch.zeros(nmol, max_v, V.shape[-1], dtype=V.dtype, device=V.device)
    gathered[rows, cols] = V[rows, abs_idx[rows, cols], :]
    return gathered, batch_idx, abs_idx, mask


def scatter_new_subspace(destination, values, batch_idx, abs_idx, mask):
    """Store a matrix action returned for ``gather_new_subspace`` rows."""
    if mask is None:
        destination[batch_idx, abs_idx, :] = values
    else:
        rows, cols = mask.nonzero(as_tuple=True)
        destination[rows, abs_idx[rows, cols], :] = values[rows, cols]


def update_subspace_status(
    done,
    roots_not_converged,
    vend,
    max_subspace_size,
    full_space_size,
    iteration,
    n_iters,
    vectors_per_root=1,
):
    """Record convergence and identify subspaces that need collapse."""
    molecule_converged = roots_not_converged.sum(dim=1) == 0
    done_this_iteration = (~done) & molecule_converged
    done |= done_this_iteration
    n_iters.masked_fill_(done_this_iteration, iteration)
    collapse_condition = (vectors_per_root * roots_not_converged.sum(dim=1) + vend > max_subspace_size) & (
        max_subspace_size != full_space_size
    )
    collapse_mask = (~done) & (~molecule_converged) & collapse_condition
    return molecule_converged, done_this_iteration, collapse_mask


def raise_max_iterations(
    done, roots_not_converged, residual_norm, vend, max_subspace_size, n_iters, n_collapses, nroots
):
    """Raise a consistent failure report for scalar or per-molecule roots."""
    info = []
    for molecule in range(done.shape[0]):
        target = int(nroots[molecule].item()) if isinstance(nroots, torch.Tensor) else nroots
        missing = roots_not_converged[molecule] & ~done[molecule]
        converged = target if bool(done[molecule].item()) else target - int(missing.sum().item())
        max_error = residual_norm[molecule, missing].max().item() if bool(missing.any().item()) else 0.0
        errors = ", ".join(f"{error:.2e}" for error in residual_norm[molecule].detach().cpu().tolist())
        info.append(
            f"mol {molecule}: {converged}/{target} roots converged, max remaining error {max_error:.3e}, "
            f"subspace {vend[molecule].item()}/{max_subspace_size}, errors [{errors}], "
            f"iters {n_iters[molecule].item()}, collapses {n_collapses[molecule].item()}"
        )
    raise RuntimeError("Maximum iterations reached but roots have not converged; " + "; ".join(info))


def _uniform_molecule_dimensions(mol):
    """Cache uniform dimensions (or mixed status) until topology is reparsed."""
    cached = getattr(mol, "_rcis_uniform_dimensions", None)
    if cached is None:
        dimensions = torch.stack((mol.nHeavy, mol.nHydro, mol.norb, mol.nocc), dim=1).cpu()
        uniform = dimensions.shape[0] == 1 or torch.equal(dimensions, dimensions[:1].expand_as(dimensions))
        cached = tuple(map(int, dimensions[0])) if uniform else False
        mol._rcis_uniform_dimensions = cached
    if cached is False:
        raise ValueError("All molecules in the batch must have the same number of orbitals and electrons")
    return cached


ORTH_STEP_FLOOR = 0.01  # smallest Davidson correction worth a basis vector, as a fraction of root_tol
_ORTH_GRAM_FLOOR = 1e3
_ORTH_DGKS_ETA = 0.7


def _orthonormal_rows(W, tol):
    """Orthonormal basis for the row span of ``W`` from directions with singular value > ``tol``, largest first."""
    eigenvalues, eigenvectors = torch.linalg.eigh(W @ W.T)
    floor = _ORTH_GRAM_FLOOR * torch.finfo(W.dtype).eps * eigenvalues[-1]
    # The Gram matrix squares the condition number, so it only resolves singular values above ~sqrt(floor)
    if bool((eigenvalues[0] > floor) | (tol * tol > floor)):
        keep = (eigenvalues > tol * tol).flip(0)
        eigenvalues, eigenvectors = eigenvalues.flip(0)[keep], eigenvectors.flip(1)[:, keep]
        Q = (eigenvectors / eigenvalues.sqrt()).T @ W
        L, info = torch.linalg.cholesky_ex(Q @ Q.T)
        if int(info) == 0:
            # triangular solve with a short, wide right-hand side is very slow on CUDA; invert L and matmul
            eye = torch.eye(L.shape[0], dtype=L.dtype, device=L.device)
            return torch.linalg.solve_triangular(L, eye, upper=False) @ Q
    Qt, R = torch.linalg.qr(W.T)
    U, S, _ = torch.linalg.svd(R)
    return (Qt @ U[:, S > tol]).T


def orthogonalize_to_current_subspace(V, newsubspace, vend, tol):
    """Append an orthonormal basis for the corrections that add a new direction to ``V[:vend]``; return the new size.

    Rows are normalized first, so rank is decided by the sine of each row's angle to ``V[:vend]`` and does not depend
    on the caller's scaling. ``tol`` is absolute: a correction whose norm times that sine is below it gets no vector.
    """
    V_old = V[:vend]
    eps = torch.finfo(V.dtype).eps
    rel_tol = 1e3 * eps * max(vend, 1) ** 0.5
    orth_atol = 10 * eps * V.shape[1] ** 0.5

    norm0 = torch.linalg.vector_norm(newsubspace, dim=1)
    finite = torch.isfinite(norm0) & (norm0 > 0)
    if not bool(finite.any()):
        return vend
    norm0 = norm0[finite]
    W = newsubspace[finite] / norm0.unsqueeze(1)

    # Each projection streams the whole basis, so re-project only rows that lost much of their norm. If the second
    # pass still shrinks a row a lot, it was rounding noise in span(V).
    W = W - (W @ V_old.T) @ V_old
    sine = torch.linalg.vector_norm(W, dim=1)
    again = (sine < _ORTH_DGKS_ETA) & (sine > rel_tol)
    dependent = torch.zeros_like(again)
    if bool(again.any()):
        W2 = W[again]
        W2 = W2 - (W2 @ V_old.T) @ V_old
        sine2 = torch.linalg.vector_norm(W2, dim=1)
        dependent[again] = sine2 < _ORTH_DGKS_ETA * sine[again]
        W[again], sine[again] = W2, sine2
    step = norm0 * sine

    keep = (sine > rel_tol) & ~dependent & (step > tol)
    if not bool(keep.any()):
        return vend
    W, sine, step = W[keep], sine[keep], step[keep]

    # Dividing by sine amplifies a row's rounding error by 1/sine
    intra_tol = torch.maximum(rel_tol / sine.min(), tol / step.max())
    Q_new = _orthonormal_rows(W / sine.unsqueeze(1), intra_tol)

    # Orthonormalizing amplified the leftover overlap with V; one more projection removes it
    if vend > 0 and Q_new.shape[0] > 0:
        overlap = Q_new @ V_old.T
        if overlap.abs().max() > orth_atol:
            Q_new = _orthonormal_rows(Q_new - overlap @ V_old, 0.5)

    n_new = Q_new.shape[0]
    if vend + n_new > V.shape[0]:
        raise ValueError(
            f"Not enough space in V: need {vend + n_new} rows, but V only has {V.shape[0]} rows."
        )
    V[vend : vend + n_new] = Q_new
    return vend + n_new


def available_memory(device):
    """Bytes free for new tensors, counting blocks PyTorch's caching allocator holds but is not using."""
    if device.type == "cpu":
        return psutil.virtual_memory().available
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    raise ValueError("Unsupported device. Use 'cpu' or 'cuda'.")


def getMaxSubspacesize(
    dtype, device, nov, nroots, nmol=1, num_big_matrices=2, memory_fraction=0.4, retry_memory_fraction=0.65
):
    """Return the largest memory-safe Davidson subspace dimension."""
    bytes_per_element = torch.finfo(dtype).bits // 8

    def _candidate(fraction):
        n_calculated = int(
            available_memory(device) * fraction // (nov * nmol * bytes_per_element * num_big_matrices)
        )
        return max(1, min(n_calculated, nov))

    max_subspace_size = _candidate(memory_fraction)
    min_required_subspace = min(nov, 3 * nroots)
    if max_subspace_size >= min_required_subspace:
        return max_subspace_size
    retry_size = _candidate(retry_memory_fraction)
    if retry_size >= min_required_subspace:
        return retry_size
    raise RuntimeError(
        "Unable to allocate a Davidson subspace large enough for the requested roots. "
        f"Requested at least 3*nroots={3 * nroots}, got {max_subspace_size} at memory_fraction={memory_fraction:.2f} "
        f"and {retry_size} at memory_fraction={retry_memory_fraction:.2f} "
        f"with nov={nov}, nmol={nmol}, num_big_matrices={num_big_matrices}."
    )


class DavidsonBuffers:
    """Zero-padded ``vectors`` [nmol, rows, nov] and ``matrices`` [nmol, rows, rows] that double on demand up to the
    memory-safe ``max_rows``. Read them as attributes and keep no other references across ``reserve``."""

    def __init__(self, mol, nov, nroots, nstart, dtype, device, vectors, matrices=()):
        nmol = mol.nmol
        max_rows = getMaxSubspacesize(dtype, device, nov, nroots, nmol=nmol, num_big_matrices=len(vectors))
        user_max = mol.seqm_parameters.get("excited_states", {}).get("max_subspace")
        if user_max is not None:
            max_rows = min(max_rows, int(user_max))
        self.max_rows = max(max_rows, min(nov, nstart + 3 * nroots))
        self.rows = min(nstart + 8 * nroots, self.max_rows)
        self._square = frozenset(matrices)
        itemsize = torch.finfo(dtype).bits // 8
        self._row_bytes = len(vectors) * nmol * nov * itemsize
        self._entry_bytes = len(matrices) * nmol * itemsize
        for name in vectors:
            setattr(self, name, torch.zeros(nmol, self.rows, nov, dtype=dtype, device=device))
        for name in matrices:
            setattr(self, name, torch.zeros(nmol, self.rows, self.rows, dtype=dtype, device=device))
        self._names = (*vectors, *matrices)

    def growth_bytes(self):
        """Memory the buffers may still take, to keep free when planning matrix-vector chunks."""
        return (self.max_rows - self.rows) * self._row_bytes + (
            self.max_rows**2 - self.rows**2
        ) * self._entry_bytes

    def reserve(self, rows):
        """Grow to hold ``rows`` rows; if memory has run out, cap ``max_rows`` here so the solver collapses."""
        if rows <= self.rows or self.rows >= self.max_rows:
            return
        target = min(self.max_rows, max(rows, 2 * self.rows))
        try:
            for name in self._names:
                old = getattr(self, name)
                grown = old.new_zeros(old.shape[0], target, target if name in self._square else old.shape[2])
                grown[:, : old.shape[1], : old.shape[2]] = old
                setattr(self, name, grown)
        except torch.OutOfMemoryError:
            self.max_rows = self.rows
        else:
            self.rows = target


def getMemUse(dtype, device, mol, nroots=1, reserve=0):
    """Estimate whether the two-electron matrix action must be root-chunked, keeping ``reserve`` bytes free."""
    free = max(0, available_memory(device) - reserve)
    bytes_per_element = torch.finfo(dtype).bits // 8
    mem_per_root = 200.0 * mol.nmol * (mol.molsize**2) * bytes_per_element
    need_to_chunk = mem_per_root * nroots > free
    chunk_size = max(1, min(nroots, int(free // mem_per_root))) if need_to_chunk else nroots
    return need_to_chunk, chunk_size


def guess_columns(ea_ei, nroots, nov):
    """Lowest-gap transitions seeding a uniform-batch Davidson guess, and nroots widened over degenerate gaps."""
    sorted_ediff, sortedidx = torch.sort(ea_ei, stable=True, descending=False)
    nroots_expand = nroots
    while nroots_expand < len(sorted_ediff[0]) and torch.all(
        (sorted_ediff[:, nroots_expand] - sorted_ediff[:, nroots_expand - 1]) < 1e-4
    ):
        nroots_expand += 1
    if nroots_expand > nroots:
        print(
            f"Increasing the number of states calculated from {nroots} to {nroots_expand} because of orbital degeneracies"
        )
        nroots = nroots_expand

    return sortedidx[:, : min(nov, nroots + 7)], nroots


def get_occ_virt(mol, orbital_window=None, e_mo=None, molecular_orbitals=None):
    """Return occupied/virtual MO blocks for uniform or mixed molecule batches."""
    C = mol.molecular_orbitals if molecular_orbitals is None else molecular_orbitals
    nocc_b, norb_b = mol.nocc, mol.norb
    nvirt_b = norb_b - nocc_b
    nmol, nbasis = C.shape[:2]
    device, dtype = C.device, C.dtype

    try:
        _, _, norb, nocc = _uniform_molecule_dimensions(mol)
    except ValueError:
        uniform = False
    else:
        uniform = True

    if uniform:
        if orbital_window is not None:
            n_below, m_above = map(int, orbital_window)
            if not (0 <= n_below <= nocc and 0 <= m_above <= norb - nocc):
                raise ValueError("orbital_window out of bounds.")
            occ_start, occ_stop = nocc - n_below, nocc
            virt_start, virt_stop = nocc, nocc + m_above
        else:
            occ_start, occ_stop, virt_start, virt_stop = 0, nocc, nocc, norb
        Cocc = C[:, :, occ_start:occ_stop]
        Cvirt = C[:, :, virt_start:virt_stop]
        nocc, nvirt = occ_stop - occ_start, virt_stop - virt_start
        if e_mo is not None:
            ea_ei = e_mo[:, virt_start:virt_stop].unsqueeze(1) - e_mo[:, occ_start:occ_stop].unsqueeze(2)
            return nocc, nvirt, Cocc, Cvirt, ea_ei
        return nocc, nvirt, Cocc, Cvirt

    if orbital_window is not None:
        raise ValueError("orbital_window requires uniform nocc/norb across the batch.")
    nocc_max, nvirt_max = int(nocc_b.max().item()), int(nvirt_b.max().item())
    Cocc = torch.zeros((nmol, nbasis, nocc_max), device=device, dtype=dtype)
    Cvirt = torch.zeros((nmol, nbasis, nvirt_max), device=device, dtype=dtype)
    for i in range(nmol):
        nocc_i, norb_i = int(nocc_b[i].item()), int(norb_b[i].item())
        Cocc[i, :, :nocc_i] = C[i, :, :nocc_i]
        Cvirt[i, :, : nvirt_b[i]] = C[i, :, nocc_i:norb_i]

    if e_mo is not None:
        ea_ei = torch.zeros(nmol, nocc_max, nvirt_max, device=device, dtype=dtype)
        for i in range(nmol):
            nocc_i, norb_i = int(nocc_b[i].item()), int(norb_b[i].item())
            ea_ei[i, :nocc_i, : nvirt_b[i]] = e_mo[i, nocc_i:norb_i].unsqueeze(0) - e_mo[
                i, :nocc_i
            ].unsqueeze(1)
        return nocc_max, nvirt_max, Cocc, Cvirt, ea_ei
    return nocc_max, nvirt_max, Cocc, Cvirt


def print_rcis_analysis(excitation_energies, transition_dipole, oscillator_strength):
    """Print excitation energies, transition dipoles, and oscillator strengths."""
    print(f"Number of excited states: {excitation_energies.shape[1]}\n")
    print("Excitation energies E (eV), Transition dipoles d (au), and Oscillator strengths f (au)")
    row_format = "{:<10}   {:>10}   {:>10}   {:>10}      {:<10}"
    print(row_format.format("E", "d x", "d y", "d z", "f"))
    print("-" * 65)
    values = (
        excitation_energies.detach().cpu().tolist(),
        transition_dipole.detach().cpu().tolist(),
        oscillator_strength.detach().cpu().tolist(),
    )
    for mol_idx, (mol_energy, mol_dipole, mol_strength) in enumerate(zip(*values), start=1):
        if excitation_energies.shape[0] > 1:
            print(f"Molecule {mol_idx}:")
        for energy, (dx, dy, dz), strength in zip(mol_energy, mol_dipole, mol_strength):
            print(
                row_format.format(f"{energy:.6f}", f"{dx:.6f}", f"{dy:.6f}", f"{dz:.6f}", f"{strength:.6f}")
            )
        print("")
