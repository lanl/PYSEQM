"""Implicit RCIS gradients and their matrix-free adjoint solve."""

import warnings

import torch

from .cg_solver import conjugate_gradient_batch, minres_batch
from .excited_state_utils import get_occ_virt

_DEGENERACY_ATOL = 1.0e-6
_DEGENERACY_RTOL = 1.0e-6
_ADJOINT_MAX_ITER = 200
_PRECONDITIONER_FLOOR = 1.0e-3
_PARAMETER_NAMES = ("g_ss", "g_pp", "g_sp", "g_p2", "h_sp")


def rcis_needs_grad(*tensors):
    return torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors)


def rcis_inputs(mol, e_mo, w):
    parameters = mol.parameters
    return (mol.molecular_orbitals, e_mo, w, *(parameters[name] for name in _PARAMETER_NAMES))


def make_rcis_response_builder(mol, matrix_vector_product, *, orbital_window=None, cache_chunk_plan=False):
    """Bind a native RCIS matrix action to the differentiable adjoint inputs."""

    def build_response(molecular_orbitals, e_mo, w, *parameter_values):
        _, _, Cocc, Cvirt, energy_differences = get_occ_virt(
            mol, orbital_window=orbital_window, e_mo=e_mo, molecular_orbitals=molecular_orbitals
        )
        parameters = dict(zip(_PARAMETER_NAMES, parameter_values))
        action_kwargs = {"parameters": parameters}
        if cache_chunk_plan:
            action_kwargs["chunk_plan_cache"] = {}

        def apply(vectors):
            return matrix_vector_product(mol, vectors, w, energy_differences, Cocc, Cvirt, **action_kwargs)

        return apply

    return build_response


def run_native_rcis(native_solver, response_builder, root_tol, *inputs):
    """Run a native Davidson primal and attach its implicit VJP when required."""

    with torch.no_grad():
        evals, amplitudes, nroots_target, precond_diag, valid_mask, _, converged = native_solver()
    unstable = rcis_instability_mask(evals, nroots_target)
    converged = converged & ~unstable
    if rcis_needs_grad(*inputs):
        evals, amplitudes = attach_implicit_rcis(
            evals, amplitudes, nroots_target, valid_mask, precond_diag, response_builder, root_tol, *inputs
        )
    return evals, amplitudes, nroots_target, converged, unstable


def attach_implicit_rcis(
    evals, amplitudes, nroots_target, valid_mask, precond_diag, response_builder, root_tol, *inputs
):
    """Attach an implicit VJP to roots produced by a native RCIS Davidson solve."""

    return _ImplicitRCISBackward.apply(
        response_builder, float(root_tol), evals, amplitudes, nroots_target, valid_mask, precond_diag, *inputs
    )


class RCISAdjointDegeneracyError(RuntimeError):
    """The loss depends on the rotation inside a degenerate cluster, so it has no well-defined gradient."""


class _ImplicitRCISBackward(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, response_builder, root_tol, evals, amplitudes, nroots_target, valid_mask, precond_diag, *inputs
    ):
        ctx.response_builder = response_builder
        ctx.root_tol = root_tol
        ctx.save_for_backward(evals, amplitudes, nroots_target, valid_mask, precond_diag, *inputs)
        return evals, amplitudes

    @staticmethod
    def backward(ctx, grad_evals, grad_amplitudes):
        if torch.is_grad_enabled():
            return _differentiable_backward(ctx, grad_evals, grad_amplitudes)
        evals, amplitudes, nroots_target, valid_mask, precond_diag, *inputs = ctx.saved_tensors
        active_roots = _active_root_mask(nroots_target)
        grad_evals = _zero_if_none(grad_evals, evals) * active_roots
        grad_amplitudes = _zero_if_none(grad_amplitudes, amplitudes)
        grad_amplitudes = grad_amplitudes * active_roots.unsqueeze(-1) * valid_mask.unsqueeze(1)

        detached_inputs, grad_inputs = [], []
        for tensor in inputs:
            detached = tensor.detach()
            if tensor.requires_grad:
                detached.requires_grad_(True)
                grad_inputs.append(detached)
            detached_inputs.append(detached)

        with torch.enable_grad():
            apply = ctx.response_builder(*detached_inputs)
            with torch.no_grad():
                adjoint = _solve_adjoint(
                    apply,
                    grad_amplitudes,
                    amplitudes,
                    evals,
                    nroots_target,
                    valid_mask,
                    precond_diag,
                    ctx.root_tol,
                )

            cotangent = grad_evals.unsqueeze(-1) * amplitudes - adjoint
            cotangent = cotangent * active_roots.unsqueeze(-1) * valid_mask.unsqueeze(1)
            root_indices, selected_lanes = _selected_root_indices(cotangent.abs().any(dim=-1))
            if root_indices is None:
                gradients = (None,) * len(grad_inputs)
            else:
                cotangent = _gather_root_vectors(cotangent, root_indices, selected_lanes)
                trial_vectors = _gather_root_vectors(amplitudes.detach(), root_indices, selected_lanes)
                scalar = torch.sum(cotangent * apply(trial_vectors))
                gradients = torch.autograd.grad(scalar, grad_inputs, allow_unused=True)

        grad_iter = iter(gradients)
        input_grads = [next(grad_iter) if tensor.requires_grad else None for tensor in inputs]
        return (None,) * (len(ctx.needs_input_grad) - len(inputs)) + tuple(input_grads)


def _differentiable_backward(ctx, grad_evals, grad_amplitudes):
    """Backward under create_graph=True, for a cotangent on the excitation energies only.

    The first-order backward detaches the inputs and amplitudes, so under create_graph its result is a
    constant so second derivatives through the CIS energies are wrong (e.g. parameter
    gradients of excited-state forces). For an energy cotangent g the gradient is,
    g X^T (dA/dtheta) X. Here X is re-attached through the implicit Function and
    X^T A(t) X is differentiated w.r.t. an alias t of each input only, with create_graph=True, so the
    result carries X^T d2A X through t and 2 X^T dA dX through X: the exact second derivative, without
    second derivatives of X.

    Cotangents on the amplitudes would need the derivative of the adjoint solve itself. A warning is issued when gradients are being tracked on the amplitudes.
    """
    if grad_amplitudes is not None and bool(grad_amplitudes.detach().abs().any()):
        warnings.warn(
            "RCIS: create_graph backward with a gradient on the CIS amplitudes is only first-order "
            "differentiable; higher derivatives through the amplitudes will be wrong.",
            RuntimeWarning,
        )
        with torch.no_grad():
            return _ImplicitRCISBackward.backward(ctx, grad_evals, grad_amplitudes)
    evals, amplitudes, nroots_target, valid_mask, precond_diag, *inputs = ctx.saved_tensors
    active_roots = _active_root_mask(nroots_target)
    grad_evals = _zero_if_none(grad_evals, evals) * active_roots
    # As in the first-order backward, apply A only to the roots that receive a gradient.
    root_indices, selected_lanes = _selected_root_indices(grad_evals.detach() != 0.0)
    if root_indices is None:
        return (None,) * len(ctx.needs_input_grad)
    vectors = _ImplicitRCISBackward.apply(
        ctx.response_builder,
        ctx.root_tol,
        evals.detach(),
        amplitudes.detach(),
        nroots_target,
        valid_mask,
        precond_diag,
        *inputs,
    )[1]
    vectors = _gather_root_vectors(vectors * valid_mask.unsqueeze(1), root_indices, selected_lanes)
    grad_evals = torch.gather(grad_evals, 1, root_indices) * selected_lanes
    aliases = [tensor.view_as(tensor) if tensor.requires_grad else tensor for tensor in inputs]
    apply = ctx.response_builder(*aliases)
    scalar = torch.sum(grad_evals * torch.sum(vectors * apply(vectors), dim=-1))
    wanted = [alias for alias, tensor in zip(aliases, inputs) if tensor.requires_grad]
    gradients = iter(torch.autograd.grad(scalar, wanted, create_graph=True, allow_unused=True))
    input_grads = [next(gradients) if tensor.requires_grad else None for tensor in inputs]
    return (None,) * (len(ctx.needs_input_grad) - len(inputs)) + tuple(input_grads)


def _solve_adjoint(apply, grad_amplitudes, amplitudes, evals, nroots_target, valid_mask, diagonal, root_tol):
    """Solve (A - w_n) z = P_n g, X_n^T z = 0 for every root n that receives an amplitude gradient.

    The forward solve gives the lowest k eigenpairs, so z is an analytic sum over the other known roots plus
    the solution of a symmetric positive definite system on the complement of span(X_1..X_k), found by PCG.
    That split assumes the k roots are the lowest ones and are converged.  Lanes where it fails (PCG sees
    nonpositive curvature, or the true residual is too large) are re-solved with MINRES on the complement of
    n's degenerate cluster only, which is symmetric and nonsingular but needs neither assumption.
    """

    active_roots = _active_root_mask(nroots_target)
    adjoint = torch.zeros_like(amplitudes)
    root_indices, lanes = _selected_root_indices(active_roots & grad_amplitudes.abs().any(dim=-1))
    if root_indices is None:
        return adjoint

    # The adjoint is linear in g: solve for unit-scale g so the tolerances are relative to the loss scale.
    gscale = torch.linalg.vector_norm(grad_amplitudes, ord=torch.inf, dim=(1, 2), keepdim=True)
    grad_amplitudes = grad_amplitudes / torch.where(gscale > 0.0, gscale, 1.0)
    basis = torch.where(active_roots.unsqueeze(-1) & valid_mask.unsqueeze(1), amplitudes, 0.0)
    grad = _gather_root_vectors(grad_amplitudes, root_indices, lanes)
    omega = torch.gather(evals, 1, root_indices)
    z_known, cluster = _known_state_adjoint(
        grad_amplitudes, basis, evals, omega, root_indices, active_roots, root_tol
    )
    tolerance = max(root_tol, 10.0 * torch.finfo(grad.dtype).eps)
    system = _DeflatedSystem(apply, basis, omega, diagonal, valid_mask.unsqueeze(1), tolerance)

    z, ok = system.solve(conjugate_gradient_batch, grad, active_roots.unsqueeze(1))
    z = z + z_known
    ok &= system.residual_ok(z, grad, cluster)
    retry = lanes & ~ok
    if bool(retry.any()):
        warnings.warn(
            "RCIS adjoint: deflated PCG failed for some roots; re-solving them with MINRES.", RuntimeWarning
        )
        z_retry, _ = system.solve(minres_batch, grad * retry.unsqueeze(-1), cluster)
        failed = retry & ~system.residual_ok(z_retry, grad, cluster)
        if bool(failed.any()):
            raise RuntimeError(
                f"RCIS adjoint did not converge for (molecule, root) {torch.nonzero(failed).tolist()}."
            )
        z = torch.where(retry.unsqueeze(-1), z_retry, z)

    molecule_idx, lane_idx = torch.nonzero(lanes, as_tuple=True)
    adjoint[molecule_idx, root_indices[molecule_idx, lane_idx]] = z[molecule_idx, lane_idx]
    return adjoint * gscale


class _DeflatedSystem:
    """Q (A - w_n) Q on lanes [mol, lane, nov], where Q removes a per-lane subset of the known roots."""

    def __init__(self, apply, basis, omega, diagonal, valid, tolerance):
        self.apply, self.basis, self.valid, self.tolerance = apply, basis, valid, tolerance
        self.shift = omega.unsqueeze(-1)
        self.precond = (diagonal.unsqueeze(1) - self.shift).abs().clamp(min=_PRECONDITIONER_FLOOR)

    def deflate(self, vectors, roots):
        """v - sum_{j in roots} X_j (X_j^T v), two passes for stability; roots is a [mol, lane|1, k] mask."""

        for _ in range(2):
            vectors = vectors - torch.bmm(torch.bmm(vectors, self.basis.transpose(1, 2)) * roots, self.basis)
        return torch.where(self.valid, vectors, 0.0)

    def solve(self, krylov, rhs, roots):
        """Solve Q (A - w) Q z = Q rhs with z in range(Q); returns z and a per-lane success mask."""

        shape = rhs.shape
        flat = (shape[0] * shape[1], shape[2])

        def project(v):
            return self.deflate(v.view(shape), roots).reshape(flat)

        def operator(v):
            u = v.view(shape)  # already in range(Q): every Krylov vector passes through project
            return project(self.apply(u) - self.shift * u)

        z, info = krylov(
            operator,
            project(rhs),
            M_diag=self.precond.reshape(flat),
            max_iter=_ADJOINT_MAX_ITER,
            tol=self.tolerance,
            project=project,
            return_info=True,
        )
        return self.deflate(z.view(shape), roots), info.converged.view(shape[:2])

    def residual_ok(self, z, grad, cluster):
        """Per-lane check of (A - w_n) z = P_n g, with the roots degenerate with n projected out of g."""

        expected = self.deflate(grad, cluster)
        residual = torch.where(self.valid, self.apply(z) - self.shift * z, 0.0) - expected
        scale = torch.linalg.vector_norm(z, ord=torch.inf, dim=-1).clamp(min=1.0)
        error = torch.linalg.vector_norm(residual, ord=torch.inf, dim=-1) / scale
        return error <= 100.0 * self.tolerance


def _known_state_adjoint(grad_amplitudes, basis, evals, omega, root_indices, active_roots, root_tol):
    """Return sum_{j != n} X_j (X_j^T g_n) / (w_j - w_n) and the mask of roots degenerate with n (incl. n)."""

    nroots = evals.shape[1]
    degeneracy_tol = max(_DEGENERACY_ATOL, 10.0 * root_tol)
    threshold = degeneracy_tol + _DEGENERACY_RTOL * (evals.abs() * active_roots).amax(dim=1)
    pair_active = (
        active_roots.unsqueeze(2)
        & active_roots.unsqueeze(1)
        & ~torch.eye(nroots, dtype=torch.bool, device=evals.device)
    )
    degenerate = pair_active & ((evals.unsqueeze(2) - evals.unsqueeze(1)).abs() <= threshold[:, None, None])

    # Inside a degenerate cluster only a rotation-invariant loss is differentiable: X_j^T g_n must equal
    # X_n^T g_j, and the singular pair is then dropped.  Anything else is rejected, not regularized.
    full_coupling = torch.bmm(grad_amplitudes, basis.transpose(1, 2))  # [m, n, j] = X_j^T g_n
    asymmetry = (full_coupling - full_coupling.transpose(1, 2)).abs() * degenerate
    bad = asymmetry > degeneracy_tol
    if bad.any():
        pairs = torch.nonzero(bad).tolist()
        raise RCISAdjointDegeneracyError(
            f"RCIS adjoint is ill-defined for degenerate (molecule, root, root): {pairs}"
        )

    index = root_indices.unsqueeze(-1).expand(-1, -1, nroots)
    regular = torch.gather(pair_active & ~degenerate, 1, index)
    gap = evals.unsqueeze(1) - omega.unsqueeze(-1)  # w_j - w_n
    coefficients = torch.where(
        regular, torch.gather(full_coupling, 1, index) / torch.where(regular, gap, 1.0), 0.0
    )
    own = root_indices.unsqueeze(-1) == torch.arange(nroots, device=evals.device)
    return torch.bmm(coefficients, basis), torch.gather(degenerate, 1, index) | own


def _selected_root_indices(selected):
    """Compact root selection independently for every molecule in the batch."""

    counts = selected.sum(dim=1)
    if not counts.any():
        return None, None

    nlanes = int(counts.max().item())
    root_indices = torch.argsort((~selected).to(torch.int64), dim=1, stable=True)[:, :nlanes]
    selected_lanes = torch.arange(nlanes, device=selected.device).unsqueeze(0) < counts.unsqueeze(1)
    return root_indices, selected_lanes


def _gather_root_vectors(vectors, root_indices, selected_lanes):
    """Gather selected root rows and zero padding introduced by batch compaction."""

    gathered = torch.gather(vectors, 1, root_indices.unsqueeze(-1).expand(-1, -1, vectors.shape[-1]))
    return gathered * selected_lanes.unsqueeze(-1)


def _active_root_mask(nroots_target):
    return (
        torch.arange(int(nroots_target.max().item()), device=nroots_target.device).unsqueeze(0)
        < nroots_target[:, None]
    )


def rcis_instability_mask(evals, nroots_target):
    """Return the per-molecule negative-root mask without synchronizing to Python."""
    active = _active_root_mask(nroots_target)
    return (active & ((evals < 0.0) | ~torch.isfinite(evals))).any(dim=1)


def validate_rcis_stability(evals, nroots_target):
    """Reject materially negative CIS roots from an unstable SCF stationary point."""

    active = _active_root_mask(nroots_target)
    unstable = active & ((evals < 0.0) | ~torch.isfinite(evals))
    if unstable.any():
        mol_idx, root_idx = torch.nonzero(unstable, as_tuple=True)
        values = evals[mol_idx, root_idx]
        details = ", ".join(
            f"mol {int(mol)} root {int(root)}: {value:.3e}"
            for mol, root, value in zip(mol_idx.tolist(), root_idx.tolist(), values.tolist())
        )
        raise RuntimeError(
            "RCIS stability failure: negative excitation root(s) indicate an unstable SCF stationary point; "
            + details
        )


def _zero_if_none(gradient, reference):
    return torch.zeros_like(reference) if gradient is None else gradient
