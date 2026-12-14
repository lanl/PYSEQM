"""Batched matrix-free Krylov solvers: preconditioned CG (SPD) and MINRES (symmetric indefinite).

Both stop once ||r||_inf < tol * max(1, ||b||_inf) per example.  ``project``, if given, is applied to every
preconditioned vector to keep the iterates in an invariant subspace (deflation).  With ``return_info=True``
a solver returns ``(x, info)`` instead of raising.

The solvers are not differentiable: backpropagating through an unrolled iterative solve is wasteful and
only approximates the derivative of the solution, so differentiate implicitly instead.
"""

from typing import Callable, NamedTuple, Optional

import torch


class KrylovInfo(NamedTuple):
    converged: torch.Tensor  # [B] bool
    breakdown: torch.Tensor  # [B] bool


class _NotDifferentiable(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, *inputs):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, *grads):
        raise RuntimeError(
            "Krylov solves are not differentiable; detach the inputs or add an implicit-differentiation backward."
        )


def _setup(b, M_diag, project):
    dims = tuple(range(1, b.dim()))
    shape = (b.shape[0],) + (1,) * (b.dim() - 1)
    M_inv = None if M_diag is None else 1.0 / M_diag

    def precondition(r):
        z = r if M_inv is None else r * M_inv
        return z if project is None else project(z)

    return dims, shape, precondition


def _finish(name, x, info, return_info, max_iter, inputs):
    tracked = [t for t in inputs if t is not None and t.requires_grad]
    if tracked and torch.is_grad_enabled():
        x = _NotDifferentiable.apply(x, *tracked)
    if return_info:
        return x, info
    if info.breakdown.any():
        lanes = torch.nonzero(info.breakdown).squeeze(1).tolist()
        raise RuntimeError(
            f"{name} broke down (nonpositive curvature or non-SPD preconditioner) for examples {lanes}"
        )
    if not info.converged.all():
        lanes = torch.nonzero(~info.converged).squeeze(1).tolist()
        raise RuntimeError(f"{name} did not converge in {max_iter} steps for examples {lanes}")
    return x


def conjugate_gradient_batch(
    A: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    M_diag: Optional[torch.Tensor] = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    x0: Optional[torch.Tensor] = None,
    project: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    return_info: bool = False,
):
    """Batched preconditioned CG for SPD A, solving A(x) = b independently for each example on axis 0.

    An example whose curvature p.Ap or r.M^-1 r is not positive is frozen and reported as a breakdown.
    """
    if x0 is not None and x0.shape != b.shape:
        raise ValueError("x0 must have the same shape as b.")
    with torch.no_grad():
        x, info = _cg(A, b, M_diag, max_iter, tol, x0, project)
    return _finish("Conjugate gradient", x, info, return_info, max_iter, (b, M_diag, x0))


def _cg(A, b, M_diag, max_iter, tol, x0, project):
    dims, shape, precondition = _setup(b, M_diag, project)
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b.clone() if x0 is None else b - A(x)
    z = precondition(r)
    p = z.clone()
    rz = torch.sum(r * z, dim=dims)

    tol = tol * torch.linalg.vector_norm(b, ord=torch.inf, dim=dims).clamp(min=1.0)
    active = ~(torch.linalg.vector_norm(r, ord=torch.inf, dim=dims) < tol)
    breakdown = torch.zeros_like(active)
    for _ in range(max_iter):
        if not active.any():
            break
        Ap = A(p)
        pAp = torch.sum(p * Ap, dim=dims)
        bad = active & ~((pAp > 0.0) & (rz > 0.0))
        breakdown |= bad
        active = active & ~bad

        alpha = torch.where(active, rz / torch.where(active, pAp, 1.0), 0.0).view(shape)
        x.addcmul_(alpha, p)
        r.addcmul_(alpha, Ap, value=-1.0)
        active = active & ~(torch.linalg.vector_norm(r, ord=torch.inf, dim=dims) < tol)

        z = precondition(r)
        rz_new = torch.sum(r * z, dim=dims)
        beta = torch.where(active, rz_new / torch.where(active, rz, 1.0), 0.0).view(shape)
        p.mul_(beta).add_(z).masked_fill_(~active.view(shape), 0.0)
        rz = rz_new

    return x, KrylovInfo(converged=~active & ~breakdown, breakdown=breakdown)


def minres_batch(
    A: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    M_diag: Optional[torch.Tensor] = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    project: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    return_info: bool = False,
):
    """Batched preconditioned MINRES (Paige-Saunders) for symmetric, possibly indefinite A and positive M_diag."""
    with torch.no_grad():
        x, info = _minres(A, b, M_diag, max_iter, tol, project)
    return _finish("MINRES", x, info, return_info, max_iter, (b, M_diag))


def _minres(A, b, M_diag, max_iter, tol, project):
    dims, shape, precondition = _setup(b, M_diag, project)
    tiny = torch.finfo(b.dtype).tiny
    eps = torch.finfo(b.dtype).eps

    def col(t):
        return t.view(shape)

    def safe(t):
        return torch.where(t.abs() > tiny, t, 1.0)

    x = torch.zeros_like(b)
    r1 = r2 = b
    y = precondition(r1)
    beta_sq = torch.sum(r1 * y, dim=dims)
    breakdown = ~(beta_sq >= 0.0)
    beta = beta_sq.clamp(min=0.0).sqrt()
    # MINRES only tracks phibar = ||r||_{M^-1}; since ||r||_inf <= sqrt(max M) ||r||_{M^-1}, this target
    # guarantees the CG stopping test.
    sqrt_max_m = 1.0 if M_diag is None else M_diag.expand_as(b).amax(dim=dims).sqrt()
    target = tol * torch.linalg.vector_norm(b, ord=torch.inf, dim=dims).clamp(min=1.0) / sqrt_max_m
    slack = 64.0 * eps * beta_sq.clamp(min=0.0)  # roundoff in r.M^-1 r near convergence is not a breakdown
    active = (beta > 0.0) & ~breakdown

    zeros = torch.zeros_like(beta)
    old_beta, dbar, epsilon, phibar = zeros, zeros, zeros, beta
    cs, sn = -torch.ones_like(beta), zeros
    w = w2 = torch.zeros_like(b)
    for iteration in range(max_iter):
        if not active.any():
            break
        v = torch.where(col(active), y / col(safe(beta)), 0.0)
        y = A(v)
        if iteration > 0:
            y = y - col(beta / safe(old_beta)) * r1
        alpha = torch.sum(v * y, dim=dims)
        y = y - col(alpha / safe(beta)) * r2
        r1, r2 = r2, y
        y = precondition(r2)
        old_beta = beta
        beta_sq = torch.sum(r2 * y, dim=dims)
        bad = active & ~(beta_sq >= -slack)
        beta = beta_sq.clamp(min=0.0).sqrt()

        old_epsilon = epsilon
        delta = cs * dbar + sn * alpha
        gbar = sn * dbar - cs * alpha
        epsilon = sn * beta
        dbar = -cs * beta
        gamma = torch.hypot(gbar, beta).clamp(min=eps)
        cs, sn = gbar / gamma, beta / gamma
        phi = cs * phibar
        phibar = sn * phibar

        w1, w2 = w2, w
        w = (v - col(old_epsilon) * w1 - col(delta) * w2) / col(gamma)
        x.addcmul_(col(torch.where(active, phi, 0.0)), w)

        bad |= active & ~(torch.isfinite(phibar) & torch.isfinite(phi))
        done = phibar <= target
        breakdown |= bad & ~done
        active = active & ~bad & ~done

    return x, KrylovInfo(converged=~active & ~breakdown, breakdown=breakdown)


# Example Usage
if __name__ == "__main__":
    # Parameters
    batch = 1
    n = 5  # Dimension of the matrix
    k = 1  # Number of right-hand sides
    tol = 1e-6
    max_iter = 100

    # Device configuration: use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Generate a random SPD matrix A
    torch.manual_seed(0)
    A_dense = torch.rand(batch, n, n, device=device)
    A_dense = A_dense + A_dense.mT + 100 * n * torch.eye(n, device=device).unsqueeze(0)  # Ensures SPD
    print(f"A shape is {A_dense.shape}")
    applyA = lambda b: torch.einsum("bij,bj->bi", A_dense, b)

    # Alternatively, define A as a sparse matrix or a linear operator
    # For this example, we'll use the dense matrix

    # Define right-hand side B as multiple vectors
    B = torch.randn(batch, n, device=device)

    # Optionally, define a preconditioner (Jacobi: diagonal of A)
    M = torch.diagonal(A_dense, dim1=1, dim2=2).to(device)  # Shape: (n,)

    # Solve AX = B using CG
    X = conjugate_gradient_batch(applyA, B, tol=tol, max_iter=max_iter, M_diag=M)

    # Verify the solution
    with torch.no_grad():
        residual = applyA(X) - B
        residual_norm = torch.norm(residual, dim=1)
        print(f"Residual norms after CG: {residual_norm.cpu().numpy()}")

        # Optionally, compute the relative residual
        relative_residual = residual_norm / torch.norm(B, dim=1)
        print(f"Relative residual norms: {relative_residual.cpu().numpy()}")
