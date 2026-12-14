import pytest
import torch

from seqm.seqm_functions.cg_solver import conjugate_gradient_batch, minres_batch


@pytest.mark.parametrize(
    "solver, shift", [(conjugate_gradient_batch, 0.5), (minres_batch, -2.0)], ids=["cg", "minres_indefinite"]
)
def test_krylov_solver_matches_dense_solve(device, solver, shift):
    generator = torch.Generator().manual_seed(0)
    batch, n = 3, 30
    q = torch.linalg.qr(torch.randn(batch, n, n, dtype=torch.float64, generator=generator))[0]
    eigenvalues = 5.0 * torch.rand(batch, n, dtype=torch.float64, generator=generator) + shift
    eigenvalues[eigenvalues.abs() < 0.1] = 0.3
    matrix = (q @ torch.diag_embed(eigenvalues) @ q.mT).to(device)
    rhs = torch.randn(batch, n, dtype=torch.float64, generator=generator).to(device).requires_grad_(True)
    precond = matrix.diagonal(dim1=1, dim2=2).abs().clamp(min=1.0e-3)

    x = solver(
        lambda v: torch.einsum("bij,bj->bi", matrix, v), rhs, M_diag=precond, max_iter=300, tol=1.0e-12
    )
    expected = torch.linalg.solve(matrix, rhs)
    torch.testing.assert_close(x, expected, rtol=1.0e-9, atol=1.0e-10)

    with pytest.raises(RuntimeError, match="not differentiable"):
        x.sum().backward()
