import torch

from seqm.seqm_functions.two_elec_two_center_int import rotate_to_bond_frame


def test_bond_frame_is_a_rotation_and_dRdv_matches_autograd():
    generator = torch.Generator().manual_seed(0)
    directions = torch.randn(200, 3, generator=generator, dtype=torch.float64)
    axis_aligned = torch.cat(
        (torch.eye(3), -torch.eye(3), torch.tensor([[-1.0, 1e-9, 0], [1, 1, 1], [-1, -1, -1]]))
    )
    v = torch.cat((directions, axis_aligned.to(torch.float64)))
    v = v / v.norm(dim=1, keepdim=True)

    rot, dRdv = rotate_to_bond_frame(v, calculate_gradient=True)
    identity = torch.eye(3, dtype=torch.float64)
    assert torch.allclose(rot[:, 0], v)
    assert torch.allclose(rot @ rot.transpose(1, 2), identity.expand_as(rot), atol=1e-14)
    assert torch.allclose(torch.linalg.det(rot), torch.ones(len(v), dtype=torch.float64), atol=1e-14)

    v.requires_grad_()
    rot_autograd = rotate_to_bond_frame(v)
    dRdv_autograd = torch.stack(
        [
            torch.stack(
                [torch.autograd.grad(rot_autograd[:, i, j].sum(), v, retain_graph=True)[0] for j in range(3)],
                dim=-1,
            )
            for i in range(3)
        ],
        dim=-2,
    )
    assert torch.allclose(dRdv, dRdv_autograd, atol=1e-13)
