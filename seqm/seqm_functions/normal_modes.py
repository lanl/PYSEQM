import torch


def normal_modes(molecule, energy):
    """
    Calculates the mass‐weighted Hessian and normal‐mode frequencies (in cm⁻¹) using PyTorch autograd.

    Parameters
    ----------
    molecule : molecule object
    energy : torch.Tensor
        A tensor representing the potential energy

    Returns
    -------
    frequencies_cm1 : torch.Tensor
        A 1D tensor of vibrational frequencies (in cm⁻¹), sorted in ascending order, with imaginary frequencies
        negative. The rigid-body modes (3 translations + 3 rotations, or 2 for a linear molecule) are projected out.
    modes : torch.Tensor
        A tensor of shape (3*N_atoms, 3*N_atoms–6) (3*N_atoms–5 for a linear molecule). Each column is a
        mass‐weighted normal‐mode eigenvector in Cartesian coordinates.

    Notes
    -----
    1. The Hessian matrix H is defined by H_{ij} = ∂²E/(∂x_i ∂x_j).
       We compute it by first taking ∂E/∂x (grad1) and then differentiating each component of grad1.
    2. Mass‐weighting: H_w = M^(−1/2) · H · M^(−1/2), where M is diagonal with each atom’s mass
       repeated for x, y, z. After diagonalizing H_w, the eigenvalues λ give normal-mode frequencies ω in cm⁻¹
       from the equation ω = sqrt(λ)/(2*pi*c)
    """
    if molecule.nmol != 1:
        raise ValueError(
            "Hessian and Normal mode calculation currently not available for a batch of more than one molecule. Please input only one molecule"
        )
        # TODO: extend this function to handle multiple molecules at once

    coords = molecule.coordinates

    # Sum energy to ensure it’s a scalar
    total_energy = energy.sum()

    # === 1) First derivative: ∂E/∂coords ===
    # create_graph=True is needed in order to take a second derivative (for Hessian)
    grad1 = torch.autograd.grad(total_energy, coords, create_graph=True)[0]
    # Flatten the gradient so that we can index each component: shape (3*N_atoms,)
    grad1_flat = grad1.view(-1)

    num_coords = grad1_flat.numel()  # should equal 3*N_atoms
    device = coords.device
    dtype = coords.dtype

    # Preallocate the Hessian (3N × 3N) on the same device/dtype
    H = torch.zeros((num_coords, num_coords), dtype=dtype, device=device)

    # === 2) Build Hessian by differentiating each component of grad1_flat ===
    # Note: create_graph=False here since we don't need third derivatives.
    # retain_graph=True is required until the last iteration;
    # PERFORMANCE NOTE: This loop is O(3N) autograd calls, which scales poorly for large molecules.
    # I could not make better approaches work like using torch.autograd.functional.hessian() or
    # using JAX with jax.hessian().
    for i in range(num_coords):
        # ∂(grad1_flat[i]) / ∂ coords  ⇒ shape (N_atoms, 3)
        grad2_i = torch.autograd.grad(grad1_flat[i], coords, retain_graph=True)[0]
        # Flatten and store in row i of H
        H[i, :] = grad2_i.view(-1)

    # === 3) Mass-weighted Hessian of the real (non-padded) atoms ===
    species = molecule.species.reshape(-1)
    real = species > 0
    dof = real.repeat_interleave(3)
    masses = molecule.const.mass[species][real]
    sqrt_mass = torch.sqrt(masses.repeat_interleave(3))
    H = 0.5 * (H + H.T)[dof][:, dof]  # autograd rows are symmetric only up to roundoff
    H_mass = H / (sqrt_mass[:, None] * sqrt_mass[None, :])

    # === 4) Rigid-body subspace: 3 translations + 3 rotations (2 for a linear molecule) ===
    # Projecting it out explicitly, instead of dropping the six lowest eigenvalues, keeps imaginary modes
    # (which sort below the zero modes) and the bending mode of a linear molecule.
    xyz = coords.detach().reshape(-1, 3)[real]
    xyz = xyz - (masses[:, None] * xyz).sum(0) / masses.sum()
    eye = torch.eye(3, dtype=dtype, device=device)
    translations = (sqrt_mass.view(-1, 3) * eye[:, None, :]).reshape(3, -1)
    rotations = (sqrt_mass.view(-1, 1)[::3] * torch.cross(eye[:, None, :], xyz[None], dim=-1)).reshape(3, -1)
    rigid = torch.cat((translations, rotations))  # (6, 3N)
    U, sv, _ = torch.linalg.svd(rigid.T, full_matrices=True)
    n_rigid = int((sv > 1.0e-8 * sv[0]).sum())
    internal = U[:, n_rigid:]  # orthonormal basis of the vibrational subspace
    if internal.shape[1] == 0:
        raise ValueError("The molecule has no vibrational modes.")

    # === 5) Diagonalize in the vibrational subspace ===
    eigvals, vecs = torch.linalg.eigh(internal.T @ H_mass @ internal)

    # === 6) Eigenvalues (eV/Å²/amu) to frequencies in cm⁻¹; imaginary modes are reported as negative numbers ===
    conv_factor = 521.470898
    frequencies_cm1 = conv_factor * torch.sign(eigvals) * torch.sqrt(eigvals.abs())
    vib_modes = (
        internal @ vecs
    )  # mass-weighted Cartesian eigenvectors, one per column, in ascending frequency

    # === 7) Print ===
    freq_list = frequencies_cm1.cpu().numpy().tolist()
    print("Vibrational Frequencies (cm⁻¹, negative = imaginary):")
    for i, freq in enumerate(freq_list, start=1):
        print(f"  Mode {i:3d}: {freq:12.6f}")

    return frequencies_cm1, vib_modes
