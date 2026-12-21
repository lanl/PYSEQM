import json
import types

import numpy as np
import pytest
import torch
from scipy.linalg import solve_continuous_lyapunov

import seqm.MolecularDynamics as mdmod
from seqm.MolecularDynamics import Molecular_Dynamics_Basic, Molecular_Dynamics_GLE, select_quantum_gle

from .test_md_checkpoint_resume import _build_molecule, _output_config, _read_last_frame, _seqm_parameters

A0 = np.array([[10.0, 20.0], [-20.0, 30.0]])  # 1/ps; synthetic, not a physical quantum set
C0 = np.array([[250.0, 40.0], [40.0, 300.0]])  # K
HC_KB = 1.4387769


def _p2(A, C, omega):
    """Stationary <p^2> of a harmonic oscillator coupled to a GLE (A in 1/time, C in K)."""
    n = len(A)
    M = np.zeros((n + 1, n + 1))
    M[0, 1], M[1, 0], M[1:, 1:] = 1.0, -(omega**2), -A
    BBT = np.zeros_like(M)
    BBT[1:, 1:] = A @ C + C @ A.T
    return solve_continuous_lyapunov(M, -BBT)[1, 1]


@pytest.fixture
def library(tmp_path, monkeypatch):
    entries = [
        {
            "coupling": "strong",
            "n_aux": 1,
            "reference_temperature": 300.0,
            "x_max": x,
            "units": {"A": "1/ps", "C": "K"},
            "source": "synthetic",
            "A": (A0 * k).tolist(),
            "C": (C0 * k).tolist(),
        }
        for x, k in ((5.0, 1.0), (12.0, 2.0), (8.0, 3.0))
    ]
    path = tmp_path / "lib.json"
    path.write_text(json.dumps({"entries": entries}))
    monkeypatch.setattr(mdmod, "_GLE_LIBRARY", str(path))


def test_scaling_with_temperature_is_exact_dimensional_scaling(library):
    assert _p2(np.array([[0.05]]), np.array([[300.0]]), 0.1) == pytest.approx(300.0)  # Langevin check
    for T in (100.0, 300.0, 450.0):
        lam = T / 300.0
        A, C, e = select_quantum_gle(T, 0.9 * 5.0 * T / HC_KB, n_aux=1)
        assert e["x_max"] == 5.0
        for omega in (0.003, 0.03, 0.3):
            assert _p2(A, C, omega * lam) == pytest.approx(lam * _p2(A0 * 1e-3, C0, omega), rel=1e-8)


def test_selection_and_errors(library):
    x_to_cm = lambda x: x * 300.0 / HC_KB
    for x, expected in ((4.9, 5.0), (5.0, 5.0), (5.1, 8.0), (8.5, 12.0)):
        assert select_quantum_gle(300.0, x_to_cm(x), n_aux=1)[2]["x_max"] == expected
    with pytest.raises(ValueError, match=r"fitted up to \d+ cm\^-1"):
        select_quantum_gle(300.0, x_to_cm(12.1), n_aux=1)
    with pytest.raises(ValueError, match=r"Available \(coupling, n_aux\)"):
        select_quantum_gle(300.0)  # default n_aux=6 is not in the synthetic library
    with pytest.raises(ValueError, match="positive"):
        select_quantum_gle(0.0, n_aux=1)


def test_bundled_default_set_reproduces_quantum_kinetic_energy():
    A, C, e = select_quantum_gle(300.0)
    assert e["n_aux"] == 6 and e["coupling"] == "strong"
    assert np.all(np.linalg.eigvals(A).real > 0) and np.linalg.eigvalsh(0.5 * (C + C.T)).min() > 0
    assert C[0, 0] == pytest.approx(300.0, rel=1e-3)
    for x in (0.5, 2.0, 4.0, 8.0, 18.0):
        got = _p2(A, C, x * 0.03927) / 300.0  # omega = x*kT/hbar, rad/fs at 300 K
        assert got == pytest.approx((x / 2) / np.tanh(x / 2), rel=0.15)


def test_constructor():
    params = {**_seqm_parameters("AM1"), "elements": [0, 1, 6]}
    with pytest.raises(ValueError, match="without A"):
        Molecular_Dynamics_GLE(C=C0, Temp=300.0, seqm_parameters=params, timestep=0.5)
    md = Molecular_Dynamics_GLE(Temp=300.0, seqm_parameters=params, timestep=0.5)
    assert md.ns == 6 and md.gle_info["coupling"] == "strong"


def test_checkpoint_resume_restores_thermostat_state(batch_molecule_data, device, tmp_path):
    species, coordinates = batch_molecule_data
    params = _seqm_parameters("AM1")

    def make(prefix):
        output = _output_config(prefix, [0], 3)
        return Molecular_Dynamics_GLE(
            A=A0, C=C0, A_units="1/ps", seqm_parameters=params, timestep=0.5, Temp=300.0, output=output
        ).to(device)

    def molecule():
        return _build_molecule(device, species.clone(), coordinates.clone(), params)

    mol = molecule()
    make(str(tmp_path / "full")).run(mol, steps=6, remove_com=None, seed=0)

    mol = molecule()
    md = make(str(tmp_path / "part"))
    save = md.save_checkpoint

    def save_then_crash(*a, **k):
        save(*a, **k)
        raise RuntimeError("simulated crash")

    md.save_checkpoint = save_then_crash
    with pytest.raises(RuntimeError, match="simulated crash"):
        md.run(mol, steps=6, remove_com=None, seed=0)
    Molecular_Dynamics_Basic.run_from_checkpoint(str(tmp_path / "part.restart.pt"), device=device)

    for a, b in zip(
        _read_last_frame(str(tmp_path / "full"), [0])[0][:2],
        _read_last_frame(str(tmp_path / "part"), [0])[0][:2],
    ):
        np.testing.assert_allclose(a, b, atol=1e-9)
    full, part = (
        torch.load(str(tmp_path / f"{n}.restart.pt"), weights_only=False)["gle"] for n in ("full", "part")
    )
    for key in ("s", "ethermo"):
        np.testing.assert_allclose(part[key].numpy(), full[key].numpy(), atol=1e-9)
    assert full["ethermo"].abs().max() > 0


def test_padded_atoms_do_not_feed_ethermo():
    md = object.__new__(Molecular_Dynamics_GLE)
    md.gle_A, md.gle_C, md.ns, md.timestep, md.Temp, md._gle_restart = A0 * 1e-3, C0, 1, 0.5, 300.0, None
    mass = torch.tensor([[[12.0], [1.0], [0.0], [0.0]], [[0.0], [0.0], [0.0], [0.0]]], dtype=torch.float64)
    mol = types.SimpleNamespace(
        coordinates=torch.zeros(2, 4, 3, dtype=torch.float64),
        velocities=torch.zeros(2, 4, 3, dtype=torch.float64),
        nmol=2,
        mass=mass,
        mass_inverse=torch.where(mass > 0, 1.0 / mass.clamp_min(1e-30), torch.zeros_like(mass)),
    )
    md._build_gle_matrices(mol)
    md._init_gle_state(mol)
    for _ in range(50):
        md._apply_langevin_thermostat(mol)
    pad = mass.squeeze(-1) == 0
    assert torch.all(mol.velocities[pad] == 0) and torch.all(md._gle_p[:, pad] == 0)
    assert md.ethermo[1] == 0.0 and md.ethermo[0] != 0.0


def test_xl_bomd_gle_checkpoint_resume(batch_molecule_data, device, tmp_path):
    from seqm.MolecularDynamics import XL_BOMD_GLE

    from .test_md_checkpoint_resume import _compare_runs, _run_checkpoint_resume, _run_continuous

    species, coordinates = batch_molecule_data
    params = _seqm_parameters("AM1")
    kw = dict(A=A0, C=C0, A_units="1/ps", xl_bomd_params={"k": 5})
    args = lambda: (XL_BOMD_GLE, params, device, species.clone(), coordinates.clone())  # runs mutate inputs
    cont = _run_continuous(*args(), str(tmp_path / "c"), [0, 1], 6, **kw)
    res = _run_checkpoint_resume(*args(), str(tmp_path / "r"), [0, 1], 6, 3, **kw)
    _compare_runs(cont, res, 6)
    ckpt = torch.load(str(tmp_path / "r.restart.pt"), weights_only=False)
    assert ckpt["MD_type"] == "XL_BOMD_GLE" and ckpt["gle"]["s"].shape[0] == 1 and "xl_ctx" in ckpt
