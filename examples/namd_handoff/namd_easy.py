#!/usr/bin/env python3
"""Run PYSEQM surface-hopping (FSSH) nonadiabatic dynamics from a folder of XYZ files.

One command does everything: excited-state calculation -> pick the starting
state for each trajectory -> run the dynamics on all visible GPUs.

    python namd_easy.py --test    --xyz-dir geoms --wavelength-nm 400 --out run1
    python namd_easy.py           --xyz-dir geoms --wavelength-nm 400 --out run1
    python namd_easy.py --status  --out run1

It is safe to stop and re-run the same command: finished work is skipped and
unfinished trajectories resume from their last checkpoint.
See README.md for details.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# ======================================================================== helpers
# (copied into every script on purpose: each script is standalone and imports nothing from the others)

HBAR_EV_FS = 0.6582119514


HC_EV_NM = 1239.8419843320026


ELEMENTS = {
    s: i + 1
    for i, s in enumerate(
        "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
        "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe".split()
    )
}


VALENCE = {1: 1, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 14: 4, 15: 5, 16: 6, 17: 7, 35: 7, 53: 7}


def read_xyz(path: Path):
    """Read one XYZ frame. Columns: element x y z [vx vy vz]. Velocities are in Angstrom/fs.

    Returns species (sorted by decreasing atomic number, as PYSEQM requires),
    coordinates, velocities (or None if the file has none).
    """
    lines = path.read_text(errors="ignore").splitlines()
    nat = int(lines[0].split()[0])
    rows = [ln.split() for ln in lines[2 : 2 + nat]]
    if len(rows) != nat or any(len(r) < 4 for r in rows):
        raise ValueError(f"{path}: expected {nat} atom lines with 'element x y z'.")
    try:
        species = np.array([int(r[0]) if r[0].isdigit() else ELEMENTS[r[0].capitalize()] for r in rows])
    except KeyError as exc:
        raise ValueError(f"{path}: unknown element {exc}") from None
    coords = np.array([[float(x) for x in r[1:4]] for r in rows])
    has_v = all(len(r) >= 7 for r in rows)
    vel = np.array([[float(x) for x in r[4:7]] for r in rows]) if has_v else None
    order = np.argsort(-species, kind="stable")
    return species[order], coords[order], (vel[order] if has_v else None)


def check_geometries(files):
    """Fail early, with a plain-English message, on things that would crash PYSEQM later."""
    for f in files:
        sp = read_xyz(f)[0]
        if all(int(z) in VALENCE for z in sp) and sum(VALENCE[int(z)] for z in sp) % 2:
            sys.exit(
                f"ERROR: {f.name} has an odd number of electrons (open shell). "
                "This workflow needs closed-shell molecules: check for a missing/extra atom or charge."
            )


def warn_if_langevin_mismatch(xyz_dir: Path, args):
    """The geometries/velocities came from a Langevin run with some method; warn if this step uses another."""
    f = Path(xyz_dir) / "langevin_settings.json"
    if not f.exists():
        return
    old = json.loads(f.read_text())
    if (old.get("method"), old.get("dispersion") or None) != (
        args.method,
        getattr(args, "dispersion", None) or None,
    ):
        print(
            f"WARNING: these geometries were equilibrated with {old.get('method')}/{old.get('dispersion')}, "
            f"but this step uses {args.method}/{getattr(args, 'dispersion', None)}. Intended? "
            "(Use the same --method/--dispersion in every step unless you know why not.)",
            flush=True,
        )


def find_xyz(xyz_dir: Path):
    files = sorted(xyz_dir.glob("*.xyz"))
    if not files:
        sys.exit(f"ERROR: no .xyz files found in {xyz_dir}")
    return files


def seqm_parameters(args, n_states):
    extra = {"dispersion": args.dispersion} if getattr(args, "dispersion", None) else {}
    return {
        "method": args.method,
        **extra,
        "elements": args.elements,
        "scf_eps": 1.0e-8,
        "scf_converger": [1],
        "excited_states": {
            "n_states": n_states,
            "method": "cis",
            "tolerance": 5.0e-6,
            "make_best_guess": True,
        },
        "analytical_gradient": [True],
        "nonadiabatic": {"tdc_method": "overlap", "decohere_on_hop": True},
    }


def setup_torch(device_name):
    import torch

    torch.set_default_dtype(torch.float64)
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return torch, device


def gpu_count():
    try:
        import torch

        return torch.cuda.device_count()
    except Exception:
        return 0


def compute_excited_states(files, args, out: Path):
    """Run CIS once per geometry; cache to out/excited_states.csv. Returns {filename: [(state, E, f), ...]}."""
    csv_path = out / "excited_states.csv"
    meta_path = out / "excited_states.json"
    meta = {
        "method": args.method,
        "dispersion": getattr(args, "dispersion", None) or None,
        "n_states": args.n_states,
    }
    table: dict[str, list] = {}
    if csv_path.exists():
        if meta_path.exists():  # never mix excited states computed with a different Hamiltonian
            old = json.loads(meta_path.read_text())
            if (old["method"], old["dispersion"]) != (meta["method"], meta["dispersion"]):
                sys.exit(
                    f"ERROR: {csv_path} was computed with {old['method']}/{old['dispersion']}, but you asked for "
                    f"{meta['method']}/{meta['dispersion']}. Use matching --method/--dispersion, or a new --out."
                )
            if old["n_states"] < meta["n_states"]:
                sys.exit(
                    f"ERROR: {csv_path} only contains {old['n_states']} states but --n-states is {meta['n_states']}. "
                    "Lower --n-states or recompute (new --out)."
                )
        with csv_path.open() as fh:
            for r in csv.DictReader(fh):
                if (
                    int(r["state"]) <= args.n_states
                ):  # a longer list (e.g. from the spectrum step) is truncated
                    table.setdefault(r["file"], []).append(
                        (int(r["state"]), float(r["energy_eV"]), float(r["oscillator_strength"]))
                    )
    elif not meta_path.exists():
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    todo = [f for f in files if f.name not in table]
    if not todo:
        return table

    torch, device = setup_torch("cuda:0" if gpu_count() else "cpu")
    from seqm.api import Constants
    from seqm.ElectronicStructure import Electronic_Structure
    from seqm.Molecule import Molecule

    params = seqm_parameters(args, args.n_states)
    params.pop("analytical_gradient")
    params.pop("nonadiabatic")
    const = Constants().to(device)
    esdriver = Electronic_Structure(params).to(device)
    print(f"Excited states (CIS) for {len(todo)} geometries ...", flush=True)
    new = not csv_path.exists()
    with csv_path.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["file", "state", "energy_eV", "oscillator_strength"])
        for i, f in enumerate(todo):
            sp, xyz, _ = read_xyz(f)
            sp_t = torch.as_tensor(sp[None], dtype=torch.long, device=device)
            xyz_t = torch.as_tensor(xyz[None], dtype=torch.float64, device=device)
            try:
                with contextlib.redirect_stdout(io.StringIO()):  # PYSEQM prints a lot
                    mol = Molecule(const, params, xyz_t, sp_t).to(device)
                    esdriver(mol)
            except Exception as exc:  # e.g. SCF does not converge for a bad geometry
                msg = f"{f.name}: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}"
                print(f"  [{i + 1}/{len(todo)}] SKIPPED {msg}", flush=True)
                with (out / "skipped_geometries.txt").open("a") as sk:
                    sk.write(msg + "\n")
                continue
            e = mol.cis_energies[0].tolist()
            osc = mol.oscillator_strength[0].tolist()
            # PYSEQM can return more roots than requested (e.g. 15 for n_states=12): keep exactly n_states
            rows = [(s + 1, e[s], max(osc[s], 0.0)) for s in range(min(len(e), args.n_states))]
            for r in rows:
                w.writerow([f.name, *r])
            fh.flush()
            table[f.name] = rows
            print(f"  [{i + 1}/{len(todo)}] {f.name}: S1 = {rows[0][1]:.3f} eV", flush=True)
    return table


def state_weights(rows, wavelength_nm, pulse_fwhm_fs):
    """Probability of each state being the one excited by the laser (oscillator strength x spectral overlap)."""
    center = HC_EV_NM / wavelength_nm
    energies = np.array([r[1] for r in rows])
    osc = np.array([r[2] for r in rows])
    if pulse_fwhm_fs <= 0:  # no pulse width: the state nearest to the laser energy
        w = np.zeros(len(rows))
        w[int(np.argmin(abs(energies - center)))] = 1.0
        return w
    T = pulse_fwhm_fs / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    sigma = HBAR_EV_FS / (math.sqrt(2.0) * T)
    w = osc * np.exp(-0.5 * ((energies - center) / sigma) ** 2)
    if not np.isfinite(w.sum()) or w.sum() <= 0:
        return np.ones_like(w) / len(w)  # nothing absorbs at this wavelength -> uniform
    return w / w.sum()


def repair_h5_for_resume(batch_dir: Path, ckpt_path: Path):
    """After a hard stop (time limit, kill) the HDF5 files are still flagged 'open for write' and may
    contain frames written after the last checkpoint. PYSEQM refuses to resume in that state, so
    clear the flag and drop the frames beyond the checkpoint (they get recomputed)."""
    import h5py
    import torch

    step_done = int(torch.load(ckpt_path, map_location="cpu", weights_only=False)["step_done"])
    for path in sorted(batch_dir.glob("*.h5")):
        subprocess.run(["h5clear", "-s", str(path)], check=False, capture_output=True)
        with h5py.File(path, "r+") as h5:

            def trim(name, obj):
                if isinstance(obj, h5py.Group) and "n_written" in obj.attrs and "steps" in obj:
                    n = int(obj.attrs["n_written"])
                    keep = int(np.sum(obj["steps"][:n] <= step_done))
                    if keep < n:
                        obj.attrs["n_written"] = keep

            h5.visititems(trim)


# --------------------------------------------------------------------------- input


# --------------------------------------------------------------------------- settings


# --------------------------------------------------------------------------- excited states / start state


def choose_state(rows, args, rng: random.Random):
    """Pick the initial excited state for one geometry."""
    if args.initial_state is not None:
        return args.initial_state
    w = state_weights(rows, args.wavelength_nm, args.pulse_fwhm_fs)
    idx = int(np.searchsorted(np.cumsum(w), rng.random(), side="left"))
    return rows[min(idx, len(rows) - 1)][0]


def check_states_above_cutoff(table, csv_path: Path, args):
    """If more states were computed than --n-states, say how much of the laser's absorption lies in the ones we drop."""
    if args.initial_state is not None:
        return
    full: dict[str, list] = {}
    with csv_path.open() as fh:
        for r in csv.DictReader(fh):
            if r["file"] in table:
                full.setdefault(r["file"], []).append(
                    (int(r["state"]), float(r["energy_eV"]), float(r["oscillator_strength"]))
                )
    if not full or max(r[0] for v in full.values() for r in v) <= args.n_states:
        return  # nothing beyond the cutoff was computed, so there is nothing to compare with
    lost = 0.0
    for rows in full.values():
        w = state_weights(rows, args.wavelength_nm, args.pulse_fwhm_fs)
        lost += sum(wi for (s, _, _), wi in zip(rows, w) if s > args.n_states)
    lost /= len(full)
    if lost > 0.01:
        top = max(r[0] for v in full.values() for r in v)
        sys.exit(
            f"ERROR: {100 * lost:.0f} % of the absorption at {args.wavelength_nm:g} nm is into states above "
            f"S{args.n_states}, which this run does not include. Use a larger --n-states (up to {top} are computed), "
            "or another wavelength."
        )


def make_manifest(files, table, args, out: Path):
    """Assign start state + seed to every trajectory and group them into batches (same atom count)."""
    path = out / "manifest.csv"
    if path.exists():
        with path.open() as fh:
            return list(csv.DictReader(fh))
    check_states_above_cutoff(table, out / "excited_states.csv", args)
    rng = random.Random(args.seed)
    by_n: dict[int, list] = {}
    files = [f for f in files if f.name in table]
    if not files:
        sys.exit(
            "ERROR: the excited-state calculation failed for every geometry (see skipped_geometries.txt)."
        )
    for i, f in enumerate(files):
        n = len(read_xyz(f)[0])
        state = choose_state(table[f.name], args, rng)
        by_n.setdefault(n, []).append(
            {"traj": i, "file": str(f.resolve()), "seed": rng.randint(1, 2**31 - 1), "initial_state": state}
        )
    chosen = [r["initial_state"] for v in by_n.values() for r in v]
    if (
        args.initial_state is None
        and max(chosen) == args.n_states
        and chosen.count(args.n_states) > 0.5 * len(chosen)
    ):
        sys.exit(
            f"ERROR: most trajectories would start in the highest computed state (S{args.n_states}): the laser is probably "
            "above the computed states. Use a larger --n-states or a longer wavelength."
        )
    rows, bid = [], 0
    for n in sorted(by_n):
        for k in range(0, len(by_n[n]), args.batch_size):
            for r in by_n[n][k : k + args.batch_size]:
                rows.append({**r, "batch": f"{bid:04d}"})
            bid += 1
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["traj", "file", "seed", "initial_state", "batch"])
        w.writeheader()
        w.writerows(rows)
    return rows


# --------------------------------------------------------------------------- running a batch


def run_batch(batch_rows, batch_dir: Path, settings, device, steps):
    import torch

    from seqm.api import Constants, Molecule, SurfaceHoppingDynamics

    batch_dir.mkdir(parents=True, exist_ok=True)
    ckpt = batch_dir / "namd.restart.pt"
    if ckpt.exists():
        print(f"[batch {batch_rows[0]['batch']}] resuming from checkpoint", flush=True)
        repair_h5_for_resume(batch_dir, ckpt)
        SurfaceHoppingDynamics.run_from_checkpoint(str(ckpt), device=device)
        return

    sp, xyz, vel = zip(*[read_xyz(Path(r["file"])) for r in batch_rows])
    species = torch.as_tensor(np.stack(sp), dtype=torch.long, device=device)
    coords = torch.as_tensor(np.stack(xyz), dtype=torch.float64, device=device)
    params = settings["seqm_parameters"]
    mol = Molecule(Constants().to(device), params, coords, species).to(device)
    have_vel = all(v is not None for v in vel)
    if have_vel:
        with torch.no_grad():
            mol.velocities = torch.as_tensor(np.stack(vel), dtype=torch.float64, device=device)
    # otherwise PYSEQM samples Maxwell-Boltzmann velocities at temperature_K

    every = max(1, round(settings["save_every_fs"] / settings["timestep_fs"]))
    output = {
        "molid": list(range(len(batch_rows))),
        "prefix": str(batch_dir / "namd"),
        "print every": max(1, steps // 10),
        "checkpoint every": settings["checkpoint_every"],
        "xyz": 0,
        "h5": {"data": every, "coordinates": every, "velocities": 0, "forces": 0, "nonadiabatic": every},
    }
    dyn = SurfaceHoppingDynamics(
        seqm_parameters=params,
        timestep=settings["timestep_fs"],
        Temp=0.0 if have_vel else settings["temperature_K"],
        initial_state=torch.as_tensor(
            [int(r["initial_state"]) for r in batch_rows], dtype=torch.long, device=device
        ),
        output=output,
    ).to(device)
    dyn.run(mol, steps=steps, reuse_P=True, remove_com=None, seed=int(batch_rows[0]["seed"]))


def worker(args):
    """Claim and run batches until none are left. One worker per GPU."""
    out = Path(args.out).resolve()
    settings = json.loads((out / "settings.json").read_text())
    with (out / "manifest.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    batches: dict[str, list] = {}
    for r in rows:
        batches.setdefault(r["batch"], []).append(r)
    torch, device = setup_torch(args.device)
    torch.set_num_threads(int(os.environ.get("PYSEQM_NAMD_THREADS", "8")))
    steps = settings["steps"]
    claims = out / "claims"
    claims.mkdir(exist_ok=True)

    for bid, brows in batches.items():
        bdir = out / "batches" / f"batch_{bid}"
        if (bdir / "DONE").exists() or (bdir / "FAILED").exists():
            continue
        try:
            (claims / f"batch_{bid}").mkdir()  # atomic: only one worker gets each batch
        except FileExistsError:
            continue
        print(f"[batch {bid}] start: {len(brows)} trajectories, {steps} steps, device {device}", flush=True)
        t0 = time.time()
        try:
            run_batch(brows, bdir, settings, device, steps)
            (bdir / "DONE").write_text("ok\n")
            print(f"[batch {bid}] done in {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception:
            bdir.mkdir(parents=True, exist_ok=True)
            (bdir / "FAILED").write_text(traceback.format_exc())
            print(f"[batch {bid}] FAILED (see {bdir / 'FAILED'}); continuing", flush=True)
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- driver


def status(out: Path):
    man = out / "manifest.csv"
    if not man.exists():
        print("No run found yet (manifest.csv missing).")
        return
    with man.open() as fh:
        rows = list(csv.DictReader(fh))
    ids = sorted({r["batch"] for r in rows})
    size = {b: sum(r["batch"] == b for r in rows) for b in ids}
    done = [b for b in ids if (out / "batches" / f"batch_{b}" / "DONE").exists()]
    failed = [b for b in ids if (out / "batches" / f"batch_{b}" / "FAILED").exists()]
    print(f"Trajectories: {sum(size[b] for b in done)}/{len(rows)} finished")
    print(
        f"Batches:      {len(done)} done, {len(failed)} failed, {len(ids) - len(done) - len(failed)} not finished"
    )
    for b in failed:
        err = (out / "batches" / f"batch_{b}" / "FAILED").read_text().strip().splitlines()[-1]
        print(f"  batch {b} FAILED: {err}")
    print(f"Results (HDF5) are in {out / 'batches'}")


def launch_workers(args, out: Path, n_batches: int):
    n_gpu = gpu_count()
    if args.gpus is not None:
        gpu_ids = [int(g) for g in args.gpus.split(",")]
    else:
        gpu_ids = list(range(n_gpu))
    if not gpu_ids:
        print("WARNING: no GPU found, running on CPU (this will be very slow).")
        gpu_ids = [None]
    gpu_ids = gpu_ids[: max(1, n_batches)]
    (out / "logs").mkdir(exist_ok=True)
    # a fresh launch means any old claims are leftovers from a stopped run
    for c in (out / "claims").glob("batch_*"):
        c.rmdir()
    # ...and a batch that FAILED last time gets another try (e.g. after fixing a GPU-memory problem)
    for f in (out / "batches").glob("batch_*/FAILED"):
        f.unlink()
    procs = []
    for g in gpu_ids:
        env = dict(os.environ)
        if g is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(g)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--out",
            str(out),
            "--device",
            "cuda:0" if g is not None else "cpu",
        ]
        log = (out / "logs" / f"gpu{g}.log").open("a")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"  started worker on GPU {g}  (log: {out / 'logs' / f'gpu{g}.log'})", flush=True)
    for p in procs:
        p.wait()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Output folder for this run (created if needed).")
    ap.add_argument("--xyz-dir", help="Folder with starting geometries, one .xyz per trajectory.")
    g = ap.add_argument_group("excitation (pick one)")
    g.add_argument(
        "--wavelength-nm",
        type=float,
        help="Laser wavelength; start states are drawn from the absorption spectrum.",
    )
    g.add_argument(
        "--initial-state", type=int, help="Instead: start every trajectory in this state (1 = S1)."
    )
    g.add_argument(
        "--pulse-fwhm-fs",
        type=float,
        default=100.0,
        help="Laser pulse width (default 100). 0 = nearest state.",
    )
    g = ap.add_argument_group("dynamics")
    g.add_argument(
        "--time-fs", type=float, default=400.0, help="Simulation length per trajectory (default 400 fs)."
    )
    g.add_argument("--timestep-fs", type=float, default=0.05, help="Time step (default 0.05 fs).")
    g.add_argument("--n-states", type=int, default=9, help="Number of CIS excited states (default 9).")
    g.add_argument("--method", default="AM1", help="Semiempirical method (default AM1).")
    g.add_argument(
        "--dispersion", default=None, help="Dispersion correction, e.g. FS1 (AM1) or D3 (OM2/OM3)."
    )
    g.add_argument(
        "--excited-states",
        metavar="CSV",
        help="Reuse the excited_states.csv written by spectrum_easy.py instead of recomputing it.",
    )
    g.add_argument(
        "--temperature-K", type=float, default=300.0, help="Only used if the XYZ files have no velocities."
    )
    g.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Trajectories per GPU at once (default 1; use 1-2 for ~200 atoms).",
    )
    g.add_argument(
        "--save-every-fs",
        type=float,
        default=0.2,
        help="Write coordinates/populations every this many fs (default 0.2).",
    )
    g.add_argument(
        "--checkpoint-every",
        type=int,
        default=2000,
        help="Checkpoint every N steps for restart (default 2000).",
    )
    g.add_argument("--seed", type=int, default=12345)
    g = ap.add_argument_group("hardware / mode")
    g.add_argument("--gpus", help="Comma-separated GPU ids to use, e.g. 0,1 (default: all visible).")
    g.add_argument(
        "--test", action="store_true", help="Quick check: 1 geometry, 20 steps; reports time and GPU memory."
    )
    g.add_argument("--status", action="store_true", help="Show progress of --out and exit.")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--device", default="cuda:0", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not (args.worker or args.status):
        if not args.xyz_dir:
            ap.error("--xyz-dir is required")
        if args.wavelength_nm is None and args.initial_state is None:
            ap.error("give either --wavelength-nm or --initial-state")
        if args.initial_state is not None and not 1 <= args.initial_state <= args.n_states:
            ap.error("--initial-state must be between 1 and --n-states")
    return args


def main():
    args = parse_args()

    out = Path(args.out).resolve()
    if args.worker:
        return worker(args)
    if args.status:
        return status(out)

    if args.test:
        out = out / "_test"
        shutil.rmtree(out, ignore_errors=True)  # tests always start clean
    out.mkdir(parents=True, exist_ok=True)
    (out / "claims").mkdir(exist_ok=True)
    files = find_xyz(Path(args.xyz_dir))
    if args.test:
        files = files[:1]
    check_geometries(files)
    warn_if_langevin_mismatch(Path(args.xyz_dir), args)
    args.elements = [0] + sorted({int(z) for f in files for z in read_xyz(f)[0]})
    steps = max(1, round(args.time_fs / args.timestep_fs))

    settings = {
        "steps": steps if not args.test else 20,
        "timestep_fs": args.timestep_fs,
        "temperature_K": args.temperature_K,
        "save_every_fs": args.save_every_fs,
        "checkpoint_every": 0 if args.test else args.checkpoint_every,
        "batch_size": args.batch_size,
        "seqm_parameters": seqm_parameters(args, args.n_states),
    }
    sp0 = read_xyz(files[0])
    print(
        f"Found {len(files)} geometries ({len(sp0[0])} atoms in {files[0].name}); "
        f"velocities in file: {'yes' if sp0[2] is not None else f'no -> Maxwell-Boltzmann at {args.temperature_K:g} K'}"
    )
    print(
        f"Plan: {steps} steps x {args.timestep_fs} fs = {steps * args.timestep_fs:g} fs per trajectory, "
        f"{args.n_states} CIS states, {args.method}, batch size {args.batch_size}"
    )

    if (out / "settings.json").exists():
        old = json.loads((out / "settings.json").read_text())
        if old != settings:
            sys.exit(
                f"ERROR: {out} already holds a run with different settings. Use a new --out folder "
                f"(or delete {out}) to start a different calculation."
            )

    if args.excited_states:
        src = Path(args.excited_states)
        if not src.exists():
            sys.exit(f"ERROR: {src} not found.")
        if not (out / "excited_states.csv").exists():
            shutil.copy(src, out / "excited_states.csv")
            if src.with_suffix(".json").exists():
                shutil.copy(src.with_suffix(".json"), out / "excited_states.json")
            print(f"Reusing excited states from {src}")
    table = compute_excited_states(files, args, out)
    rows = make_manifest(files, table, args, out)
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")  # only after all checks passed
    states = [int(r["initial_state"]) for r in rows]
    print("Start-state populations: " + ", ".join(f"S{s}: {states.count(s)}" for s in sorted(set(states))))
    n_batches = len({r["batch"] for r in rows})

    print(f"Running dynamics: {len(rows)} trajectories in {n_batches} batches", flush=True)
    t0 = time.time()
    if args.test:
        run_test(args, out, settings)
        return
    launch_workers(args, out, n_batches)
    print(f"Finished in {(time.time() - t0) / 3600:.2f} h.")
    status(out)


def run_test(args, out: Path, settings):
    torch, device = setup_torch("cuda:0" if gpu_count() else "cpu")
    with (out / "manifest.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["batch"] == "0000"]
    bdir = out / "batches" / "batch_0000"
    shutil.rmtree(bdir, ignore_errors=True)
    t0 = time.time()
    run_batch(rows, bdir, settings, device, 20)
    per_step = (time.time() - t0) / 20
    full = round(args.time_fs / args.timestep_fs)
    print("\n=== TEST OK ===")
    print(f"~{per_step:.2f} s/step including start-up (first steps are slower).")
    if device.type == "cuda":
        print(
            f"GPU memory peak: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
            f"of {torch.cuda.get_device_properties(device).total_memory / 2**30:.0f} GiB per batch of {len(rows)}"
        )
    print(f"Rough upper-bound estimate: {full * per_step / 3600:.1f} h per trajectory for {full} steps.")
    shutil.rmtree(bdir, ignore_errors=True)


if __name__ == "__main__":
    main()
