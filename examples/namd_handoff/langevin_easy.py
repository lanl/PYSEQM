#!/usr/bin/env python3
"""Langevin (KSA-XL-BOMD) ground-state dynamics for many starting geometries -> initial conditions for surface hopping.

Takes a multi-frame XYZ file (or a folder of .xyz files), runs e.g. 1 ps of 300 K Langevin dynamics on every
geometry, and writes the LAST frame of each one (coordinates + velocities) to  <out>/final/config_NNNNN.xyz.
Those files can be given directly to namd_easy.py (--xyz-dir <out>/final).

    python langevin_easy.py --benchmark 1,2,4,8,16 --xyz configs.xyz     # which --batch-size is fastest on this GPU?
    python langevin_easy.py --xyz configs.xyz --out langevin
    python langevin_easy.py --status --out langevin

Several copies (e.g. several Slurm jobs) can work on the same --out folder at the same time; every finished batch
immediately produces its final/ files. Stop and re-run any time: finished batches are skipped, unfinished ones resume.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

# ======================================================================== helpers
# (copied into every script on purpose: each script is standalone and imports nothing from the others)

ELEMENTS = {
    s: i + 1
    for i, s in enumerate(
        "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
        "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe".split()
    )
}


SYMBOLS = {v: k for k, v in ELEMENTS.items()}


VALENCE = {1: 1, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 14: 4, 15: 5, 16: 6, 17: 7, 35: 7, 53: 7}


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


STALE_SECONDS = 600  # a batch whose heartbeat is older than this is considered abandoned and is taken over


# --------------------------------------------------------------------------- input / output
def read_frames(path: Path):
    """Yield (species, coords) for every frame of a (multi-frame) XYZ file. Atoms are sorted by decreasing Z."""
    lines = path.read_text(errors="ignore").splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        nat = int(lines[i].split()[0])
        rows = [ln.split() for ln in lines[i + 2 : i + 2 + nat]]
        if len(rows) != nat or any(len(r) < 4 for r in rows):
            raise ValueError(f"{path}: frame starting at line {i + 1} is truncated or malformed.")
        try:
            sp = np.array([int(r[0]) if r[0].isdigit() else ELEMENTS[r[0].capitalize()] for r in rows])
        except KeyError as exc:
            raise ValueError(f"{path}: unknown element {exc}") from None
        xyz = np.array([[float(x) for x in r[1:4]] for r in rows])
        order = np.argsort(-sp, kind="stable")
        yield sp[order], xyz[order]
        i += 2 + nat


def load_configs(source: Path):
    files = [source] if source.is_file() else sorted(source.glob("*.xyz"))
    if not files:
        sys.exit(f"ERROR: no .xyz files found at {source}")
    configs = [fr for f in files for fr in read_frames(f)]
    for k, (sp, _) in enumerate(configs):
        if all(int(z) in VALENCE for z in sp) and sum(VALENCE[int(z)] for z in sp) % 2:
            sys.exit(f"ERROR: configuration #{k} has an odd number of electrons (open shell); not supported.")
    return configs


def write_final_xyz(path: Path, species, coords, vel, comment):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as fh:
        fh.write(f"{len(species)}\n{comment}\n")
        for z, x, v in zip(species, coords, vel):
            fh.write(
                f"{SYMBOLS[int(z)]} {x[0]:.10f} {x[1]:.10f} {x[2]:.10f} {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}\n"
            )
    tmp.replace(path)  # atomic: a half-written file never appears in final/


# --------------------------------------------------------------------------- settings
def make_settings(args, configs):
    params = {
        "method": args.method,
        "elements": [0] + sorted({int(z) for sp, _ in configs for z in sp}),
        "scf_eps": args.scf_eps,
        "scf_converger": [2],
    }
    if args.dispersion:
        params["dispersion"] = args.dispersion
    every = args.save_every
    steps = int(
        -(-round(args.time_ps * 1000.0 / args.timestep_fs) // every) * every
    )  # round up to multiple of save-every
    return {
        "seqm_parameters": params,
        "steps": steps,
        "timestep_fs": args.timestep_fs,
        "temperature_K": args.temperature_K,
        "damp_fs": args.damp_fs,
        "save_every": every,
        "checkpoint_every": args.checkpoint_every,
        "md": args.md,
        "xl_bomd_params": xl_params(args),
        "n_configs": len(configs),
    }


def xl_params(args):
    p = {"k": 6}
    if args.md == "ksaxlbomd":  # Krylov-subspace approximation of the XL-BOMD kernel
        p.update(max_rank=args.max_rank, err_threshold=args.ksa_err, T_el=args.T_el)
    return p


def make_batches(configs, batch_size):
    """Group config indices (same atom count) into batches. Deterministic, so every job sees the same plan."""
    by_n: dict[int, list[int]] = {}
    for i, (sp, _) in enumerate(configs):
        by_n.setdefault(len(sp), []).append(i)
    batches = []
    for n in sorted(by_n):
        idx = by_n[n]
        batches += [idx[k : k + batch_size] for k in range(0, len(idx), batch_size)]
    return batches


# --------------------------------------------------------------------------- running
def run_group(species_list, coords_list, settings, device, bdir: Path, steps=None):
    """Run Langevin XL-BOMD for a group of same-size configurations. Returns (coords, velocities) of the last frame
    read back from the HDF5 files (so a resumed run gives the same answer as an uninterrupted one)."""
    import h5py
    import torch

    from seqm.api import Constants, Molecule
    from seqm.MolecularDynamics import KSA_XL_BOMD, XL_BOMD, Molecular_Dynamics_Basic

    steps = steps or settings["steps"]
    bdir.mkdir(parents=True, exist_ok=True)
    ckpt = bdir / "md.restart.pt"
    nmol = len(species_list)
    if ckpt.exists():
        print(f"  resuming {bdir.name} from checkpoint", flush=True)
        repair_h5_for_resume(bdir, ckpt)
        Molecular_Dynamics_Basic.run_from_checkpoint(str(ckpt), device=device)
    else:
        for stale in bdir.glob("*.h5"):  # leftovers of a run that stopped before its first checkpoint
            stale.unlink()
        params = dict(settings["seqm_parameters"])
        species = torch.as_tensor(np.stack(species_list), dtype=torch.long, device=device)
        coords = torch.as_tensor(np.stack(coords_list), dtype=torch.float64, device=device)
        mol = Molecule(Constants().to(device), params, coords, species).to(device)
        every = settings["save_every"]
        output = {
            "molid": list(range(nmol)),
            "prefix": str(bdir / "md"),
            "print every": max(1, steps // 10),
            "checkpoint every": settings["checkpoint_every"],
            "xyz": 0,
            "h5": {"data": every, "coordinates": every, "velocities": every},
        }
        md_cls = KSA_XL_BOMD if settings["md"] == "ksaxlbomd" else XL_BOMD
        md = md_cls(
            xl_bomd_params=settings["xl_bomd_params"],
            damp=settings["damp_fs"],
            Temp=settings["temperature_K"],
            seqm_parameters=params,
            timestep=settings["timestep_fs"],
            output=output,
        ).to(device)
        torch.manual_seed(int(time.time() * 1000) % 2**31 + os.getpid())
        md.run(mol, steps, remove_com=("angular", 1), reuse_P=True)

    out = []
    for m in range(nmol):
        with h5py.File(bdir / f"md.{m}.h5", "r") as h5:
            frames = []
            for name in ("coordinates", "velocities"):
                n = int(h5[name].attrs["n_written"])
                if int(h5[name]["steps"][n - 1]) != steps:
                    raise RuntimeError(
                        f"{bdir}/md.{m}.h5 ({name}) ends at step {int(h5[name]['steps'][n - 1])}, expected {steps}."
                    )
                frames.append(h5[name]["values"][n - 1])
            out.append(tuple(frames))
    return out


class Heartbeat:
    """Touch a claim directory regularly so other jobs can tell it is alive."""

    def __init__(self, path: Path):
        self.path, self._stop = path, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(30):
            with contextlib.suppress(OSError):
                os.utime(self.path)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()


def owner_is_dead(d: Path) -> bool:
    """True if the process/job that holds claim `d` is provably gone (so we need not wait for the heartbeat to expire)."""
    try:
        info = dict(kv.split("=", 1) for kv in (d / "owner.txt").read_text().split())
    except (OSError, ValueError):
        return False
    if (
        info.get("host") == os.uname().nodename and info.get("pid", "").isdigit()
    ):  # same machine: is the process alive?
        try:
            os.kill(int(info["pid"]), 0)
            return False
        except ProcessLookupError:
            return True
        except OSError:
            return False
    job = info.get("job", "")
    if job:  # other machine: dead if its Slurm job is no longer queued/running
        try:
            r = subprocess.run(
                ["squeue", "-h", "-j", job, "-t", "PD,R,CG,S"], capture_output=True, text=True, timeout=20
            )
            return r.returncode == 0 and not r.stdout.strip()
        except Exception:
            return False
    return False


def claim(claims: Path, bid: str):
    d = claims / f"batch_{bid}"
    if d.exists() and (time.time() - d.stat().st_mtime > STALE_SECONDS or owner_is_dead(d)):
        try:
            d.rename(claims / f"batch_{bid}.stale.{os.getpid()}")
            shutil.rmtree(claims / f"batch_{bid}.stale.{os.getpid()}", ignore_errors=True)
        except OSError:
            pass
    try:
        d.mkdir()
    except FileExistsError:
        return None
    (d / "owner.txt").write_text(
        f"host={os.uname().nodename} pid={os.getpid()} job={os.environ.get('SLURM_JOB_ID', '')}\n"
    )
    return d


def retry_singly(out, idx, configs, settings, device, bdir):
    """A batch failed: run its configurations one at a time, so only the really bad ones are skipped."""
    import torch

    for i in idx:
        if (out / "final" / f"config_{i:05d}.xyz").exists():
            continue
        try:
            res = run_group([configs[i][0]], [configs[i][1]], settings, device, bdir / f"single_{i:05d}")
            finish_group(out, [i], configs, res, settings)
            print(f"  config {i}: ok when run alone", flush=True)
        except Exception:
            (bdir / f"FAILED_config_{i:05d}").write_text(traceback.format_exc())
            print(f"  config {i}: FAILED even alone (skipped)", flush=True)
            torch.cuda.empty_cache()
    (bdir / "DONE").write_text("done after single-config retries; see FAILED_config_* for skipped ones\n")
    (bdir / "FAILED").unlink(missing_ok=True)


def worker(args):
    out = Path(args.out).resolve()
    settings = json.loads((out / "settings.json").read_text())
    configs = load_configs(Path(args.xyz))
    batches = make_batches(configs, settings["batch_size"])
    torch, device = setup_torch(args.device)
    torch.set_num_threads(int(os.environ.get("PYSEQM_NAMD_THREADS", "8")))
    (out / "claims").mkdir(exist_ok=True)
    (out / "final").mkdir(exist_ok=True)

    for b, idx in enumerate(batches):
        bid = f"{b:05d}"
        bdir = out / "batches" / f"batch_{bid}"
        if (bdir / "DONE").exists():
            continue
        cdir = claim(out / "claims", bid)
        if cdir is None:
            continue
        print(
            f"[batch {bid}] configs {idx[0]}..{idx[-1]} ({len(idx)} configs, {len(configs[idx[0]][0])} atoms) on {device}",
            flush=True,
        )
        t0 = time.time()
        with Heartbeat(cdir):
            try:
                results = run_group(
                    [configs[i][0] for i in idx], [configs[i][1] for i in idx], settings, device, bdir
                )
                finish_group(out, idx, configs, results, settings)
                (bdir / "DONE").write_text("ok\n")
                print(f"[batch {bid}] done in {(time.time() - t0) / 60:.1f} min", flush=True)
            except Exception:
                err = traceback.format_exc()
                (bdir / "FAILED").write_text(err)
                print(f"[batch {bid}] FAILED: {err.strip().splitlines()[-1]}", flush=True)
                torch.cuda.empty_cache()
                if len(idx) > 1:  # one bad configuration should not cost the whole batch
                    retry_singly(out, idx, configs, settings, device, bdir)
        shutil.rmtree(cdir, ignore_errors=True)


def finish_group(out, idx, configs, results, settings):
    for i, (x, v) in zip(idx, results):
        sp = configs[i][0]
        write_final_xyz(
            out / "final" / f"config_{i:05d}.xyz",
            sp,
            x,
            v,
            f"config={i} {settings['steps'] * settings['timestep_fs'] / 1000:g} ps Langevin {settings['temperature_K']:g} K; columns=symbol x y z vx vy vz (A, A/fs)",
        )


# --------------------------------------------------------------------------- driver


def status(out: Path):
    sfile = out / "settings.json"
    if not sfile.exists():
        print("No run found there yet.")
        return
    n = json.loads(sfile.read_text())["n_configs"]
    done = len(list((out / "final").glob("config_*.xyz")))
    failed = sorted(p.name for p in (out / "batches").glob("batch_*/FAILED_config_*"))
    running = len(list((out / "claims").glob("batch_*")))
    print(f"Configurations finished: {done}/{n}   (batches currently claimed: {running})")
    for f in failed:
        print(f"  skipped (failed even alone): {f}")
    print(f"Final geometries + velocities: {out / 'final'}")


def launch_workers(args, out: Path):
    ids = [int(g) for g in args.gpus.split(",")] if args.gpus else list(range(gpu_count()))
    if not ids:
        print("WARNING: no GPU found; running on CPU (very slow).")
        ids = [None]
    (out / "logs").mkdir(exist_ok=True)
    tag = os.environ.get("SLURM_JOB_ID", "local")
    procs = []
    for g in ids:
        env = dict(os.environ)
        if g is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(g)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--out",
            str(out),
            "--xyz",
            str(Path(args.xyz).resolve()),
            "--device",
            "cuda:0" if g is not None else "cpu",
        ]
        log = (out / "logs" / f"{tag}_gpu{g}.log").open("a")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"  worker on GPU {g}  (log: {out / 'logs' / f'{tag}_gpu{g}.log'})", flush=True)
    for p in procs:
        p.wait()


def benchmark(args, configs):
    """Time a few steps for several batch sizes so you can pick the best --batch-size for this GPU."""

    torch, device = setup_torch("cuda:0" if gpu_count() else "cpu")
    sizes = [int(s) for s in args.benchmark.split(",")]
    sp0, xyz0 = configs[0]
    settings = make_settings(args, configs)
    full_steps = settings["steps"]
    settings.update(steps=args.bench_steps, checkpoint_every=0, save_every=args.bench_steps)
    print(
        f"Benchmark: {len(sp0)} atoms, {args.method}{'+' + args.dispersion if args.dispersion else ''}, "
        f"{args.bench_steps} steps per size (first steps include start-up)\n"
    )
    print(f"{'batch':>6} {'s/step':>8} {'ms/step/config':>15} {'GPU mem GiB':>12}")
    best = None
    tmp = Path(args.out).resolve() / "_benchmark"
    for B in sizes:
        shutil.rmtree(tmp, ignore_errors=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                run_group([sp0] * B, [xyz0] * B, settings, device, tmp, steps=args.bench_steps)
            dt = (time.time() - t0) / args.bench_steps
        except Exception as exc:
            print(f"{B:>6}   failed: {str(exc).splitlines()[0][:70] if str(exc) else type(exc).__name__}")
            torch.cuda.empty_cache()
            break
        mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        print(f"{B:>6} {dt:>8.3f} {1000 * dt / B:>15.1f} {mem:>12.1f}", flush=True)
        if best is None or dt / B < best[1]:
            best = (B, dt / B)
        torch.cuda.empty_cache()
    shutil.rmtree(tmp, ignore_errors=True)
    if best:
        print(
            f"\nBest throughput: batch size {best[0]}  (~{best[1] * full_steps / 60:.1f} GPU-minutes per configuration "
            f"for the full {full_steps} steps, i.e. ~{best[1] * full_steps * len(configs) / 3600:.1f} GPU-hours for all {len(configs)} configurations)"
        )


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out", required=True, help="Output folder (created if needed). Several jobs may share it."
    )
    ap.add_argument(
        "--xyz", help="Multi-frame .xyz file with all starting configurations, or a folder of .xyz files."
    )
    g = ap.add_argument_group("dynamics")
    g.add_argument("--time-ps", type=float, default=1.0, help="Length per configuration (default 1 ps).")
    g.add_argument("--timestep-fs", type=float, default=0.5, help="Time step (default 0.5 fs).")
    g.add_argument("--temperature-K", type=float, default=300.0)
    g.add_argument("--damp-fs", type=float, default=50.0, help="Langevin friction time (default 50 fs).")
    g.add_argument("--method", default="AM1", help="Semiempirical method (default AM1).")
    g.add_argument(
        "--dispersion", default=None, help="Dispersion correction, e.g. FS1 (AM1) or D3 (OM2/OM3)."
    )
    g.add_argument("--scf-eps", type=float, default=1e-8)
    g.add_argument(
        "--md",
        choices=["ksaxlbomd", "xlbomd"],
        default="ksaxlbomd",
        help="Integrator (default: KSA-XL-BOMD).",
    )
    g.add_argument("--max-rank", type=int, default=2, help="KSA kernel rank (default 2).")
    g.add_argument("--ksa-err", type=float, default=1e-8, help="KSA error threshold (default 1e-8).")
    g.add_argument(
        "--T-el", type=float, default=1500.0, help="KSA electronic temperature in K (default 1500)."
    )
    g.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Configurations propagated together on one GPU (default 16; see --benchmark).",
    )
    g.add_argument(
        "--save-every", type=int, default=20, help="Write the trajectory every N steps (default 20 = 10 fs)."
    )
    g.add_argument("--checkpoint-every", type=int, default=500, help="Checkpoint every N steps for restart.")
    g = ap.add_argument_group("hardware / mode")
    g.add_argument("--gpus", help="Comma-separated GPU ids (default: all visible).")
    g.add_argument(
        "--benchmark", metavar="SIZES", help="Comma-separated batch sizes to time, e.g. 1,2,4,8,16."
    )
    g.add_argument("--bench-steps", type=int, default=20)
    g.add_argument("--status", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--device", default="cuda:0", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not (args.status or args.worker or args.xyz):
        ap.error("--xyz is required")
    return args


def prepare_run(args, configs, out: Path):
    """Write settings.json (or check it matches an existing run). Returns the settings."""
    settings = make_settings(args, configs)
    settings["batch_size"] = args.batch_size
    sfile = out / "settings.json"
    if not sfile.exists() or json.loads(sfile.read_text()) != settings:
        if sfile.exists():
            if (out / "batches").exists():  # work has started: the plan cannot change under running jobs
                sys.exit(
                    f"ERROR: {out} already holds a run with different settings (or a different input file).\n"
                    "Use a new --out folder, or delete this one, to start a different calculation."
                )
            print("Nothing has started in this folder yet, so the settings are replaced by the new ones.")
        sfile.write_text(
            json.dumps(settings, indent=2) + "\n"
        )  # (never rewritten when unchanged: other jobs read it)
    (out / "final").mkdir(exist_ok=True)
    (out / "final" / "langevin_settings.json").write_text(
        json.dumps(
            {"method": args.method, "dispersion": args.dispersion, "temperature_K": args.temperature_K},
            indent=2,
        )
        + "\n"
    )
    return settings


def main():
    args = parse_args()
    out = Path(args.out).resolve()
    if args.status:
        return status(out)
    if args.worker:
        return worker(args)
    configs = load_configs(Path(args.xyz))
    out.mkdir(parents=True, exist_ok=True)
    if args.benchmark:
        return benchmark(args, configs)

    settings = prepare_run(args, configs, out)
    n_gpu = len(args.gpus.split(",")) if args.gpus else gpu_count()
    n_batches = len(make_batches(configs, settings["batch_size"]))
    print(
        f"{len(configs)} configurations ({'/'.join(str(n) for n in sorted({len(sp) for sp, _ in configs}))} atoms); "
        f"{settings['steps']} steps x {args.timestep_fs} fs = {settings['steps'] * args.timestep_fs / 1000:g} ps, "
        f"{args.temperature_K:g} K, {args.method}{'+' + args.dispersion if args.dispersion else ''}"
    )
    print(f"Batch size {settings['batch_size']} -> {n_batches} batch(es); GPUs visible to this job: {n_gpu}.")
    if n_batches < n_gpu:
        print(
            f"NOTE: only {n_batches} batch(es) for {n_gpu} GPUs, so {n_gpu - n_batches} GPU(s) will stay idle. "
            "A smaller --batch-size uses them all."
        )
    launch_workers(args, out)
    status(out)
    return None


if __name__ == "__main__":
    main()
