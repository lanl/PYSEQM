#!/usr/bin/env python3
"""Absorption spectrum from CIS excited states of many geometries -> choose the laser wavelength for surface hopping.

Run it on the geometries from the Langevin step (they are the thermal ensemble you will start dynamics from):

    python spectrum_easy.py --xyz-dir langevin/final --out spectrum                       # compute + plot
    python spectrum_easy.py --out spectrum --plot-only --fwhm-eV 0.2 --wavelength-nm 380  # re-plot, no recomputation

It writes   spectrum/spectrum.png          the plot (ensemble-averaged absorption vs wavelength, eV on top)
            spectrum/spectrum.csv          the same curve as numbers
            spectrum/excited_states.csv    energies + oscillator strengths of every geometry (reusable, see below)

and prints, for the --wavelength-nm you give, which excited states a laser pulse would populate. When you are happy:

    python namd_easy.py --xyz-dir langevin/final --wavelength-nm 380 --excited-states spectrum/excited_states.csv --out sh1

so the excited states are not computed a second time.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import random
import sys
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


HC = HC_EV_NM
INK, INK2, BLUE, GRID = "#191919", "#666666", "#257de0", "#e6e6e6"  # text, secondary text, series 1, gridline


def load_table(csv_path: Path, n_states: int | None = None):
    table: dict[str, list] = {}
    with csv_path.open() as fh:
        for r in csv.DictReader(fh):
            if n_states is None or int(r["state"]) <= n_states:
                table.setdefault(r["file"], []).append(
                    (int(r["state"]), float(r["energy_eV"]), float(r["oscillator_strength"]))
                )
    if not table:
        sys.exit(f"ERROR: {csv_path} is empty.")
    return table


def broaden(table, fwhm_ev, e_lo, e_hi, npts=2000):
    """Ensemble-average stick spectrum: every state of every geometry becomes a Gaussian of height f."""
    sigma = fwhm_ev / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    E = np.linspace(e_lo, e_hi, npts)
    y = np.zeros_like(E)
    for rows in table.values():
        for _, e, f in rows:
            y += f * np.exp(-0.5 * ((E - e) / sigma) ** 2)
    y /= len(table)
    return E, y


def summarize(table, n_states):
    print(f"\n{len(table)} geometries. Mean excitation energy and oscillator strength per state:")
    print(f"  {'state':>5} {'E (eV)':>9} {'+/-':>6} {'lambda (nm)':>12} {'f':>8}")
    for s in range(1, n_states + 1):
        e = np.array([r[1] for rows in table.values() for r in rows if r[0] == s])
        f = np.array([r[2] for rows in table.values() for r in rows if r[0] == s])
        if len(e):
            print(f"  S{s:<4} {e.mean():>9.3f} {e.std():>6.3f} {HC / e.mean():>12.0f} {f.mean():>8.3f}")


def population_forecast(table, wavelength_nm, pulse_fwhm_fs):
    """Expected fraction of trajectories starting in each state (same rule namd_easy.py uses)."""
    acc: dict[int, float] = {}
    for rows in table.values():
        w = state_weights(rows, wavelength_nm, pulse_fwhm_fs)
        for (s, _, _), wi in zip(rows, w):
            acc[s] = acc.get(s, 0.0) + wi
    n = len(table)
    top_state = max(acc)
    e_top = np.mean([r[1] for rows in table.values() for r in rows if r[0] == top_state])
    if HC / wavelength_nm > e_top:
        print(
            f"\nWARNING: {wavelength_nm:g} nm ({HC / wavelength_nm:.2f} eV) is above the highest computed state "
            f"(S{top_state}, ~{HC / e_top:.0f} nm). Almost everything would land in S{top_state}. "
            f"Re-run with a larger --n-states, or pick a longer wavelength."
        )
    print(f"\nA {wavelength_nm:g} nm ({HC / wavelength_nm:.3f} eV), {pulse_fwhm_fs:g} fs pulse would excite:")
    for s in sorted(acc):
        if acc[s] / n >= 0.005:
            print(f"  S{s}: {100 * acc[s] / n:5.1f} %")


def plot(E, y, args, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.edgecolor": "#b3b3b3",
        }
    )
    lam = HC / E
    y = y / y.max()
    keep = (lam >= args.min_nm) & (lam <= args.max_nm)
    lam, yk = lam[keep], y[keep]
    lo, hi = lam[yk > 0.01].min(), lam[yk > 0.01].max()
    if args.wavelength_nm:
        lo, hi = min(lo, args.wavelength_nm), max(hi, args.wavelength_nm)
    pad = 0.08 * (hi - lo)
    xlo, xhi = max(lo - pad, lam.min()), min(hi + pad, lam.max())

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(lam, yk, color=BLUE, lw=2, solid_capstyle="round")
    ax.fill_between(lam, yk, color=BLUE, alpha=0.08, lw=0)

    ipk = int(np.argmax(yk))
    ax.plot([lam[ipk]], [yk[ipk]], "o", ms=8, color=BLUE, mec="white", mew=2)
    ax.annotate(
        f"max: {lam[ipk]:.0f} nm ({HC / lam[ipk]:.2f} eV)",
        (lam[ipk], yk[ipk]),
        xytext=(10, 4),
        textcoords="offset points",
        color=INK,
        fontsize=10,
    )

    if args.wavelength_nm:
        e0 = HC / args.wavelength_nm
        if args.pulse_fwhm_fs > 0:
            T = args.pulse_fwhm_fs / (2.0 * math.sqrt(2.0 * math.log(2.0)))
            fwhm_e = 2.0 * math.sqrt(2.0 * math.log(2.0)) * HBAR_EV_FS / (math.sqrt(2.0) * T)
            ax.axvspan(HC / (e0 + fwhm_e / 2), HC / (e0 - fwhm_e / 2), color=INK2, alpha=0.12, lw=0)
        ax.axvline(args.wavelength_nm, ymax=0.9 / 1.2, color=INK2, lw=1.2, ls=(0, (4, 3)))
        ax.annotate(
            f"laser {args.wavelength_nm:g} nm",
            (args.wavelength_nm, 1.13),
            ha="center",
            va="bottom",
            color=INK2,
            fontsize=10,
        )

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Absorption (normalized)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("right",):
        ax.spines[side].set_visible(False)
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    e_ticks = [
        e for e in np.arange(0.5, 8.01, 0.25 if (HC / xlo - HC / xhi) < 2.5 else 0.5) if xlo <= HC / e <= xhi
    ]
    while len(e_ticks) > 7:
        e_ticks = e_ticks[::2]
    top.set_xticks([HC / e for e in e_ticks])
    top.set_xticklabels([f"{e:g}" for e in e_ticks])
    top.set_xlabel("Energy (eV)")
    top.tick_params(colors=INK2)
    for sp in ("top", "right"):
        top.spines[sp].set_visible(sp == "top")
    top.spines["top"].set_color("#b3b3b3")
    fig.tight_layout()
    fig.savefig(out / "spectrum.png", dpi=200)
    plt.close(fig)

    with (out / "spectrum.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["wavelength_nm", "energy_eV", "absorption_normalized"])
        w.writerows(zip(lam, HC / lam, yk))
    return lam[ipk]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Output folder.")
    ap.add_argument(
        "--xyz-dir", help="Folder of .xyz geometries (e.g. langevin/final). Not needed with --plot-only."
    )
    ap.add_argument(
        "--plot-only",
        action="store_true",
        help="Re-plot from <out>/excited_states.csv without computing anything.",
    )
    g = ap.add_argument_group("excited states (must match what you will use for the dynamics)")
    g.add_argument(
        "--n-states",
        type=int,
        default=None,
        help="Number of CIS states to compute (default 9). With --plot-only: how many of the saved states to show (default: all).",
    )
    g.add_argument("--method", default="AM1")
    g.add_argument("--dispersion", default=None)
    g.add_argument(
        "--max-geoms",
        type=int,
        default=None,
        help="Use only a random subset (a few hundred is plenty for a spectrum).",
    )
    g.add_argument("--seed", type=int, default=1)
    g = ap.add_argument_group("plot")
    g.add_argument(
        "--fwhm-eV",
        type=float,
        default=0.15,
        help="Gaussian broadening, full width at half max (default 0.15 eV).",
    )
    g.add_argument(
        "--wavelength-nm",
        type=float,
        help="Mark a candidate laser wavelength and forecast which states it excites.",
    )
    g.add_argument(
        "--pulse-fwhm-fs", type=float, default=100.0, help="Pulse duration for the forecast (default 100 fs)."
    )
    g.add_argument("--min-nm", type=float, default=200.0)
    g.add_argument("--max-nm", type=float, default=1200.0)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    wanted = None
    if not args.plot_only:
        args.n_states = args.n_states or 9
        if not args.xyz_dir:
            ap.error("--xyz-dir is required (or use --plot-only)")
        files = find_xyz(Path(args.xyz_dir))
        if args.max_geoms and args.max_geoms < len(files):
            files = sorted(random.Random(args.seed).sample(files, args.max_geoms))
        check_geometries(files)
        warn_if_langevin_mismatch(Path(args.xyz_dir), args)
        args.elements = [0] + sorted({int(z) for f in files for z in read_xyz(f)[0]})
        print(
            f"{len(files)} geometries, {args.method}{'+' + args.dispersion if args.dispersion else ''}, {args.n_states} CIS states"
        )
        compute_excited_states(files, args, out)
        wanted = {f.name for f in files}

    csv_path = out / "excited_states.csv"
    if not csv_path.exists():
        sys.exit(f"ERROR: {csv_path} not found; run without --plot-only first.")
    if (
        args.n_states is None and (out / "excited_states.json").exists()
    ):  # --plot-only: use what was requested at compute time
        args.n_states = json.loads((out / "excited_states.json").read_text())["n_states"]
    table = load_table(csv_path, args.n_states)
    n_computed = max(r[0] for rows in table.values() for r in rows)
    if wanted is not None:  # the csv may also hold geometries from an earlier, larger run
        table = {k: v for k, v in table.items() if k in wanted}

    all_e = [e for rows in table.values() for _, e, _ in rows]
    pad = 4 * args.fwhm_eV
    E, y = broaden(table, args.fwhm_eV, max(min(all_e) - pad, 0.3), max(all_e) + pad)
    peak = plot(E, y, args, out)
    summarize(table, max(r[0] for rows in table.values() for r in rows))
    if args.wavelength_nm:
        population_forecast(table, args.wavelength_nm, args.pulse_fwhm_fs)
    print(f"\nStrongest absorption at {peak:.0f} nm ({HC / peak:.2f} eV).")
    print(f"Plot: {out / 'spectrum.png'}")
    print(
        f"Note: with {n_computed} states the spectrum only extends up to ~{HC / max(all_e):.0f} nm on the blue side; "
        "raise --n-states to see higher-energy bands."
    )


if __name__ == "__main__":
    main()
