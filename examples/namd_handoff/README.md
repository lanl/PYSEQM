# Nonadiabatic dynamics with PYSEQM

Three steps, each a standalone script with its own Slurm template (in `templates/`):

| Step | Script | Template | Does |
|---|---|---|---|
| 1. Equilibrate | `langevin_easy.py` | `submit_langevin.sh` | Langevin dynamics (default 1 ps, 300 K) for each sampled geometry → geometry **+ velocities** |
| 2. Spectrum | `spectrum_easy.py` | `submit_spectrum.sh` | CIS excited states + absorption spectrum of those geometries → choose the laser wavelength |
| 3. Surface hopping | `namd_easy.py` | `submit_surface_hopping.sh` | start state from the laser wavelength → FSSH dynamics |

You run steps by **submitting the template as a job**. All settings (method, dispersion, time step, length, ...) are variables
at the top of the template. Only light things (checking progress, re-plotting the spectrum) are run directly.

## Organisation

The scripts live in **one tools folder** (this one) that you set up once and never write into. Each calculation gets **its own
folder**; every output, log and Slurm file lands there.

```
namd_handoff/              <- TOOLS (this folder)
my_molecule/               <- one calculation; submit all jobs from here
    configs.xyz            <- your sampled geometries (input)
    submit_langevin.sh  submit_spectrum.sh  submit_surface_hopping.sh   <- copies of the templates, edited for this calculation
    langevin/  spectrum/  sh1/                                          <- created by the jobs
```

**For every step:** copy the template into `my_molecule/`, edit the top (cluster lines + settings), then `sbatch` it from `my_molecule/`.
In each template set `TOOLS=` to the path of this folder and `PYTHON=` to the python where PYSEQM is installed.


## Step 1 — Langevin equilibration (`submit_langevin.sh`)

Input: `configs.xyz`, one multi-frame `.xyz` file with all sampled geometries (or a folder of `.xyz` files). Closed-shell molecules only.

1. *(optional)* find the best batch size for your GPU: set `BENCHMARK="1,4,8,16,32"`, submit, read the table in the `.out` file, then set `BENCHMARK=""`.
2. Set the settings and `sbatch submit_langevin.sh`. To use more GPUs at once submit it several times (or `sbatch --array=1-8 submit_langevin.sh`):
   all jobs share the work and each finished batch appears in `langevin/final/` straight away.
3. Progress: `python $TOOLS/langevin_easy.py --status --out langevin`.

| Setting | Default | Meaning |
|---|---|---|
| `METHOD` | AM1 | semiempirical method |
| `DISPERSION` | none | dispersion correction, e.g. `FS1` (AM1) or `D3` (OM2/OM3) |
| `TIME_PS` | 1 | length of each run (ps) |
| `TIMESTEP_FS` | 0.5 | time step (fs) |
| `TEMPERATURE_K` | 300 | temperature |
| `DAMP_FS` | 50 | Langevin friction time (fs); smaller = stronger thermostat |
| `BATCH_SIZE` | 16 | geometries propagated together on one GPU. One worker runs per GPU and each needs its own batch, so with few geometries use a smaller value (the job log says how many batches there are and warns about idle GPUs) |
| `EXTRA_ARGS` | – | other options of `langevin_easy.py --help`, e.g. `--md xlbomd` (default is KSA-XL-BOMD, kernel rank `--max-rank 2`) |

- If a job dies or times out: submit it again, unfinished batches resume from their last checkpoint. If one geometry's SCF fails, only that
  geometry is skipped (listed by `--status`).
- Measured on an A100-40GB, 180-atom molecule, AM1: batch 1: 201 ms/step/config; 16: 39; 32: 34 (13 GiB); 64: 34 (27 GiB).
  1000 configs × 2000 steps ≈ 19 GPU-hours in total.
- Output: `langevin/final/config_NNNNN.xyz` (`element x y z vx vy vz`, Å and Å/fs). `langevin/batches/*/md.N.h5` hold the
  trajectories (coordinates, velocities, temperature, energies every 10 fs): check the temperature looks right.

## Step 2 — Absorption spectrum (`submit_spectrum.sh`)

1. Set `XYZ_DIR=langevin/final`, `METHOD`/`DISPERSION` (same as the other steps) and `N_STATES` (default 30), then `sbatch submit_spectrum.sh`
   (about 1 s per geometry on a GPU).
2. Look at `spectrum/spectrum.png`: ensemble-averaged absorption vs wavelength (eV on the top axis). Pick the band you want to excite.
3. Try laser wavelengths **without recomputing** (light, run directly):
   ```bash
   python $TOOLS/spectrum_easy.py --out spectrum --plot-only --wavelength-nm 380 --fwhm-eV 0.2
   ```
   It marks the laser on the plot and prints which states it excites.

| Setting | Default | Meaning |
|---|---|---|
| `N_STATES` | 30 | number of excited states computed. The spectrum only reaches as far as these states; use plenty |
| `FWHM_EV` | 0.15 | broadening of the plotted spectrum (eV) |
| `WAVELENGTH_NM` | – | optional laser marker + state forecast |
| `PULSE_FWHM_FS` | 100 | pulse duration for the forecast |
| `MAX_GEOMS` | all | e.g. 200: random subset (faster) |

All excited states are saved in `spectrum/excited_states.csv`; step 3 reuses them so nothing is computed twice.

## Step 3 — Surface hopping (`submit_surface_hopping.sh`)

1. Set `TEST=1`, set the settings, `sbatch`. About a minute: checks everything and prints the time per step and GPU memory in the `.out` file.
2. Set `TEST=0`, use a new or the same `OUT`, and `sbatch` again for the real run. Progress: `python $TOOLS/namd_easy.py --status --out sh1`.

| Setting | Default | Meaning |
|---|---|---|
| `WAVELENGTH_NM` | 380 | laser wavelength; each trajectory's start state is drawn from the absorption there |
| `PULSE_FWHM_FS` | 100 | pulse duration (energy window). 0 = always the state nearest to the laser |
| `INITIAL_STATE` | – | alternative to the laser: start everything in this state (1 = S1) |
| `N_STATES` | 9 | states used in the dynamics (S1..S9 even if the spectrum has 30) |
| `EXCITED_STATES` | `spectrum/excited_states.csv` | from step 2; empty = computed here |
| `TIME_FS` / `TIMESTEP_FS` | 400 / 0.05 | length of each trajectory / time step |
| `BATCH_SIZE` | 1 | trajectories propagated together on one GPU (1–2 for ~200 atoms) |
| `METHOD`, `DISPERSION` | AM1, none | Hamiltonian / dispersion correction |
| `TEMPERATURE_K` | 300 | only used if the start geometries have no velocities |
| `OUT` | sh1 | results folder; use a **new** name whenever you change a setting |

- **If the laser would also excite states above `N_STATES`, the job stops with an error before running anything**: use more states or another wavelength.
- Total time ≈ (steps × s/step) × (trajectories) ÷ (GPUs). Default 400 fs = 8000 steps. Example (A100, 180 atoms): ~0.7 s/step, 17 GB → ~1.6 h per trajectory.
- If it stops (time limit, crash): submit the same job again. Finished trajectories are skipped, the others resume from their last checkpoint, failed ones are retried.
- Output in `sh1/`: `batches/batch_XXXX/namd.N.h5` (coordinates, state energies, active state, amplitudes every 0.2 fs), `manifest.csv`
  (geometry → start state, seed), `logs/`, `skipped_geometries.txt`. Atoms are reordered by decreasing atomic number in all outputs (PYSEQM requirement).

## Troubleshooting

- `out of memory`: smaller `BATCH_SIZE` or fewer `N_STATES`.
- "odd number of electrons": missing/extra atom, or a charged/radical species: not supported.
- Use the same `METHOD`/`DISPERSION` in all steps (a warning appears if they differ).
- Don't run two **spectrum** or **surface-hopping** jobs on the same `OUT` at once (Langevin jobs are meant to share one).
- Something failed? Look at the Slurm `.out` file and the files in `<OUT>/logs/`.
