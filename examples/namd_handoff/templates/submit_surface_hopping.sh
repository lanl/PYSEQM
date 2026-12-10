#!/bin/bash
# STEP 3 - Surface-hopping (FSSH) dynamics, starting from the Langevin geometries + velocities.
#
# How to use: copy this file into your calculation folder, edit the settings, submit from THAT folder:
#       cd my_molecule && sbatch submit_surface_hopping.sh
# RECOMMENDED: first submit with TEST=1 (about a minute): it checks everything and reports the time per step and GPU
# memory. Then set TEST=0 and submit the real run. If a job dies or times out, just submit again: it resumes.
#
# ---- CLUSTER SETTINGS (edit for your cluster) -------------------------------
#SBATCH --job-name=namd
#SBATCH --time=2:00:00
#SBATCH --partition=gpu_debug
#SBATCH --reservation=gpu_debug
##SBATCH --time=16:00:00
##SBATCH --partition=gpu
##SBATCH --qos=standard
#SBATCH --cpus-per-task=16
#SBATCH --output=namd_%j.out
#SBATCH -A <YOUR_ACCOUNT>

TOOLS=..   # folder containing namd_easy.py (shared; nothing is written there)
PYTHON=python                 # python of the environment where PYSEQM is installed

# ---- CALCULATION SETTINGS ---------------------------------------------------
XYZ_DIR=langevin/final        # starting geometries + velocities (from step 1)
OUT=sh1                       # results folder; use a NEW name when you change any setting below
TEST=0                        # 1 = quick check only (1 geometry, 20 steps), 0 = real run
METHOD=AM1                    # use the same method / dispersion as in the other steps
DISPERSION=""                 # e.g. FS1; empty = none
WAVELENGTH_NM=380             # laser wavelength (nm); start states are drawn from the absorption spectrum there
PULSE_FWHM_FS=100             # laser pulse duration (fs); 0 = always the state closest to the laser energy
INITIAL_STATE=""              # alternative to the laser: start everything in this state (1 = S1). If set, WAVELENGTH_NM is ignored
N_STATES=9                    # number of excited states used in the dynamics (laser must not excite states above this)
EXCITED_STATES=spectrum/excited_states.csv   # saved by step 2 (saves recomputing); empty = compute here
TIME_FS=400                   # length of each trajectory (fs)
TIMESTEP_FS=0.05              # time step (fs)
BATCH_SIZE=1                  # trajectories propagated together on one GPU (1-2 for ~200 atoms)
TEMPERATURE_K=300             # only used if the starting .xyz files have no velocities
EXTRA_ARGS=""                 # any other option of namd_easy.py (see its --help)
# -----------------------------------------------------------------------------

set -eu
cd "$SLURM_SUBMIT_DIR"
ARGS="--xyz-dir $XYZ_DIR --out $OUT --method $METHOD --n-states $N_STATES --time-fs $TIME_FS"
ARGS="$ARGS --timestep-fs $TIMESTEP_FS --batch-size $BATCH_SIZE --temperature-K $TEMPERATURE_K --pulse-fwhm-fs $PULSE_FWHM_FS"
if [ -n "$INITIAL_STATE" ]; then ARGS="$ARGS --initial-state $INITIAL_STATE"; else ARGS="$ARGS --wavelength-nm $WAVELENGTH_NM"; fi
[ -n "$DISPERSION" ] && ARGS="$ARGS --dispersion $DISPERSION"
[ -n "$EXCITED_STATES" ] && ARGS="$ARGS --excited-states $EXCITED_STATES"
[ "$TEST" = "1" ] && ARGS="$ARGS --test"
$PYTHON "$TOOLS/namd_easy.py" $ARGS $EXTRA_ARGS
