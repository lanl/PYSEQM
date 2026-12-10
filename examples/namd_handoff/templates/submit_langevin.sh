#!/bin/bash
# STEP 1 - Langevin equilibration of all your starting geometries (-> geometry + velocities for surface hopping).
#
# How to use: copy this file into your calculation folder, edit the settings below, then submit from THAT folder:
#       cd my_molecule && sbatch submit_langevin.sh
# Everything the job writes goes into the folder you submit from. Submit it several times (or with --array=1-8) to use
# more GPUs at once: the jobs share the work. If a job dies or times out, just submit again: it resumes.
#
# ---- CLUSTER SETTINGS (edit for your cluster) -------------------------------
#SBATCH --job-name=langevin
#SBATCH --time=2:00:00
#SBATCH --partition=gpu_debug
#SBATCH --reservation=gpu_debug
##SBATCH --time=16:00:00
##SBATCH --partition=gpu
##SBATCH --qos=standard
#SBATCH --cpus-per-task=8
#SBATCH --output=langevin_%j.out
#SBATCH -A <YOUR_ACCOUNT>

TOOLS=..   # folder containing langevin_easy.py (shared; nothing is written there)
PYTHON=python                 # python of the environment where PYSEQM is installed

# ---- CALCULATION SETTINGS ---------------------------------------------------
XYZ=configs.xyz               # multi-frame .xyz file (or a folder of .xyz files) with all starting geometries
OUT=langevin                  # results folder (created in the folder you submit from)
METHOD=AM1                    # semiempirical method
DISPERSION=""                 # dispersion correction, e.g. FS1 (with AM1) or D3 (with OM2/OM3); empty = none
TIME_PS=1                     # length of each Langevin run (ps)
TIMESTEP_FS=0.5               # time step (fs)
TEMPERATURE_K=300             # temperature (K)
DAMP_FS=50                    # Langevin friction time (fs); smaller = stronger coupling to the thermostat
BATCH_SIZE=16                 # geometries propagated together on one GPU (16 is good for ~200 atoms on a 40 GB GPU)
BENCHMARK=""                  # to find the best BATCH_SIZE: set e.g. "1,4,8,16,32" and submit; it only times a few steps
EXTRA_ARGS=""                 # any other option of langevin_easy.py (see its --help)
# -----------------------------------------------------------------------------

set -eu
cd "$SLURM_SUBMIT_DIR"
ARGS="--xyz $XYZ --out $OUT --method $METHOD --time-ps $TIME_PS --timestep-fs $TIMESTEP_FS"
ARGS="$ARGS --temperature-K $TEMPERATURE_K --damp-fs $DAMP_FS --batch-size $BATCH_SIZE"
[ -n "$DISPERSION" ] && ARGS="$ARGS --dispersion $DISPERSION"
[ -n "$BENCHMARK" ] && ARGS="$ARGS --benchmark $BENCHMARK"
$PYTHON "$TOOLS/langevin_easy.py" $ARGS $EXTRA_ARGS
