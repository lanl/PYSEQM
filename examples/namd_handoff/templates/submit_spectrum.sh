#!/bin/bash
# STEP 2 - Absorption spectrum of the Langevin geometries; use it to choose the laser wavelength.
#
# How to use: copy this file into your calculation folder, edit the settings, submit from THAT folder:
#       cd my_molecule && sbatch submit_spectrum.sh
# First submission computes the excited states of every geometry (~1 s each on a GPU) and plots the spectrum.
# Results: spectrum/spectrum.png, spectrum/spectrum.csv, spectrum/excited_states.csv.
# To try other laser wavelengths / broadening afterwards WITHOUT recomputing, run this (takes seconds, no job needed):
#       python $TOOLS/spectrum_easy.py --out spectrum --plot-only --wavelength-nm 380 --fwhm-eV 0.2
# If a job dies or times out, just submit again: it resumes.
#
# ---- CLUSTER SETTINGS (edit for your cluster) -------------------------------
#SBATCH --job-name=spectrum
#SBATCH --time=2:00:00
#SBATCH --partition=gpu_debug
#SBATCH --reservation=gpu_debug
##SBATCH --time=16:00:00
##SBATCH --partition=gpu
##SBATCH --qos=standard
#SBATCH --cpus-per-task=8
#SBATCH --output=spectrum_%j.out
#SBATCH -A <YOUR_ACCOUNT>

TOOLS=..   # folder containing spectrum_easy.py (shared; nothing is written there)
PYTHON=python                 # python of the environment where PYSEQM is installed

# ---- CALCULATION SETTINGS ---------------------------------------------------
XYZ_DIR=langevin/final        # geometries from step 1
OUT=spectrum                  # results folder
METHOD=AM1                    # use the same method / dispersion as in the other steps
DISPERSION=""                 # e.g. FS1; empty = none
N_STATES=30                   # number of excited states to compute (the spectrum only reaches as far as these states)
MAX_GEOMS=""                  # e.g. 200 to use a random subset of the geometries (faster); empty = all
FWHM_EV=0.15                  # broadening of the plotted spectrum (eV)
WAVELENGTH_NM=""              # optional: mark a candidate laser wavelength and print which states it excites
PULSE_FWHM_FS=100             # laser pulse duration (fs), used for the marker / state forecast
EXTRA_ARGS=""                 # any other option of spectrum_easy.py (see its --help)
# -----------------------------------------------------------------------------

set -eu
cd "$SLURM_SUBMIT_DIR"
ARGS="--out $OUT --xyz-dir $XYZ_DIR --method $METHOD --n-states $N_STATES --fwhm-eV $FWHM_EV --pulse-fwhm-fs $PULSE_FWHM_FS"
[ -n "$WAVELENGTH_NM" ] && ARGS="$ARGS --wavelength-nm $WAVELENGTH_NM"
[ -n "$DISPERSION" ] && ARGS="$ARGS --dispersion $DISPERSION"
[ -n "$MAX_GEOMS" ] && ARGS="$ARGS --max-geoms $MAX_GEOMS"
$PYTHON "$TOOLS/spectrum_easy.py" $ARGS $EXTRA_ARGS
