.. _molecular_dynamics:

Born–Oppenheimer Molecular Dynamics (BOMD)
==========================================

This page walks you through running molecular dynamics in PYSEQM from scratch.
It explains the **MD engines**, the **output files you will get**, how to **configure
outputs**, and how to **restart** a run that ended early.

BOMD
-------------

**Born–Oppenheimer Molecular Dynamics (BOMD)** simulates nuclear motion on the
electronic ground‐state potential energy surface. At **every time step**, the
electronic structure is recomputed and the forces are taken from a converged
SCF calculation.

Engines available
-----------------

- ``Molecular_Dynamics_Basic`` — standard BOMD using the velocity–Verlet
  integrator in an NVE ensemble.

- ``Molecular_Dynamics_Langevin`` — BOMD with a Langevin thermostat (adds
  friction and random forces to control temperature).

- ``Molecular_Dynamics_GLE`` — MD with a quantum thermostat using generalized-Langevin
  equation that approximately includes zero-point energy of vibrational modes

- ``XL_BOMD_GLE`` — the same GLE thermostat combined with extended-Lagrangian BOMD
  (see :ref:`xl-bomd-gle`).

All engines share the **same output system** (console, XYZ trajectory, and an
HDF5 file **per molecule**) and the **same checkpoint/restart mechanism**.

Units & conventions
-------------------

- Time step (``timestep``): **fs**
- Temperature (``Temp``): **K**
- Coordinates: **Å**
- Energies: eV 
- Langevin damping time constant: **fs**
- Velocities: **Å/fs**
- Forces: **eV/Å**

Files written by a run
----------------------

Every run can produce up to four kinds of outputs. You control which ones are
written and how often using the ``output`` dictionary (see below).

1) Console (screen) log
~~~~~~~~~~~~~~~~~~~~~~~

- Printed every ``output['print every']`` steps.
- Shows the following columns (per molecule): **Step, Temp, E(kinetic), E(potential), E(total)**.

2) XYZ trajectory (one file per molecule)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Path: ``{prefix}.{molid}.xyz`` (e.g., ``./runs/water.0.xyz``).
- Cadence/Writing frequency: ``output['xyz']`` (``0`` disables).
- **Appends** across restarts (the file is not overwritten when resuming).
- Human-readable; good for quick visualization in VMD, etc.

3) HDF5 data (one file per molecule)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Path: ``{prefix}.{molid}.h5`` (e.g., ``./runs/water.0.h5``).
- Machine-friendly, structured, and **appendable** across restarts.
- You choose **independent cadences** (steps) for writing data, coordinates, velocities, and forces.

**HDF5 layout** (a dataset group exists only when its associated output is enabled):

- ``/atoms`` : (Natoms,) atomic numbers for the atoms in the molecule
- ``/coordinates``:

  - ``/coordinates/steps``  : (Tcoord,) **absolute** MD step indices
  - ``/coordinates/values`` : (Tcoord, Natoms, 3) positions (Å)
- ``/velocities``:
  
  - ``/velocities/steps``  : (Tvel,) 
  - ``/velocities/values`` : (Tvel, Natoms, 3) velocities
- ``/forces``:
  
  - ``/forces/steps``  : (Tforce,) 
  - ``/forces/values`` : (Tforce, Natoms, 3) forces
- ``/data`` (thermo and optional electronic info):
  
  - ``/data/steps``              : (Tdata,) 
  - ``/data/thermo/T``           : (Tdata,) Temperature (K)
  - ``/data/thermo/Ek``          : (Tdata,) Kinetic Energy (eV)
  - ``/data/thermo/Ep``          : (Tdata,) Potential Energy (eV)
  - ``/data/properties/ground_dipole`` : (Tdata, 3) Dipole moment of the ground state in atomic units (a.u.)
  - **Optional excited-state and MO outputs.**
    
    If you are doing excited state dynamics, the following are created under ``/data/excitation``:

    - ``/data/excitation/state_energies``:
      (Tdata, Nstates + 1) — absolute energies for ``S0`` and the excited states (eV)

    If ``output['h5']['transition_properties'] = True``, the following are also
    computed and written at the same cadence as ``data``:

    - ``/data/excitation/transition_dipole``:
      (Tdata, Nstates, 3) — transition dipole moments (a.u.)

    - ``/data/excitation/oscillator_strength``:
      (Tdata, Nstates) — oscillator strengths for each state

    If ``output['h5']['transition_density_matrices'] > 0``, transition-density
    data are also written under ``/data/excitation/transition_density_matrices``
    at that cadence:

    - ``/data/excitation/transition_density_matrices/steps``:
      (Ttdm,) absolute MD steps
    - ``/data/excitation/transition_density_matrices/values``:
      ``(Ttdm, Nstates, Norb, Norb)`` when
      ``output['h5']['transition_density_matrices_mode'] = 'full'`` (default),
      or ``(Ttdm, Nstates, Norb)`` when
      ``output['h5']['transition_density_matrices_mode'] = 'diag'``,
      where ``diag`` stores only the diagonal TDM elements.

    - ``/data/excitation/active_state``:
      Scalar data (int) giving the index of the active electronic excited state used during the MD run.

    If ``output['h5']['write_mo'] = True``, molecular orbital information is stored under
    ``/data/mo`` at the same cadence:

    - ``/data/mo/homo_lumo_gap``  
      (Tdata, 1) for restricted SCF, or (Tdata, 2) for unrestricted runs.
      Contains the instantaneous HOMO–LUMO energy gap (eV).

Every stepped group has a ``steps`` dataset and an ``n_written`` attribute. Only
the first ``n_written`` rows are committed; a preallocated tail can remain after
an interrupted run. The root ``writer_config`` attribute records the writer
schema, system shape, cadences, and output options so restart compatibility can
be verified.

4) Checkpoint (restart) file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Long MD runs can be interrupted (queue limits, maintenance, etc.). PYSEQM can
checkpoint and later resume to **finish** the run, writing into the *same* HDF5/XYZ
files at the correct positions.

- Path: ``{prefix}.restart.pt`` (e.g., ``./runs/water.restart.pt``).
- Written every ``output['checkpoint every']`` steps (``0`` disables).

The checkpoint is written **atomically** (temp file + rename) after flushing
HDF5/XYZ, so it always reflects everything that was persisted to disk up to
that step.

On restart, the HDF5 writer verifies the atom identities, fixed dataset shapes,
cadences, output options, and committed row counts before appending. Restart
with the same MD configuration; HDF5 files created by older writer schemas
cannot be resumed by this implementation.

Configuring outputs (details)
-----------------------------

The ``output`` dictionary controls all output behavior. It should contain the following keys/values:

``'molid'`` (list of int)
  Indices of molecule for which output has to be written. If you simulate multiple molecules in a batch,
  list them here (e.g., ``[0, 1]`` for 2 molecules).
  **Default:** ``[0]``

``'prefix'`` (str)
  Path prefix for all files. Output files will be named
  ``{prefix}.{molid}.xyz``, ``{prefix}.{molid}.h5``, and ``{prefix}.restart.pt``.
  **Default:** ``'md'``

``'print every'`` (int)
  Screen log cadence (frequency of writing) in steps. Use ``0`` to disable.
  **Default:** ``1``

``'xyz'`` (int)
  XYZ trajectory file cadence in steps. Use ``0`` to disable. Appends across restarts.
  **Default:** ``0``

``'checkpoint every'`` (int)
  Checkpoint cadence in steps. Use ``0`` to disable chekpointing. 
  **Default:** ``100``

``'h5'`` (dict) cadences for writing to HDF5 file per molecule:
  HDF5 outputs use single-writer/multiple-reader (SWMR) mode.  They can be
  inspected while an MD run is active with
  ``h5py.File(path, 'r', libver='latest', swmr=True)``.  Use each group's
  ``n_written`` attribute to select its committed prefix.

  - ``'data'``: cadence for the ``/data`` group (thermo/properties/state energies/MO). **Default:** ``0``
  - ``'coordinates'``: cadence for the ``/coordinates`` group. **Default:** ``0``
  - ``'velocities'``: cadence for the ``/velocities`` group. **Default:** ``0``
  - ``'forces'``: cadence for the ``/forces`` group. **Default:** ``0``
  - ``'flush_every'``: HDF5-only commit cadence in MD steps.  ``0`` disables
    periodic HDF5 commits; normal close and checkpoints still commit output.
    At each commit, a complete prefix is published through each group's
    ``n_written`` attribute.  By default, it is at least 100 steps and no
    shorter than the earliest HDF5 output cadence.
  - ``'write_mo'`` (bool): if ``True`` include molecular orbital info in ``/data``. **Default:** ``False``
  - ``'transition_properties'`` (bool): if ``True`` include transition dipoles and
    oscillator strengths in ``/data/excitation``. They are computed and written
    at the ``'data'`` cadence. **Default:** ``False``
  - ``'transition_density_matrices'``: cadence for transition density matrices under
    ``/data/excitation/transition_density_matrices``. This can be very large for
    big systems. **Default:** ``0``
  - ``'transition_density_matrices_mode'``: storage mode for transition-density output.
    Options: ``'full'`` (default) or ``'diag'``.
  - ``'nonadiabatic'``: cadence for nonadiabatic state history. This requires
    ``excited_states`` and is described in :doc:`nonadiabatic_dynamics`.
  - ``'data'`` must be ``> 0`` when any of
    ``'transition_properties'`` or ``'write_mo'`` are enabled, because those
    datasets are written through the ``/data`` cadence. Transition-density
    matrices use their own cadence and require ``excited_states``.

Initializing velocities
-----------------------

By default, the ``Temp`` parameter of the MD driver is used to generate initial
atomic velocities from a **Maxwell–Boltzmann distribution** corresponding to the
specified temperature. This ensures that, on average, each degree of freedom
carries a kinetic energy of :math:`\frac{1}{2} k_B T`.

If you want to start from a specific set of velocities instead of random
Maxwell–Boltzmann ones, simply assign them to the molecule before calling
``md.run()``:

.. code-block:: python

   molecule.velocities = torch.tensor([...], dtype=molecule.coordinates.dtype, device=device)
   # velocities must have shape (Nmolecules, Natoms, 3)
   # and be expressed in Å/fs

   _ = md.run(molecule, steps=1000)

When ``molecule.velocities`` is already defined, the MD driver **will not**
reinitialize them based on ``Temp``. It will directly use the values you
provide as the starting velocities.

Getting started: a minimal BOMD run
-----------------------------------

.. code-block:: python

   import torch
   from seqm.seqm_functions.constants import Constants
   from seqm.Molecule import Molecule
   from seqm.MolecularDynamics import Molecular_Dynamics_Basic

   torch.set_default_dtype(torch.float64)
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

   # --- System definition (one molecule)
   species = torch.as_tensor([[8,6,1,1]], dtype=torch.int64, device=device)
   coordinates = torch.tensor([[[0.00, 0.00, 0.00],
                                [1.22, 0.00, 0.00],
                                [1.82, 0.94, 0.00],
                                [1.82,-0.94, 0.00]]], device=device)

   const = Constants().to(device)
   seqm_parameters = {
       'method': 'AM1',
       'scf_eps': 1.0e-7,
       'scf_converger': [1],
   }

   # --- Output configuration
   output = {
       'molid': [0],               # write only molecule 0
       'prefix': './runs/demo',    # prefix for output file names
       'print every': 2,          # screen log every 10 steps
       'xyz': 10,                  # XYZ cadence (0 = off)
       'h5': {
           'data': 10,             # /data cadence (thermo, properties)
           'coordinates': 10,      # /coordinates cadence
           'velocities':  10,      # /velocities cadence
           'forces':      10,      # /forces cadence
           'flush_every': 100,     # publish an HDF5 prefix every 100 MD steps
           'write_mo': False,      # include MO info in /data (optional)
           'transition_density_matrices': 20,          # optional TDM cadence
           'transition_density_matrices_mode': 'diag', # 'full'|'diag'
           'transition_properties': False,             # keep False for cheapest diag-only TDM path
       },
       'checkpoint every': 100,    # write restart file every 100 steps
   }

   molecule = Molecule(const, seqm_parameters, coordinates, species).to(device)

   md = Molecular_Dynamics_Basic(seqm_parameters=seqm_parameters,
                                 Temp=300.0,             # K
                                 timestep=0.5,           # fs
                                 output=output).to(device)

   # No need to call initialize_velocity(); md.run() handles this for fresh runs.
   md.run(molecule,
          steps=200,
          remove_com=False,
          reuse_P=False)


.. _bomd_driver:

API reference (BOMD)
--------------------

.. code-block:: python

   md = Molecular_Dynamics_Basic(
       seqm_parameters: dict,
       timestep: float = 0.5,          # fs
       Temp: float = 0.0,              # K (sets initial velocity distribution)
       output: dict | None = None,
       torch_compile: bool | None = None,
   )

Parameters:

- ``seqm_parameters`` (``dict``): electronic structure options (method, SCF, excited states, etc.)
- ``timestep`` (``float``): integration step size in femtoseconds
- ``Temp`` (``float``): initial temperature (K); Initializes velocities drawn from a Maxwell–Boltzmann at this temperature
- ``output`` (``dict``): controls console/XYZ/HDF5 cadence and checkpointing (see below)
- ``torch_compile`` (``bool``): optional CUDA acceleration for long dynamics
  runs. The default is ``False`` (ordinary eager PyTorch execution). Set it to
  ``True`` to let PYSEQM automatically compile the small set of kernels that
  have been found useful for the requested type of dynamics:

  .. code-block:: python

     md = Molecular_Dynamics_Basic(
         seqm_parameters=seqm_parameters,
         timestep=0.5,
         Temp=300.0,
         output=output,
         torch_compile=True,
     ).to(device)

  Users do not need to choose kernels, compiler modes, or compile targets.
  Compilation is most useful for long trajectories. It has a cold-start
  cost on the first step and may reserve additional memory, so leave it
  disabled for short runs, debugging, or memory-constrained
  jobs. If a selected kernel cannot be compiled, PYSEQM warns and falls back to
  eager execution.


.. code-block:: python

   md.run(
       molecule,
       steps,
       reuse_P=True,
       remove_com=None,
       seed=None,
   )

Runs a molecular dynamics trajectory for the given molecules.

Parameters

- ``molecule`` (:class:`Molecule`)  
  The molecule object containing atomic species, coordinates, and (optionally) velocities.  
  Must be allocated on the same device as the MD driver.

- ``steps`` (``int``)  
  Number of integration steps to perform.  

- ``reuse_P`` (``bool``, default ``True``)  
  Whether to reuse the density matrix (and CIS/RPA amplitudes, if applicable) between steps.  
  Set to ``False`` to recompute electronic states independently each step.

- ``remove_com`` (``tuple`` or ``None``, default ``None``)  
  Controls removal of center-of-mass motion.  

  Use ``('linear', N)`` to remove translation every ``N`` steps,  
  or ``('angular', N)`` to remove both translation and rotation.  
  ``None`` disables COM removal.

- ``seed`` (``int`` or ``None``, default ``None``)  
  Random number generator seed used for initializing velocities from the
  Maxwell–Boltzmann distribution.  
  If ``None``, the current global RNG state is used.  
  Setting a fixed seed ensures reproducible initial velocity assignments
  and reproducible stochastic dynamics/Langevin dynamics (useful for benchmarking or debugging).  
  Has no effect when the molecule already defines its own initial velocities.

Restarting a run that ended early
---------------------------------

If a job stops before completing (walltime limit, preemption, etc.), you can
resume and **finish** it using the built-in loader by giving it the path to the checkpoint file:

.. code-block:: python

   from seqm.MolecularDynamics import Molecular_Dynamics_Basic

   Molecular_Dynamics_Basic.run_from_checkpoint(
       path='./runs/demo.restart.pt', device=device
   )
   # The loader sets step offsets and continues until the planned 'steps' are done.

Use `Molecular_Dynamics_Basic.run_from_checkpoint()` function to restart any MD simulation type (Basic MD, Langevin, XL-BOMD, etc.).
The function automatically restores all necessary information from the checkpoint file.
The checkpoint file contains all run parameters and internal state needed to continue the simulation exactly where it stopped; manual reconstruction is unnecessary.

Thermostat: Langevin dynamics
---------------------------------

``Molecular_Dynamics_Langevin`` adds friction and random forces:

.. math::

   \mathbf{F} = \mathbf{F}_c
                - \frac{m}{\tau}\,\mathbf{v}
                + \sqrt{\frac{2\,k_B\,T\,m}{\Delta t\,\tau}}\;\mathbf{R}(t)

where each component of :math:`\mathbf{R}(t)` is sampled from :math:`\mathcal{N}(0,1)`.

Usage mirrors the BOMD engine. The temperature for the thermostat is specified by the `Temp` parameter (which is also used to initialize velocities):

.. code-block:: python

   from seqm.MolecularDynamics import Molecular_Dynamics_Langevin

   md_langevin = Molecular_Dynamics_Langevin(
       damp=50.0,                   # damping time (fs)
       seqm_parameters=seqm_parameters,
       Temp=300.0, timestep=0.5,
       output=output
   ).to(device)

   _ = md_langevin.run(molecule, steps=10000, remove_com=('linear', 100))

Quantum Thermostat: GLE
-----------------------

The quantum thermostat provides an approximate way to include nuclear
quantum effects in molecular dynamics without explicitly treating the
nuclei quantum-mechanically. Unlike a classical Langevin thermostat,
which assigns the same average kinetic energy to all vibrational modes,
the quantum thermostat uses frequency-dependent noise to account for
zero-point motion in higher-frequency vibrations.

This is particularly useful for sampling molecular configurations for
absorption spectra and initial conditions for nonadiabatic dynamics.
The implementation is based on the generalized Langevin equation (GLE)
thermostat of Ceriotti *et al.*

Usage
~~~~~

Quantum-thermostatted MD can be performed using
``Molecular_Dynamics_GLE`` in place of ``Molecular_Dynamics_Langevin``:

.. code-block:: python

   from seqm.MolecularDynamics import Molecular_Dynamics_GLE

   md = Molecular_Dynamics_GLE(
       seqm_parameters=seqm_parameters,
       Temp=300.0,
       timestep=0.5,
       output=output,
   ).to(device)

   md.run(molecule, steps=10000, remove_com=('linear', 100))

PYSEQM automatically selects and scales the thermostat parameters
for the requested temperature.

The bundled parameterization is designed for molecular sampling using
strong coupling and six auxiliary variables. By default, the thermostat
is required to cover vibrational frequencies up to 4000 cm\ :sup:`-1`,
which is sufficient for most organic molecules containing C, H, N and O.

Optional parameters
~~~~~~~~~~~~~~~~~~~

``max_frequency``
    Required upper limit of the vibrational frequency range covered by
    the thermostat parameterization, in cm\ :sup:`-1` (default: 4000).

The maximum frequency covered by a fitted quantum thermostat depends
on the target temperature. The bundled parameterization covers
approximately 4170 cm\ :sup:`-1` at 300 K and 2780 cm\ :sup:`-1`
at 200 K.

Consequently, for the default frequency range, the bundled parameters
can be used at temperatures of approximately 288 K and above. For
lower temperatures or higher vibrational frequencies, custom
thermostat parameters are required.

Custom thermostat parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GLE thermostat is defined by a drift matrix :math:`A` and a
covariance matrix :math:`C`. Custom matrices can be obtained from
`GLE4MD <https://gle4md.org>`_ by selecting the quantum thermostat
and specifying the desired temperature, frequency range, number of
auxiliary variables and coupling strength.

.. code-block:: python

   md = Molecular_Dynamics_GLE(
       seqm_parameters=seqm_parameters,
       Temp=200.0,
       timestep=0.5,
       A=A,
       C=C,
       A_units="1/ps",
       output=output,
   ).to(device)

The covariance matrix ``C`` must be supplied in kelvin, and
``A_units`` specifies whether the drift matrix is given in
``"1/ps"`` or ``"1/fs"``.

Custom matrices are not automatically rescaled and should be generated
for the intended simulation temperature and vibrational frequency range.

Supplying only ``A`` constructs a classical GLE thermostat with
:math:`C = T I`.

Output and interpretation
~~~~~~~~~~~~~~~~~~~~~~~~~

The reported temperature is calculated from the instantaneous nuclear
kinetic energy. For a quantum thermostat, its average is generally
higher than the target temperature because of zero-point motion.
This is expected and does not indicate overheating.

The energy exchanged with the thermostat is available through
``md.ethermo`` (eV per molecule), with positive values corresponding
to energy absorbed by the thermostat.

Limitations
~~~~~~~~~~~

The quantum thermostat is designed to reproduce the quantum
fluctuations of harmonic vibrational modes. The target average
kinetic energy of a mode with angular frequency :math:`\omega` is

.. math::

   \langle E_\mathrm{kin} \rangle =
   \frac{\hbar\omega}{4}
   \coth\left(\frac{\hbar\omega}{2k_BT}\right).

For anharmonic systems, energy can be transferred unphysically from
high-frequency to low-frequency modes, a phenomenon known as
zero-point energy leakage. Strong thermostat coupling helps reduce
this effect but does not eliminate it.

The accuracy of the resulting distributions is therefore system
dependent, particularly for highly flexible or strongly anharmonic
molecules.

.. _xl-bomd-gle:

XL-BOMD with the GLE thermostat
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``XL_BOMD_GLE`` applies the same thermostat inside extended-Lagrangian BOMD
(``XL_BOMD``), so the SCF is replaced by the XL-BOMD density propagation. This will be faster than Molecular_Dynamics_GLE. It
accepts all ``Molecular_Dynamics_GLE`` arguments plus ``xl_bomd_params``:

.. code-block:: python

   from seqm.MolecularDynamics import XL_BOMD_GLE

   md = XL_BOMD_GLE(
       seqm_parameters=seqm_parameters,
       xl_bomd_params={"k": 5},
       Temp=300.0,
       timestep=0.25,
       output=output,
   ).to(device)

   md.run(molecule, steps=20000, remove_com=('linear', 100))

References
~~~~~~~~~~

- Ceriotti, Bussi and Parrinello, Phys. Rev. Lett. 103, 030603 (2009).
- Ceriotti, Bussi and Parrinello, J. Chem. Theory Comput. 6,
  1170–1180 (2010).

Reading HDF5 outputs in Python
------------------------------

A small example using ``h5py`` to read positions and temperature:

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File('./runs/demo.0.h5', 'r') as f:
       steps_coord = f['/coordinates/steps'][...]             # shape (Tcoord,)
       coords      = f['/coordinates/values'][...]            # shape (Tcoord, Nat, 3)

       steps_data  = f['/data/steps'][...]
       T_series    = f['/data/thermo/T'][...]

       print("Coordinate frames:", len(steps_coord))
       print("Thermo samples:", len(steps_data))
       print("First temperature sample:", T_series[0])

Best practices
--------------

- **Choose cadences** that balance file size and analysis needs:
  e.g., write ``/data`` every 10–20 steps; write vectors every 10–100 steps.
- **Checkpoint cadence**: pick a value that fits your queue walltime (e.g., every
  500–2000 steps).
- **COM removal**: use ``remove_com=('linear', N)`` to remove translation (3 DoF);
  ``('angular', N)`` removes both translation and rotation (6 DoF). linear molecules (5 DoF) are not auto-detected.

Removed features
----------------

- ``Info_log`` files are no longer produced. All analysis data lives in the
  per-molecule HDF5 files under ``/data`` and the vector groups.
