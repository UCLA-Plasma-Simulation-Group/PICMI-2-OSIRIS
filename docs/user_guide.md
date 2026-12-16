# User guide

## Running the converter

```bash
python picmi2osiris.py script.py -o os-stdin [options] [-- arguments for the script]
```

- The script is executed as Python, so convert only scripts that you would also run.
- `sim.step(n)` runs nothing. It only records the number of steps for the deck.
- Parameters with the prefix of another code (`warpx_...`) are dropped and listed in the deck header.
- Particle lists and openPMD files are written to an HDF5 file next to the deck, which OSIRIS reads.

It can also be used as a PICMI implementation:

```python
from picmi2osiris import picmi
...
sim.write_input_file("os-stdin")
```

### Options

| Option | Meaning |
|---|---|
| `-o os-stdin` | name of the deck |
| `--nodes 16,4,4` | MPI ranks along x1, x2, x3 |
| `--threads 4` | OpenMP threads per rank |
| `--n0-cm3 1e18` | reference density. Default: peak electron density on axis, or the critical density without plasma |
| `--x1 z` | PICMI axis that becomes x1. Default: the laser direction |
| `--axes xz` | axes of a 1D or 2D grid (WarpX: x, z; PICMI standard: x, y) |
| `--solver yee` | OSIRIS field solver instead of the automatic choice |
| `--launch box`, `--launch wall` | start lasers in the box, or launch them from the x1 wall |
| `--steps 1000`, `--tmax-fs 300` | length of the run, if the script does not say |
| `--set 'species[electrons].num_par_max=100000'` | add or replace any deck entry. Repeat as needed |
| `--axisymmetric` | r-z grids: keep only azimuthal mode 0 |
| `--lab-frame` | drop `gamma_boost` and write the problem in the lab frame |
| `--strict` | fail if anything could not be converted |
| `--debug` | show Python tracebacks |

The same settings exist inside scripts. Other codes reject these parameters, because the PICMI standard does not list
`osiris` as a code (`supported_codes` in `PICMI_Python/base.py`). Use the options above for scripts that several codes share.

- `Simulation(osiris_n0_cm3=..., osiris_node_number=[...], osiris_n_threads=..., osiris_extra={"grid": {...}})`
- `Species(osiris_num_par_x=[...], osiris_num_par_max=..., osiris_push_type=...)`
- `ElectromagneticSolver(osiris_solver=..., osiris_emf_solver={...})`
- `GaussianLaser(osiris_launch="box" or "wall")`

## Examples

Each example takes two steps: convert the script, then run the deck in OSIRIS. Run the first step in `source`. OSIRIS writes its
output into the current folder, so each run below gets a folder of its own. Replace `/path/to/osiris` with your OSIRIS folder.

`--nodes` and `mpirun -n` have to agree: `--nodes 4,2,2` needs 4 x 2 x 2 = 16 ranks. Use the 2D binary for 2D decks and the 3D one
for 3D decks; the converter prints which one the deck needs. Both PICMI examples are large 3D runs. To check your setup first,
add `--steps 10` to the first one, or use `--tmax-fs 1` in the second. `--steps 10` also changes the normalization of the first one,
because n0 is the highest density that the box reaches during the run. Add `--n0-cm3 4.2e17` to keep that of the full run.

Results are in `MS` in the run folder: fields in `MS/FLD` (for the PICMI examples also the currents and the total charge density),
densities of single species in `MS/DENSITY` (2D example only), and particles in `MS/RAW`.

### 2D wakefield accelerator: `examples/lwfa_2d.py`

Written for this converter, with an external bunch:

```bash
mkdir run_lwfa_2d
python picmi2osiris.py examples/lwfa_2d.py -o run_lwfa_2d/os-stdin --nodes 4,1
cd run_lwfa_2d
mpirun -n 4 /path/to/osiris/bin/osiris-2D.e os-stdin
```

### The two examples of the PICMI repository: `examples/picmi_standard/`

These are unmodified copies from the [PICMI repository](https://github.com/picmi-standard/picmi) (folder
`Examples/laser_acceleration`, commit dec0575 of 2026-12-14). Their license is in `License.txt` in the same folder and has to stay
with them.

**`laser_acceleration_PICMI.py`** is a 3D wakefield accelerator in a helium-argon mixture, with ionization of the argon and an
electron bunch. It needs no special options and takes 1000 steps:

```bash
mkdir run_laser_acceleration
python picmi2osiris.py examples/picmi_standard/laser_acceleration_PICMI.py -o run_laser_acceleration/os-stdin --nodes 4,2,2
cd run_laser_acceleration
mpirun -n 16 /path/to/osiris/bin/osiris-3D.e os-stdin
```

**`lpa_boostedframe_PICMI.py`** is set up for a boosted frame with gamma = 10, which the converter does not support. With
`--lab-frame` it writes the same physical problem in the lab frame:

```bash
mkdir run_lpa
python picmi2osiris.py examples/picmi_standard/lpa_boostedframe_PICMI.py -o run_lpa/os-stdin --nodes 4,2,2 --lab-frame --tmax-fs 100
cd run_lpa
mpirun -n 16 /path/to/osiris/bin/osiris-3D.e os-stdin
```

- `--tmax-fs` is required here, because the 500 steps of the script are boosted-frame steps. 100 fs takes 1885 steps and covers
  only the start. Crossing the whole 3 mm of plasma takes about 10000 fs, or 188500 steps.
- The PSATD solver becomes `custom` (xu). The Galilean scheme and the two lab-frame diagnostics are dropped.

**What was checked.** Both start in OSIRIS at full size with these commands, but were run for longer only with reduced resolution and
length. There the field energy did not grow. The laser wake of the second, run without the bunch and the ions, agreed with 1D
quasi-static theory to about 10% at its peaks.

**Start-up transient.** In both, the boundaries are periodic and the currents are smoothed, while OSIRIS computes the initial field
of the bunch for open space and without smoothing. A weak transient is therefore radiated in the first steps. The deck header
says so.

## What becomes what

| PICMI | OSIRIS |
|---|---|
| 1D, 2D, 3D and r-z grids, moving window | `grid`, `space`. x1 is the laser direction; the axes stay right-handed |
| Yee, CKC, Lehe | `yee`, `ndfx`, `lehe` |
| PSTD, PSATD | `custom`: standard order 16, or xu. Both need at least 31 or 63 cells per rank along x1 |
| open, Silver-Mueller, dirichlet, neumann | `open`, `lindman`, `conducting`, `reflecting` |
| Uniform, Foil, Analytic, GaussianBunch | `profile` (piecewise-linear, math func, gaussian) and `udist` |
| ParticleList, FromFile (openPMD HDF5) | `init_type = "file"` |
| `initialize_self_field` | `init_fields`, for species that drift along x1 in 2D, 3D and r-z |
| Boris, Vay, Higuera-Cary, Li, LLRK4, free-streaming | default, `vay`, `cary`, `exact`, `radcool`, `free_stream` |
| FieldIonization (ADK) | `neutral`, or `neutral_mov_ions` for hydrogen |
| GaussianLaser with `phi0`, `phi2` | `zpulse` if the pulse fits into the box at t = 0, otherwise `zpulse_wall` |
| Constant and analytic applied fields | `ext_fld` |
| BinomialSmoother | `smooth` |
| Field and particle diagnostics | `diag_emf`, `diag_current`, `diag_species`, RAW |

The converter stops with an explanation for electrostatic solvers, `gamma_boost`, flux injection, `AnalyticLaser`, oblique
lasers, mirrors, fields read from files, and profiles that are not axisymmetric on an r-z grid.

For `n_azimuthal_modes > 1` the deck uses `algorithm = "quasi-3D"`, `n_cyl_modes`, `num_par_theta` and `*_cyl_m` reports.
**These keywords are unverified.** Check them against your version of OSIRIS.

## Details worth knowing

- OSIRIS densities are charge densities. A species of charge state Z gets Z n / n0, and rqm = m / (Z m_e).
- PICMI adds the thermal spread to the mean of gamma*v, while OSIRIS boosts it by default. Decks with both set
  `use_classical_uadd = .true.`.
- The time step is reduced for `ndfx` and `lehe` with open boundaries, where larger steps are unstable
  (see [osiris_issues.md](osiris_issues.md)). The physical run time and output times are kept.
- `tmax` is half a step short of the end, which makes OSIRIS take exactly the requested number of steps.
- Random particle layouts become a regular lattice with variable weights.
- An ionized gas with several levels does not move, and its electrons go to a species of their own.
- A 2D bunch has the peak density of the 3D bunch, not its charge.

## Running the tests

```bash
pip install pytest
cd source
python -m pytest tests                              # only what needs no OSIRIS
OSIRIS_BIN=/path/to/binaries python -m pytest tests # everything; add -k "not long_runs" to save time
```

`OSIRIS_BIN` is a folder with `osiris-1D.e`, `osiris-2D.e` and `osiris-3D.e`. Two more variables are optional; without them
the tests that need them are skipped:

- `OSIRIS_BIN_PATCHED`: the same three binaries, built from a source tree with the patch. Apply it in the OSIRIS folder:

  ```bash
  git apply /path/to/PICMI-2-OSIRIS/source/osiris-transpose-buffer.patch
  ```

- `OSIRIS_PARSER`: the OSIRIS function parser as a small program. Build it from `source/tests` against a compiled OSIRIS:

  ```bash
  B=/path/to/osiris/source/build
  mpif90 -I$B parser_driver.f90 -o parser_driver $(ls $B/*.o | grep -v os-main.o) \
      -L/path/to/hdf5/lib -lhdf5_fortran -lhdf5 -lfftw3 -lfftw3f -lm
  ```

All 200 tests pass with osiris-code/osiris a858fe1, built with gfortran on Linux in double precision. Most of the 2D tests
were also run in single precision. They compare laser fields, densities, bunch charge and momenta, beam self-fields, the
plasma frequency and ionization with the PICMI input, and check that the field energy does not grow in long runs.
