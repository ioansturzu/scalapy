# ScaLAPACK for Python (scalapy)

`scalapy` provides a thin, MPI-based wrapper around ScaLAPACK so that
distributed dense linear algebra can be driven from Python. Operations
are expressed in terms of `DistributedMatrix` objects while hiding most
of the details of block–cyclic distribution and BLACS grid management.

## Fork lineage

This repository is a maintenance fork in the following lineage:

- Original project: <https://github.com/jrs65/scalapy>
- Pulkin fork: <https://github.com/pulkin/scalapy>
- This fork: based on `pulkin/scalapy`, with modifications focused on:
  - a new wrapper for ScaLAPACK p?lapv2 (local pivoting), used for efficient distributed transposition;
  - making the build repeatable on modern Linux systems with Python 3.x;
  - pinning a known-good NumPy / setuptools / Cython stack;
  - simplifying ScaLAPACK and MPI detection for OpenMPI + Netlib ScaLAPACK
    (`scalapack-openmpi` on Fedora-like systems).

The Python and C/Fortran API is intended to remain compatible with the
upstream project. Changes are primarily in the build system and in the
assumed BLAS/LAPACK/MPI environment.

## What scalapy does

- Provides a `DistributedMatrix` abstraction on top of:
  - BLACS process grids;
  - 2D block–cyclic matrix distribution.
- Wraps a subset of ScaLAPACK and PBLAS functionality via:
  - `scalapy.lowlevel.scalapack` (ScaLAPACK routines);
  - `scalapy.lowlevel.pblas` (PBLAS routines);
  - `scalapy.lowlevel.redist` (redistribution helpers);
  - `scalapy.blacs` and `scalapy.mpi3util` (BLACS / MPI utilities).
- Allows writing high-level Python code while still running
  dense linear algebra in parallel across an MPI communicator.

## Status and scope of this fork

This fork is intentionally conservative:

- Target Python: 3.8–3.10 (**tested on 3.10**).
- Target NumPy: 1.x **with** `numpy.distutils` still available.
- MPI: assumes OpenMPI and uses `mpicc -showme:*` to obtain compiler/linker flags.
- ScaLAPACK: assumes Netlib-style library (`scalapack-openmpi`).

Support for IntelMPI/MKL or other MPI/ScaLAPACK combinations from the
original repo has been removed for simplicity.

## Why modernization is limited

The project depends on `numpy.distutils` and f2py:

- Fortran wrappers are defined via `.pyf` interface files.
- Extensions use `numpy.distutils.core.Extension`.
- Linking against ScaLAPACK and BLAS/LAPACK depends on `numpy.distutils`.

Modern Python packaging has moved on:

- `numpy.distutils` is deprecated (NumPy ≥ 1.23).
- Removed entirely in Python ≥ 3.12.
- Only supported with `setuptools < 60`.

Migrating scalapy to `pyproject.toml + meson-python + f2py + setuptools`
is a major multi-week rebuild and out of scope for this maintenance fork.

Instead, the repo:

- pins a known-good NumPy/Cython/setuptools toolchain;
- keeps Fortran/Cython code close to upstream;
- focuses on reliable builds on modern Linux with OpenMPI.

## Supported configuration

Tested:

- Python: 3.10  
- NumPy: 1.22.4  
- Cython: 0.29.36  
- mpi4py: 4.1.1  
- setuptools: 59.8.0  
- wheel < 1.0  

System libraries:

- OpenMPI 4.x  
- Netlib ScaLAPACK (`scalapack-openmpi`)  
- `gfortran` runtime  

NumPy 2.x, setuptools ≥ 60, Python ≥ 3.12 are **not supported** (no numpy.distutils).

## MPI and MPI-IO notes

Some redistributions and file I/O rely on MPI derived datatypes and MPI-IO.

OpenMPI guidance:

```bash
mpirun -mca io ompio ...
export OMPI_MCA_io=ompio
```

Use OpenMPI ≥ 1.8.2.

## Dependencies

Runtime/build (Python):

- numpy==1.22.4
- mpi4py==4.1.1
- Cython==0.29.36
- setuptools==59.8.0
- wheel<1.0 (build only)

System:

- OpenMPI (with `mpicc`)
- ScaLAPACK linked to same MPI
- `gfortran`

## Installation

Recommended installation is into a dedicated virtual environment.

### 1. Install system packages (Fedora example)

```bash
sudo dnf install \
  python3.10 python3.10-devel \
  openmpi openmpi-devel \
  scalapack-openmpi scalapack-openmpi-devel \
  gcc-gfortran
```

Load OpenMPI:

```bash
module load mpi/openmpi-x86_64
which mpicc
mpicc -showme:link
```

### 2. Create and activate a virtualenv

```bash
cd /path/to/scalapy
python3.10 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install --upgrade "pip<24"
pip install -r requirements.txt
```

### 4. Build and install scalapy (recommended)

Use **editable install**, which is the correct modern practice:

```bash
python -m pip install -e .
```

This:

- builds the Cython/Fortran extensions,
- installs `scalapy` in editable mode,
- handles dependencies properly,
- avoids deprecated `setup.py install`.

Optional (for local debugging):

```bash
python setup.py build_ext --inplace
```

### 5. Quick smoke test

```bash
python -c "import scalapy; import scalapy.mpi3util; print('mpi3util OK')"
python -c "from scalapy.lowlevel import scalapack, pblas; print('lowlevel OK')"
```

## Building the documentation

The documentation is in `doc/` and built with Sphinx.

### 1. Activate virtualenv and install doc requirements

```bash
pip install -r doc/requirements-docs.txt
```

### 2. Build HTML documentation

From the project root:

```bash
sphinx-build -b html doc build/html
```

or using the Makefile:

```bash
cd doc
make html
```

### 3. View the docs

```bash
firefox build/html/index.html
```

ReadTheDocs uses the same config (`readthedocs.yml`).

## Development notes

- Fortran interfaces are under `scalapy/lowlevel/*.pyf`, compiled by numpy.distutils.
- Cython layers (`mpi3util.pyx`, `blacs.pyx`, etc.) are built when Cython is available.
- Build relies on:

  ```bash
  mpicc -showme:compile
  mpicc -showme:link
  ```

  (OpenMPI). Other MPIs may need tweaks in `setup.py`.

## GitHub Actions CI

This repository includes a GitHub Actions workflow (for example in `.github/workflows/ci.yml`) that runs basic linting and MPI-based tests on every push and pull request.

1. Push the repository to GitHub and ensure **Actions** are enabled for the project.
2. If you want to control where `pip` caches wheels, add an environment variable such as `PIP_CACHE_DIR` in the workflow file or as a repository-level secret; otherwise the default cache location in the workflow is used.
3. The workflow is designed to run on standard GitHub-hosted runners (e.g. `ubuntu-latest`). It installs OpenMPI and uses `mpiexec -n 2` to exercise the test suite. If you prefer a self-hosted runner with a different MPI distribution, adjust the installation commands in the workflow accordingly.
4. Each push or pull request triggers two logical stages:

   - **lint**: installs the Python dependencies and runs a fast syntax check (for example `python -m compileall`).
   - **test**: installs system MPI libraries, installs Python requirements, and runs the test suite with `mpiexec -n 2 python -m pytest tests`.

5. If your runners do not have OpenMPI (or you use a different MPI implementation), edit the workflow’s setup step to install the appropriate MPI stack or point the job at a self-hosted runner with MPI preinstalled.

With this configuration, pull requests automatically show a green/red CI status based on the distributed test run, without requiring contributors to set up MPI or the test environment locally.

## License

The original scalapy project:

- BSD license  
- Copyright (c) J. Richard Shaw  

Modifications in this fork:

- Copyright (c) 2025, Ioan Sturzu  
- BSD license  
