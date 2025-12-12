Developer guide
===============

This section documents the internal structure of scalapy, build process,
and contribution guidelines. It is intended for people who need to modify
the codebase or build the compiled extensions.

Repository layout
-----------------

The main directories are:

* ``scalapy/``: Python package source code and Cython / low level bindings.
* ``doc/``: Sphinx documentation sources (this directory).
* ``tests/``: Unit tests, typically run with ``pytest``.
* ``examples/``: Example scripts and demos.
* ``bin/``: Benchmark scripts, MPI job helpers, and other command line tools.
* ``build/`` and ``qq/``: Build artifacts and intermediate files
  (not intended for direct editing).

Build and compiled extensions
-----------------------------

scalapy uses C and Fortran extensions for performance and access to BLACS
and ScaLAPACK. The relevant sources live in:

* ``scalapy/blacs.c``, ``scalapy/mpi3util.c``, and related files.
* ``scalapy/lowlevel/``: Fortran interfaces, ``*.pyf`` files, and generated
  C sources such as ``pblasmodule.c`` and ``scalapackmodule.c``.

At a high level:

* ``setup.py`` controls how these extensions are built.
* Build artifacts under ``build/`` and ``qq/`` are generated and should not
  be committed.

Detailed build instructions and platform specific notes should be added
here as they are discovered and validated.

Tests
-----

Tests live under ``tests/`` and are organized by functionality:

* BLACS tests in ``test_blacs.py``.
* Linear algebra tests (LU, Cholesky, SVD, etc.).
* Utility and slicing tests.

A typical development workflow is:

.. code-block:: bash

  # From the project root, with dependencies installed
  pytest -q

Contributing
------------

.. todo::

  Add coding style guidelines (docstring format, type hints, testing
  expectations) and a release checklist.

  Document how to add new features, update documentation, and run the
  full test suite under MPI.
