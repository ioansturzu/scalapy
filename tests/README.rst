=============
scalapy Tests
=============

This is a simple test suite using ``pytest`` together with the
``pytest-mpi`` plugin. After building ``scalapy`` in your virtual
environment, install the test dependencies with::

  $ pip install pytest pytest-mpi

All tests are designed to be run across 4 MPI processes. To run the test
suite, use::

  $ mpirun -np 4 pytest -v tests
