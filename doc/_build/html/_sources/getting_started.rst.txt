Getting started
===============

Installation from source
------------------------

From the project root (the directory containing ``setup.py`` and the
``scalapy`` package):

.. code-block:: bash

  # Create and activate a virtual environment of your choice
  python -m venv .venv
  source .venv/bin/activate

  # Install core dependencies
  pip install -r requirements.txt

  # Install scalapy in editable mode
  pip install -e .

scalapy depends on a working MPI stack and ScaLAPACK/BLACS installation.
Refer to your system documentation for installing those libraries. The exact
instructions will depend on your operating system and cluster environment.

Sanity check
------------

After installation, you should be able to import the package and run the
test suite.

.. code-block:: bash

  # Import test
  python -c "import scalapy; print('scalapy version import OK')"

  # Run the unit tests
  mpiexec -n 4 pytest -q

Running MPI examples
--------------------

The repository contains example scripts under ``examples/``. To run them in
parallel, use ``mpiexec`` (or ``mpirun``) with an appropriate number of ranks.

For example, to run the SVD demo:

.. code-block:: bash

  mpiexec -n 4 python examples/demo_svd/demo_svd.py

and similarly for the DMD demos:

.. code-block:: bash

  mpiexec -n 4 python examples/demo_dmd/demo_dmd.py

These examples are the best reference for the current public API and typical
usage patterns.

Next steps
----------

Once you can run the examples, continue with:

* :doc:`tutorial` for a guided walk-through.
* :doc:`user_guide` for conceptual explanations and common workflows.
* :doc:`api/index` for the full API reference.
