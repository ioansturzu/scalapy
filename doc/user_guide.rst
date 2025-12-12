==========
User guide
==========

This section describes the main concepts and workflows when using scalapy.
It complements the API reference by focusing on how to do tasks rather than
listing every function :cite:p:`Schmid2010,Tu2014`.

Concepts
--------

.. toctree::
  :maxdepth: 1

  blockcyclic
  core
  hdf5utils
  npyutils
  routines
  misc
  util

Workflows
---------

This section summarises common workflows using :mod:`scalapy` on
distributed-memory systems. It is intended as a bridge between the API
reference and the DMD-focused technical notes :cite:p:`Tu2014,Tu2016Streaming`.

Creating and distributing matrices
==================================

ScaLAPACK distributes matrices over a 2-D process grid using a block-cyclic
layout: the global matrix is partitioned into blocks of fixed size, and
blocks are assigned to ranks in a round-robin fashion over the process
grid. This scheme balances work and memory and enables
efficient Level-3 BLAS operations.

In :mod:`scalapy` the typical pattern is:

1. Construct a :class:`~scalapy.blacs.GridContext` defining the process
   grid.
2. Enter a :func:`~scalapy.core.shape_context` that fixes both the grid and
   a block shape.
3. Use :class:`scalapy.core.DistributedMatrix` and helper functions such as
   :func:`scalapy.core.fromnumpy`, :func:`scalapy.core.fromsparse_csr` or
   :func:`scalapy.core.array` to create distributed matrices.

Example::

  from mpi4py import MPI
  from scalapy import blacs, core

  comm = MPI.COMM_WORLD
  grid = blacs.GridContext((2, 2), comm=comm)

  with core.shape_context(block_shape=(64, 64), context=grid):
      # Create an empty 1,000 x 1,000 distributed matrix
      A = core.DistributedMatrix((1000, 1000))

      # Load data from a NumPy array
      import numpy as np
      local = np.random.randn(1000, 1000)
      A2 = core.fromnumpy(local)

For large datasets stored on disk, each rank typically reads its portion of
the data (for example using HDF5 hyperslabs) and assigns it into its local
part of a :class:`DistributedMatrix`. The block-cyclic mapping from global
indices to local indices is handled by :mod:`scalapy` and the underlying
ScaLAPACK utilities such as ``NUMROC``.

Computing factorizations and basic operations
=============================================

High-level factorisation and solver routines live in :mod:`scalapy.routines`
and mirror familiar functions from :mod:`scipy.linalg`:

* :func:`scalapy.routines.cholesky` for Hermitian positive-definite
  matrices.
* :func:`scalapy.routines.lu` for LU factorisation.
* :func:`scalapy.routines.qr` for QR factorisation.
* :func:`scalapy.routines.eigh` for Hermitian eigenvalue problems.
* :func:`scalapy.routines.svd` for singular-value decompositions (POD)
  :cite:p:`GolubReinsch1970,Sirovich1987`.

These functions accept and return :class:`~scalapy.core.DistributedMatrix`
instances and internally call the appropriate ScaLAPACK routines. Basic
matrix operations such as matrix multiplication, transposition,
conjugation, and triangular solves are available via operator overloads on
:class:`DistributedMatrix` or dedicated helpers like
:func:`scalapy.core.dot_mat_mat`.

Saving and loading distributed data
===================================

Two common strategies are:

* **Global arrays.** When the global problem size is moderate, each rank
  can materialise the full array via the :meth:`DistributedMatrix.numpy`
  method and save it using standard NumPy or SciPy I/O. This is
  appropriate for debugging, visualisation, or small test cases.

* **Per-rank data.** For very large problems it is more scalable for each
  rank to save its local block (for example to an HDF5 dataset or a
  per-rank ``.npy`` file). Higher-level utilities in :mod:`scalapy.hdf5utils`
  or :mod:`scalapy.npyutils` can help manage this layout.

The choice depends on the size of the global problem and the available
memory on each node.

Full DMD workflow
=================

The full DMD algorithm assumes that the complete dataset fits in memory
and can be loaded into distributed matrices ``X`` and ``Y`` as described in
the tutorial :cite:p:`Schmid2010,Tu2014`.

A typical workflow is:

1. **Arrange snapshots.** Collect \(n+1\) snapshots and construct lagging
   and advanced matrices \(X\) and \(Y\) with spatial samples in rows and
   time samples in columns.

2. **Compute POD / SVD.** Run :func:`routines.svd(X)` to obtain
   ``U, s, Vh``. Use singular-value diagnostics (elbow method, optimal hard
   threshold, cross-validation) to choose a truncation rank \(r\)
   :cite:p:`GolubReinsch1970,Sirovich1987`.

3. **Form reduced operators.** Use :func:`routines.dot` and basic NumPy
   operations to build the reduced evolution matrix \(S\) of size
   \(r \times r\),

   .. math::

      S = U_r^\ast Y V_r \Sigma_r^{-1},

   where \(U_r\), \(V_r\) and \(\Sigma_r\) denote truncated factors.

4. **Eigenanalysis.** Compute eigenvalues and eigenvectors of \(S\) using
   :mod:`numpy.linalg` or :mod:`scipy.linalg`. Lift them back through
   ``U_r`` to obtain DMD modes and their temporal behaviour
   :cite:p:`Tu2014,Williams2015`.

5. **Mode selection and reconstruction.** Use energy criteria or
   sparsity-promoting regularisation (ridge, Lasso, elastic-net) to select
   physically relevant modes, then reconstruct approximations to the
   original data or forecast future states using the chosen subset
   :cite:p:`AskhamKutz2018,KutzMRDMD2016,BruntonSINDy2016`.

All large matrix operations in steps 2–3 are handled in distributed form by
ScaLAPACK through :mod:`scalapy`, while steps 4–5 typically operate on
small dense arrays.

Streaming DMD workflow
======================

Streaming DMD targets scenarios where the dataset is too large to store in
memory or when data arrive continuously. Instead of building ``X`` and
``Y`` explicitly, the algorithm maintains low-rank representations of the
correlation matrices and updates them as new snapshot pairs arrive
:cite:p:`Tu2016Streaming`.

In a distributed setting the high-level workflow is:

1. **Initialisation.** Create distributed correlation matrices (for example
   \(G_X \approx \sum x_k x_k^\top\) and \(H \approx \sum y_k x_k^\top\))
   as :class:`DistributedMatrix` instances.

2. **Online updates.** For each new pair of snapshots \((x_k, y_k)\),
   distribute them across the grid and update the correlations using
   :func:`scalapy.core.dot` and elementwise operations.

3. **Periodic POD update.** At configurable intervals, run
   :func:`routines.svd` on the correlation matrices to obtain an updated
   POD basis. This step mirrors the role of the SVD of ``X`` in full
   DMD, but operates on smaller matrices derived from accumulated
   statistics.

4. **Reduced evolution and modes.** Once the basis is updated, form the
   reduced evolution operator and compute DMD modes as in the full DMD
   workflow.

This online approach reduces memory requirements and enables DMD analysis
on streaming or evolving datasets, while still leveraging ScaLAPACK for
the expensive linear algebra operations.

Running locally versus on an HPC cluster
========================================

The same user code can run on a laptop or on a large HPC system. The main
differences are:

* **Number of MPI ranks.** On a laptop you might use 2–4 ranks; on a
  cluster you may use hundreds. The :class:`blacs.GridContext` should be
  chosen to have roughly equal numbers of rows and columns to maximise
  performance. For ``P`` ranks, a good starting point is to choose
  ``(p, q)`` such that ``p * q == P`` and ``p ≈ q``.

* **Block size.** Larger block sizes (32–256) usually yield better
  performance on modern architectures because they increase the size of
  local Level-3 BLAS calls. However, extremely large blocks can hurt load
  balancing for non-square matrices.

* **I/O strategy.** On clusters, parallel I/O (HDF5, parallel file systems)
  is essential for large datasets. :mod:`scalapy.hdf5utils` can help map
  between file-based layouts and distributed matrices.

* **Batching and windows.** For very long time series, consider running
  full DMD on sliding or hierarchical windows in time to capture different
  dynamical regimes without storing the entire dataset at once
  :cite:p:`KutzMRDMD2016`.

Putting it all together
=======================

The :doc:`tutorial` provides a step-by-step walkthrough on constructing a
distributed DMD pipeline with :mod:`scalapy`. The :doc:`examples` page
contains additional short scripts illustrating variations of these
workflows. For the underlying mathematical details and design choices, refer to the
internal Nanohmics technical notes on DMD algorithms and their
distributed-memory realisation with ScaLAPACK and scalapy
:cite:p:`TN2213_1,TN2213_2`.

References
==========

.. bibliography::
   :style: plain
   :cited:
