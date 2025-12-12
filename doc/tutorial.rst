========
Tutorial
========

This tutorial gives a hands-on introduction to using :mod:`scalapy` for
large-scale dense linear algebra, with a focus on Dynamic Mode
Decomposition (DMD) workflows on distributed memory systems
:cite:p:`Schmid2010,Tu2014`.

The examples assume:

* Python is launched under MPI, for example::

    mpirun -np 4 python tutorial_dmd.py

* :mod:`mpi4py` is installed and importable.
* :mod:`scalapy` is installed and linked against an MPI implementation and ScaLAPACK.
* The global communicator is :data:`MPI.COMM_WORLD`.

If you are new to DMD, a short overview is given in :ref:`tutorial-dmd-overview`
below; full details are in the technical notes referenced at the end of the
page and the references listed below.

.. _tutorial-dmd-overview:

DMD in one page
===============

Dynamic Mode Decomposition is a data-driven method that approximates the
Koopman operator associated with a nonlinear dynamical system by a finite
linear evolution operator acting on snapshot data :cite:p:`Schmid2010,Tu2014,Williams2015`.
It can be interpreted as a finite-dimensional approximation of the Koopman
operator :cite:p:`Koopman1931`.

Given \(m\) spatial degrees of freedom and \(n+1\) time snapshots
\(\{x_1, \dots, x_{n+1}\}\), with each snapshot \(x_j \in \mathbb{R}^m\), the
data are arranged into two matrices

.. math::

   X = [x_1, \dots, x_n], \qquad
   Y = [x_2, \dots, x_{n+1}],

and one seeks a linear operator \(A\) such that

.. math::

   Y \approx A X.

A standard full DMD algorithm proceeds as follows :cite:p:`Tu2014,Schmid2010`.

1. Compute a compact SVD of \(X\),

   .. math::

      X = U \Sigma V^\top,

   and optionally truncate to rank \(r\) based on singular-value diagnostics
   (elbow method, optimal hard thresholding, cross-validation, etc.)
   :cite:p:`GolubReinsch1970,Sirovich1987`.

2. Form the reduced evolution matrix

   .. math::

      S = U^\top Y V \Sigma^{-1},

   which lives in \(\mathbb{R}^{r \times r}\).

3. Compute the eigenvalues and eigenvectors of \(S\). These give the DMD
   eigenvalues (temporal behavior) and the DMD modes (spatial structures)
   after lifting back to the full space.

The streaming / online DMD algorithm follows the same conceptual idea but
updates low-dimensional quantities incrementally as new snapshots arrive,
making it suitable for real-time or memory-constrained settings
:cite:p:`Tu2016Streaming`.

In this tutorial we concentrate on using :mod:`scalapy` to implement the
linear-algebra components of such workflows.

Setting up MPI and the process grid
===================================

ScaLAPACK distributes matrices over a 2-D process grid using a block-cyclic
layout. Each MPI rank holds a subset of blocks, and collective operations
are expressed in terms of this grid.

:mod:`scalapy` exposes this via :class:`scalapy.blacs.GridContext` and the
:func:`scalapy.core.shape_context` helper.

A minimal setup looks like this::

  from mpi4py import MPI
  from scalapy import blacs, core

  # Global communicator (typically all ranks)
  comm = MPI.COMM_WORLD

  # Build a 2x2 process grid for 4 ranks.
  # For other sizes choose an approximately square grid, e.g. (p, q)
  # with p * q == comm.Get_size().
  grid = blacs.GridContext((2, 2), comm=comm)

  # Set default grid and block shape for DistributedMatrix instances
  with core.shape_context(block_shape=(64, 64), context=grid):
      # All DistributedMatrix operations inside this block will
      # use the 2x2 grid and 64x64 blocks.
      ...

The :func:`~scalapy.core.shape_context` context manager configures a default
process grid and block shape. Inside the context, calls such as
:func:`scalapy.core.fromnumpy` or :class:`scalapy.core.DistributedMatrix`
use this configuration and automatically create ScaLAPACK-compatible
distributed matrices.

Creating a distributed snapshot matrix
======================================

Assume we have a local dense matrix of snapshots of shape ``(m, n+1)``,
with rows corresponding to spatial samples and columns to time samples as
described above.

Within the MPI / grid setup::

  import numpy as np
  from scalapy import core

  m, n_snapshots = 20_000, 801  # m spatial, n+1 time samples
  n = n_snapshots - 1

  # For a tutorial we generate synthetic data.
  # In practice, load the same global array on all ranks or broadcast it.
  snapshots = np.random.randn(m, n_snapshots)

  with core.shape_context(block_shape=(64, 64), context=grid):
      # Lagging and advanced matrices X and Y
      X = core.fromnumpy(snapshots[:, :-1])
      Y = core.fromnumpy(snapshots[:, 1:])

The :func:`~scalapy.core.fromnumpy` function takes a NumPy array in standard
column-major layout and returns a :class:`~scalapy.core.DistributedMatrix`
backed by a ScaLAPACK array distributed according to the current
:class:`~scalapy.blacs.GridContext`. The original NumPy array is not
modified by later operations on the distributed matrix.

Computing a distributed SVD (POD)
=================================

The full DMD algorithm begins with a Proper Orthogonal Decomposition (POD),
which is just the compact SVD of \(X\) :cite:p:`GolubReinsch1970,Sirovich1987`.

Using :mod:`scalapy.routines`::

  from scalapy import routines as rt

  with core.shape_context(block_shape=(64, 64), context=grid):
      U, s, Vh = rt.svd(X, full_matrices=False)

The result is:

* ``U`` – distributed :class:`~scalapy.core.DistributedMatrix` with shape ``(m, r)``.
* ``s`` – 1-D NumPy array of singular values (length ``r``).
* ``Vh`` – distributed matrix with shape ``(r, n)`` containing the conjugate transpose of the right singular vectors.

Internally, :func:`scalapy.routines.svd` calls the ScaLAPACK routine
``PDGESVD`` on the distributed matrix managed by :mod:`scalapy`.

Choosing a truncation rank
--------------------------

The technical note describes several practical criteria for choosing a
truncation rank \(r\):

* Elbow method on the singular values.
* Optimal singular-value hard thresholding for noisy data.
* Cross-validation based on reconstruction error.
* Problem-specific heuristics such as a maximum condition number.

For a simple first run, you can keep all singular values or manually pick a
cut-off based on the relative energy of the leading modes.

Forming the reduced evolution matrix
====================================

Once ``U``, ``s`` and ``Vh`` are available, the reduced evolution matrix
\(S \in \mathbb{C}^{r \times r}\) is

.. math::

   S = U^\ast Y V \Sigma^{-1},

where \(\Sigma = \mathrm{diag}(s)\).

With :mod:`scalapy` this becomes::

  import numpy as np
  from scalapy import routines as rt

  # Assume U, s, Vh, X, Y are defined as above.
  r = len(s)  # or a smaller truncation rank

  # Truncate if desired
  U_r = U[:, :r]
  s_r = s[:r]
  Vh_r = Vh[:r, :]

  # Σ^{-1} as a local diagonal matrix
  sigma_inv = np.diag(1.0 / s_r)

  # All dot products are distributed and call ScaLAPACK under the hood
  YV = rt.dot(Y, Vh_r.T.conj())
  S = rt.dot(U_r.T.conj(), YV)

  # Apply Σ^{-1} on the right in local memory
  # S is small (r x r) and typically gathered on all ranks by .numpy()
  S_local = S.numpy() @ sigma_inv

The :func:`~scalapy.routines.dot` function performs distributed matrix-matrix
products using Level-3 BLAS routines such as ``PDGEMM`` on the underlying
ScaLAPACK arrays.

Eigenvalues, modes and reconstruction
=====================================

After forming ``S_local`` as a standard dense array, we can use any
single-process eigenvalue routine (for example :func:`numpy.linalg.eig`
or :func:`scipy.linalg.eig`) to obtain eigenvalues and eigenvectors::

  import numpy.linalg as nla

  eigvals, eigvecs = nla.eig(S_local)

The DMD modes are then obtained by lifting the eigenvectors back through
``U_r``. The technical note discusses several equivalent formulations and
their energy interpretations :cite:p:`Tu2014,Williams2015`.

A typical expression is

.. math::

   \Phi = U_r W,

where the columns of \(W\) are the eigenvectors of \(S\). DMD amplitudes can
be obtained by solving a small least-squares problem for a reference
snapshot, possibly including regularisation (ridge, Lasso, elastic-net
variants) :cite:p:`AskhamKutz2018,KutzMRDMD2016,BruntonSINDy2016`.

In practice this part is often implemented on a single rank once the
low-dimensional quantities have been gathered as NumPy arrays.

Streaming DMD sketch
====================

Streaming (online) DMD is an algorithm that updates the POD basis and DMD
modes incrementally as new snapshots arrive, without storing the full data
matrix :cite:p:`Tu2016Streaming`. It works by maintaining low-rank factors for
correlation matrices and periodically recomputing a POD to control
numerical stability.

A high-level structure for a distributed streaming DMD implementation is:

1. Initialise small correlation matrices and counters on all ranks.
2. For each new pair of snapshots \((x_k, y_k)\):

   * Broadcast or distribute the new columns using :func:`core.fromnumpy`  or :func:`core.array`.
   * Update distributed correlation matrices using :func:`~scalapy.core.dot` or elementwise operations on :class:`~scalapy.core.DistributedMatrix`.
   * Periodically compute an updated POD by calling :func:`rt.svd` on the accumulated correlation matrices rather than the full data matrix.

3. Recompute the reduced evolution matrix and its eigendecomposition when
   the basis has changed sufficiently.

Even though the algorithmic details differ from full DMD, the building
blocks in :mod:`scalapy.core` and :mod:`scalapy.routines` are the same:
distributed SVD, matrix products, and small dense eigendecompositions.

Next steps
==========

* Explore :doc:`user_guide` for a more systematic discussion of concepts and
  workflows.
* See :doc:`examples` for additional, self-contained usage examples.
* Two internal Nanohmics technical notes :cite:p:`TN2213_1,TN2213_2` contain full mathematical details on DMD algorithms, rank selection strategies, and energy diagnostics.

References
==========

.. bibliography::
   :style: plain
   :cited:
