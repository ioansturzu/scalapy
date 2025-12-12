========
Examples
========

This page contains short, self‑contained examples showing how to combine
the :mod:`scalapy` building blocks into common workflows. The examples
assume that Python is executed under MPI, for instance with::

  mpirun -np 4 python your_script.py

and that :mod:`mpi4py` and :mod:`scalapy` are importable.

Example 1 – Minimal full DMD on random data
===========================================

This example mirrors the full DMD algorithm described in the DMD technical
note, but uses a synthetic dataset so that it runs anywhere.

.. code-block:: python

  from mpi4py import MPI
  import numpy as np

  from scalapy import blacs, core, routines as rt

  def main():
      comm = MPI.COMM_WORLD

      # 2x2 grid for 4 ranks
      grid = blacs.GridContext((2, 2), comm=comm)

      m, n_snapshots = 4000, 401
      n = n_snapshots - 1

      # Synthetic data: each column is a snapshot
      snapshots = np.random.randn(m, n_snapshots)

      with core.shape_context(block_shape=(64, 64), context=grid):
          X = core.fromnumpy(snapshots[:, :-1])
          Y = core.fromnumpy(snapshots[:, 1:])

          # Distributed POD (compact SVD)
          U, s, Vh = rt.svd(X, full_matrices=False)

          # Simple truncation rule: keep modes containing 99% of the energy
          cumulative_energy = np.cumsum(s**2) / np.sum(s**2)
          r = int(np.searchsorted(cumulative_energy, 0.99)) + 1

          U_r = U[:, :r]
          s_r = s[:r]
          Vh_r = Vh[:r, :]

          # Reduced evolution matrix S
          YV = rt.dot(Y, Vh_r.T.conj())
          S = rt.dot(U_r.T.conj(), YV).numpy()
          S = S @ np.diag(1.0 / s_r)

      # Eigendecomposition on a single rank
      if comm.rank == 0:
          eigvals, eigvecs = np.linalg.eig(S)
          print(f"Computed {len(eigvals)} DMD eigenvalues.")

  if __name__ == "__main__":
      main()

Key points:

* All heavy linear algebra on large arrays is done in distributed form via
  :mod:`scalapy` and ScaLAPACK (SVD and matrix products).
* Only the reduced matrices of size ``r x r`` are gathered as NumPy arrays.
* The code structure follows the sequence described for full DMD in the
  technical note.

Example 2 – Working with on‑disk datasets
=========================================

For real applications, snapshot data is typically loaded from files
produced by simulations or experiments. When the full dataset does not fit
in the memory of a single rank, it must be read in distributed form.

The basic pattern is:

1. Each rank reads its own portion of the dataset (for example using HDF5
   hyperslabs).
2. The local portion is assembled into a global distributed matrix using
   :class:`core.DistributedMatrix` and block assignment, or using a helper
   in :mod:`scalapy.hdf5utils` if available.
3. Computations proceed exactly as in the in‑memory examples.

A schematic example using per‑rank NumPy I/O::

  import numpy as np
  from mpi4py import MPI
  from scalapy import blacs, core, routines as rt

  comm = MPI.COMM_WORLD
  grid = blacs.GridContext((2, 2), comm=comm)

  # Imagine each rank has a local chunk of rows from a huge data file
  local_snapshots = np.load(f"snapshots_rank{comm.rank}.npy")

  with core.shape_context(block_shape=(64, 64), context=grid):
      # Create an empty distributed matrix and fill local blocks
      m_global, n_snapshots = ...  # known metadata
      X = core.DistributedMatrix((m_global, n_snapshots - 1))

      # Compute the global index range covered by this rank
      i0, i1 = X.global_row_range  # hypothetical helper attributes
      X.local_array[:, :] = local_snapshots[i0:i1, :-1]

      # Continue as in Example 1:
      U, s, Vh = rt.svd(X, full_matrices=False)
      ...

The precise mechanics of loading per‑rank data depend on how the data is
stored. The important point is that only the distributed matrix must match
the ScaLAPACK block‑cyclic layout; :mod:`scalapy` translates between that
layout and local NumPy arrays.

Example 3 – Sketch of streaming DMD
===================================

Streaming DMD maintains a low‑rank representation of the data that is
updated as new snapshots arrive, significantly reducing the memory
footprint. It is particularly attractive for real‑time processing or for
systems whose dynamics evolve over time.

Below is a skeleton that illustrates how one might organise an MPI program
for streaming DMD using :mod:`scalapy` for the heavy linear algebra::

  from mpi4py import MPI
  import numpy as np

  from scalapy import blacs, core, routines as rt

  def update_correlations(H, Gx, x, y):
      # H ≈ sum y_k x_k^T,  Gx ≈ sum x_k x_k^T
      H += rt.dot(y, x.T.conj())
      Gx += rt.dot(x, x.T.conj())

  def recompute_basis(Gx, rank):
      # POD of the correlation matrix (small, distributed)
      U, s, _ = rt.svd(Gx, full_matrices=False)
      U_r = U[:, :rank]
      s_r = s[:rank]
      return U_r, s_r

  def main():
      comm = MPI.COMM_WORLD
      grid = blacs.GridContext((2, 2), comm=comm)

      with core.shape_context(block_shape=(64, 64), context=grid):
          # Initialise small distributed correlation matrices
          m = 20_000
          H = core.DistributedMatrix((m, m))
          Gx = core.DistributedMatrix((m, m))

          basis, singvals = None, None

          for k, (x_local, y_local) in enumerate(stream_snapshots()):
              x = core.fromnumpy(x_local)
              y = core.fromnumpy(y_local)

              update_correlations(H, Gx, x, y)

              if k % 100 == 0:
                  basis, singvals = recompute_basis(Gx, rank=50)

          # Once finished, build reduced operators and modes as in full DMD.

  if __name__ == "__main__":
      main()

The functions :func:`update_correlations` and :func:`recompute_basis`
mirror the correlation‑based description of streaming DMD in the technical
note. The update loop itself is application‑dependent: snapshots may arrive
from simulation output, sensors, or an existing file stream.

Where to go next
================

* :doc:`tutorial` gives a narrative, step‑by‑step walkthrough of the full
  DMD workflow.
* :doc:`user_guide` summarises concepts and typical workflows, including
  guidance on grid and block sizes and rank‑truncation strategies.
