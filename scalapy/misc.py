"""Utilities for checking the MPI (Message Passing Interface) environment."""

import mpi4py


def assert_mpi_env(size: int) -> None:
  """Assert that the MPI environment has the expected number of processes.

  Parameters
  ----------
  size:
    Expected MPI process count.
  """
  mpi_comm = mpi4py.MPI.COMM_WORLD
  _ = mpi_comm.rank  # Access rank to fully initialize communicator if needed.
  mpi_size = mpi_comm.size

  if mpi_size != size:
    raise RuntimeError(
      f"MPI context size mismatch: {mpi_size} (ctx) {size} (req)."
    )
