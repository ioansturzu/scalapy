"""
=======================================================
Blockcyclic Utilities (:mod:`~scalapy.blockcyclic`)
=======================================================

A set of utilities for calculating the packing in block cyclic matrix
distributions.

Routines
========

.. autosummary::
    :toctree: generated/

    numrc
    indices_rc

    num_blocks
    num_c_blocks
    num_lblocks
    num_c_lblocks
    partial_last_block
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
from mpi4py import MPI
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def ceildiv(x: int, y: int) -> int:
  """Return the ceiling of x / y using integer arithmetic."""
  return (int(x) - 1) // int(y) + 1


def pid_remap(p: int, p0: int, P: int) -> int:
  """Remap a process index by shifting the origin.

  Parameters
  ----------
  p : integer
      Original process index.
  p0 : integer
      New origin process index.
  P : integer
      Total number of processes.

  Returns
  -------
  index : integer
      Remapped index in the range [0, P).
  """
  return (p + P - p0) % P


def num_c_blocks(N: int, B: int) -> int:
  """Number of complete blocks globally.

  Parameters
  ----------
  N : integer
      Number of elements on the side.
  B : integer
      Block length.

  Returns
  -------
  num : integer
  """
  return int(N // B)


def num_blocks(N: int, B: int) -> int:
  """Total number of blocks globally (complete or not).

  Parameters
  ----------
  N : integer
      Number of elements on the side.
  B : integer
      Block length.

  Returns
  -------
  num : integer
  """
  return ceildiv(N, B)


def num_c_lblocks(N: int, B: int, p: int, P: int) -> int:
  """Number of complete blocks locally.

  Parameters
  ----------
  N : integer
      Number of elements on the side.
  B : integer
      Block length.
  p : integer
      Process index.
  P : integer
      Number of processes on the side.

  Returns
  -------
  num : integer
  """
  nbc = num_c_blocks(N, B)
  return int(nbc // P) + int(1 if (nbc % P) > p else 0)


def num_lblocks(N: int, B: int, p: int, P: int) -> int:
  """Total number of local blocks.

  Parameters
  ----------
  N : integer
      Number of elements on the side.
  B : integer
      Block length.
  p : integer
      Process index.
  P : integer
      Number of processes on the side.

  Returns
  -------
  num : integer
  """
  nb = num_blocks(N, B)
  return int(nb // P) + int(1 if (nb % P) > p else 0)


def partial_last_block(N: int, B: int, p: int, P: int) -> bool:
  """Determine whether the last local block is partial.

  Parameters
  ----------
  N : integer
      Number of elements on the side.
  B : integer
      Block length.
  p : integer
      Process index.
  P : integer
      Number of processes on the side.

  Returns
  -------
  partial : bool
  """
  return (N % B > 0) and (num_c_blocks(N, B) % P == p)


def numrc(N: int, B: int, p: int, P: int) -> int:
  """Number of rows/columns of the global array local to a process.

  Parameters
  ----------
  N : integer
      Number of elements on the side.
  B : integer
      Block length.
  p : integer
      Process index.
  P : integer
      Number of processes on the side.

  Returns
  -------
  num : integer

  Examples
  --------
  >>> numrc(5, 2, 0, 2)
  3
  >>> numrc(5, 2, 1, 2)
  2
  """
  nbp = num_c_lblocks(N, B, p, P)
  n = nbp * B

  if partial_last_block(N, B, p, P):
    n += N % B

  return n


def indices_rc(N: int, B: int, p: int, P: int) -> NDArray[np.int_]:
  """Indices of the global array that are local to a process.

  Parameters
  ----------
  N : integer
      Number of elements on the side.
  B : integer
      Block length.
  p : integer
      Process index.
  P : integer
      Number of processes on the side.

  Returns
  -------
  indices : np.ndarray
      One-dimensional array of integer indices local to this process.

  Examples
  --------
  Short example:

  >>> indices_rc(5, 2, 0, 2)
  np.array([0, 1, 4])

  >>> indices_rc(5, 2, 1, 2)
  np.array([2, 3])
  """
  nt = numrc(N, B, p, P)
  nb = num_c_lblocks(N, B, p, P)

  ind: NDArray[np.int_] = np.zeros(nt, dtype="int")

  ind[: (nb * B)] = (
    (np.arange(nb)[:, np.newaxis] * P + p) * B
    + np.arange(B)[np.newaxis, :]
  ).flatten()

  if nb * B < nt:
    ind[(nb * B) :] = (nb * P + p) * B + np.arange(nt - nb * B)

  return ind


def localize_indices(
  global_indices: Sequence[int] | NDArray[np.integer[Any]],
  B: int,
  P: int,
) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
  """Map global indices to (rank, local index) pairs in a block-cyclic layout.

  Parameters
  ----------
  global_indices : integer-valued array-like
      Array of global indices.
  B : integer
      Block length.
  P : integer
      Number of processes on the side.

  Returns
  -------
  rank : integer-valued array
      Array of ranks (between 0 and P - 1).
  local_indices : integer-valued array
      Array of local indices.
  """
  indices_array = np.array(global_indices)
  assert np.issubdtype(indices_array.dtype, np.integer)
  assert np.all(indices_array >= 0)
  assert B > 0
  assert P > 0

  t = indices_array // B
  u = t // P
  ranks = t - u * P
  local_indices = indices_array + B * (u - t)

  return ranks, local_indices


def mpi_readmatrix(
  fname: str,
  comm: MPI.Comm,
  gshape: tuple[int, int],
  dtype: Any,
  blocksize: tuple[int, int],
  process_grid: tuple[int, int],
  order: str = "F",
  displacement: int = 0,
) -> NDArray[Any]:
  """Distribute a block cyclic matrix read from a file using MPI-IO.

  The ``order`` flag specifies in which order (either C or Fortran) the array is
  stored on disk. The returned ``local_array`` uses the same memory order.

  Parameters
  ----------
  fname : string
      Name of file to read.
  comm : mpi4py.MPI.Comm
      MPI communicator to use. Must match the one used by BLACS (if using
      ScaLAPACK).
  gshape : (nrows, ncols)
      Shape of the global matrix.
  dtype :
      NumPy data type corresponding to the matrix elements.
  blocksize : (blockrows, blockcols)
      Blocking size for distribution.
  process_grid : (prows, pcols)
      Shape of the process grid. Must have the same total size as
      ``comm.Get_size()``, and match the BLACS grid (if using ScaLAPACK).
  order : {'F', 'C'}, optional
      Storage order of the matrix on disk: 'F' (Fortran/column major) or
      'C' (C/row major). Defaults to Fortran order.
  displacement : integer, optional
      Displacement from the start of the file, in bytes. The first
      ``displacement`` bytes are ignored.

  Returns
  -------
  local_array : np.ndarray
      The section of the global array local to this process.
  """
  if dtype not in _typemap:
    raise Exception("Unsupported type.")

  mpitype = _typemap[dtype]

  if order not in ["F", "C"]:
    raise Exception("Order must be 'F' (Fortran) or 'C'")

  mpiorder = MPI.ORDER_FORTRAN if order == "F" else MPI.ORDER_C

  rank = comm.Get_rank()
  size = comm.Get_size()

  if size != process_grid[0] * process_grid[1]:
    raise Exception("MPI size does not match process grid.")

  darr = mpitype.Create_darray(
    size,
    rank,
    gshape,
    [MPI.DISTRIBUTE_CYCLIC, MPI.DISTRIBUTE_CYCLIC],
    blocksize,
    process_grid,
    mpiorder,
  )
  darr.Commit()

  process_position = (
    int(rank // process_grid[1]),
    int(rank % process_grid[1]),
  )
  lshape = tuple(
    map(numrc, gshape, blocksize, process_position, process_grid)
  )

  if lshape[0] * lshape[1] != darr.Get_size() // mpitype.Get_size():
    raise Exception("Strange mismatch in local shape size.")

  local_array: NDArray[Any] = np.empty(lshape, dtype=dtype, order=order)

  f_handle = MPI.File.Open(comm, fname, MPI.MODE_RDONLY)
  try:
    f_handle.Set_view(displacement, mpitype, darr, "native")
    f_handle.Read_all(local_array)
  finally:
    f_handle.Close()

  return local_array


def mpi_writematrix(
  fname: str,
  local_array: NDArray[Any],
  comm: MPI.Comm,
  gshape: tuple[int, int],
  dtype: Any,
  blocksize: tuple[int, int],
  process_grid: tuple[int, int],
  order: str = "F",
  displacement: int = 0,
) -> None:
  """Write a block cyclic distributed matrix to a file using MPI-IO.

  The ``order`` flag specifies in which order (either C or Fortran) the array
  is written to disk. The input ``local_array`` must use the same memory order.

  Parameters
  ----------
  fname : string
      Name of file to write.
  local_array : np.ndarray
      Local block-cyclic portion of the global array.
  comm : mpi4py.MPI.Comm
      MPI communicator to use. Must match the one used by BLACS (if using
      ScaLAPACK).
  gshape : (nrows, ncols)
      Shape of the global matrix.
  dtype :
      NumPy data type corresponding to the matrix elements.
  blocksize : (blockrows, blockcols)
      Blocking size for distribution.
  process_grid : (prows, pcols)
      Shape of the process grid. Must have the same total size as
      ``comm.Get_size()``, and match the BLACS grid (if using ScaLAPACK).
  order : {'F', 'C'}, optional
      Storage order for the matrix on disk: 'F' (Fortran/column major) or
      'C' (C/row major). Defaults to Fortran order.
  displacement : integer, optional
      Displacement from the start of the file, in bytes. The first
      ``displacement`` bytes are ignored.
  """
  if dtype not in _typemap:
    raise Exception("Unsupported type.")

  mpitype = _typemap[dtype]

  if order not in ["F", "C"]:
    raise Exception("Order must be 'F' (Fortran) or 'C'")

  mpiorder = MPI.ORDER_FORTRAN if order == "F" else MPI.ORDER_C

  rank = comm.Get_rank()
  size = comm.Get_size()

  if size != process_grid[0] * process_grid[1]:
    raise Exception("MPI size does not match process grid.")

  darr = mpitype.Create_darray(
    size,
    rank,
    gshape,
    [MPI.DISTRIBUTE_CYCLIC, MPI.DISTRIBUTE_CYCLIC],
    blocksize,
    process_grid,
    mpiorder,
  )
  darr.Commit()

  if local_array.size != darr.Get_size() // mpitype.Get_size():
    raise Exception(
      "Local array size is not consistent with array description."
    )

  filelength = displacement + gshape[0] * gshape[1]
  logger.debug("Required file length: %d, darray size: %d", filelength, darr.Get_size())

  f_handle = MPI.File.Open(comm, fname, MPI.MODE_RDWR | MPI.MODE_CREATE)
  try:
    f_handle.Preallocate(filelength)
    f_handle.Set_view(displacement, mpitype, darr, "native")
    f_handle.Write_all(local_array)
  finally:
    f_handle.Close()
