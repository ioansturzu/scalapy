from __future__ import annotations

"""
===========================================
Core (:mod:`scalapy.core`)
===========================================

.. currentmodule:: scalapy.core

This module contains the core of `scalapy`: a set of routines and classes to
describe the distribution of MPI processes involved in the computation, and
interface with BLACS (Basic Linear Algebra Communication Subprograms); and a
class which holds a block cyclic distributed matrix for computation.

Routines
========

.. autosummary::
    :toctree: generated/

    initmpi


Classes
=======

.. autosummary::
    :toctree: generated/

    ProcessContext
    DistributedMatrix
    ScalapyException
    ScalapackException

"""

import logging
import sys
from contextlib import contextmanager
from numbers import Number
from typing import Any, Callable, Dict, Iterable, Iterator, Optional, Sequence, Tuple, Union

import numpy as np
from mpi4py import MPI
from scipy import sparse

from . import blockcyclic
from . import mpi3util
from . import lowlevel as ll
from .blacs import GridContext
from .util import real_equiv, complex_equiv

# Type aliases
Shape2D = Tuple[int, int]
IntermediateFn = Callable[[np.ndarray], np.ndarray]

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Provide a module alias so core.DistributedMatrix works inside this module.
core = sys.modules[__name__]


class ScalapyException(Exception):
  """Error in scalapy."""
  pass


class ScalapackException(Exception):
  """Error in Scalapack interface."""
  pass


default_grid_context: GridContext = GridContext()
default_block_shape: Shape2D = (32, 32)

# Map numpy dtype or type into MPI datatype
_typemap_base: Dict[Any, MPI.Datatype] = {
  np.int32: MPI.INT,
  np.float32: MPI.FLOAT,
  np.float64: MPI.DOUBLE,
  np.complex64: MPI.COMPLEX,
  np.complex128: MPI.COMPLEX16,
}
typemap: Dict[Any, MPI.Datatype] = {
  **_typemap_base,
  **{np.dtype(k): v for k, v in _typemap_base.items()},
}


def _chk_2d_size(shape: Sequence[int], positive: bool = True) -> bool:
  """Check that the shape describes a valid 2D grid.

  Zero shape is not allowed when positive is True.
  """
  if len(shape) != 2:
    return False

  if positive:
    if shape[0] <= 0 or shape[1] <= 0:
      return False
  else:
    if shape[0] < 0 or shape[1] < 0:
      return False

  return True


@contextmanager
def shape_context(
  context: Optional[GridContext] = None,
  block_shape: Optional[Shape2D] = None,
) -> Iterator[None]:
  """Temporarily set the default context for Scalapack matrix distribution.

  Parameters
  ----------
  context : GridContext, optional
    Process grid context to work with.
  block_shape : tuple, optional
    Matrix block size as a pair of integers.
  """
  global default_grid_context, default_block_shape

  prev_context = default_grid_context
  prev_bs = default_block_shape
  if context is not None:
    default_grid_context = context
  if block_shape is not None:
    default_block_shape = tuple(block_shape)
  try:
    yield None
  finally:
    default_grid_context = prev_context
    default_block_shape = prev_bs


def create_1d_comm_group(context: GridContext, dim: int) -> MPI.Comm:
  """Assemble all MPI processes along a dimension into a communicator.

  Parameters
  ----------
  context : GridContext
    The context specifying the process grid.
  dim : int
    Dimension to assemble along (0 for rows, 1 for columns).

  Returns
  -------
  MPI.Comm
    The resulting communicator.
  """
  pos = context.pos
  comm = context.comm
  if dim == 0:
    ix = pos[0], slice(None)
  else:
    ix = slice(None), pos[1]
  ranks = context.rank_grid[ix]
  return comm.Create_group(comm.group.Incl(ranks))


class MatrixLikeAlgebra:
  """Algebraic interface for matrix-like objects."""

  def copy(self) -> MatrixLikeAlgebra:
    """Return a copy of this matrix."""
    raise NotImplementedError

  def __iadd__(self, other: Any) -> MatrixLikeAlgebra:
    raise NotImplementedError

  def __add__(self, other: Any) -> MatrixLikeAlgebra:
    result = self.copy()
    result.__iadd__(other)
    return result

  __radd__ = __add__

  def __isub__(self, other: Any) -> MatrixLikeAlgebra:
    raise NotImplementedError

  def __neg__(self) -> MatrixLikeAlgebra:
    raise NotImplementedError

  def __sub__(self, other: Any) -> MatrixLikeAlgebra:
    result = self.copy()
    result.__isub__(other)
    return result

  def __rsub__(self, other: Any) -> MatrixLikeAlgebra:
    result = self.__neg__()
    result.__iadd__(other)
    return result

  def __imul__(self, other: Any) -> MatrixLikeAlgebra:
    raise NotImplementedError

  def __mul__(self, other: Any) -> MatrixLikeAlgebra:
    result = self.copy()
    result.__imul__(other)
    return result

  __rmul__ = __mul__

  def __itruediv__(self, other: Any) -> MatrixLikeAlgebra:
    raise NotImplementedError

  def __truediv__(self, other: Any) -> MatrixLikeAlgebra:
    result = self.copy()
    result.__itruediv__(other)
    return result

  def __rtruediv__(self, other: Any) -> MatrixLikeAlgebra:
    raise NotImplementedError


def array(source: Any, rank: Optional[int] = None) -> DistributedMatrix:
  """Convert input to a distributed matrix.

  Parameters
  ----------
  source
    The source object.
  rank : int, optional
    Indicates that the input is only available in the process
    specified by this rank.

  Returns
  -------
  DistributedMatrix
    The resulting distributed matrix.
  """
  comm = default_grid_context.comm
  if rank is None:
    source_type = type(source)
  else:
    source_type = comm.bcast(type(source), rank)

  if issubclass(source_type, DistributedMatrix):
    if rank is not None:
      raise ValueError(f"input is distributed and rank is not None: rank={rank}")
    if (
      source.context == default_grid_context
      and source.block_shape == default_block_shape
    ):
      return source.copy()
    if source.context.comm is comm:
      return source.redistribute(
        block_shape=default_block_shape,
        context=default_grid_context,
      )
    raise ValueError(
      "the input (distributed matrix) is associated with a different comm "
      f"{source.context.comm} vs default (assumed) comm {comm}"
    )

  if issubclass(source_type, sparse.csr_matrix):
    return fromsparse_csr(source, rank=rank)

  if rank is None or default_grid_context.comm.rank == rank:
    source = np.asanyarray(source)
  return fromnumpy(source, rank=rank)


def empty(shape: Sequence[int], **kwargs: Any) -> DistributedMatrix:
  """Create an empty distributed matrix.

  Parameters
  ----------
  shape : tuple
    Matrix shape.
  kwargs
    Other arguments to pass to the constructor.

  Returns
  -------
  DistributedMatrix
    The resulting distributed matrix.
  """
  return DistributedMatrix(shape, **kwargs)


def empty_like(mat: DistributedMatrix, **kwargs: Any) -> DistributedMatrix:
  """Create an empty distributed matrix derived from the input.

  Parameters
  ----------
  mat : DistributedMatrix
    The matrix to derive from.
  kwargs
    Matrix parameters to update.

  Returns
  -------
  DistributedMatrix
    The derived matrix.
  """
  derived: Dict[str, Any] = {
    "shape": mat.shape,
    "dtype": mat.dtype,
    "block_shape": mat.block_shape,
    "context": mat.context,
  }
  derived.update(kwargs)
  return DistributedMatrix(**derived)


def zeros(shape: Sequence[int], **kwargs: Any) -> DistributedMatrix:
  """Create a distributed matrix filled with zeros."""
  result = empty(shape, **kwargs)
  result.local_array[:] = 0
  return result


def zeros_like(mat: DistributedMatrix, **kwargs: Any) -> DistributedMatrix:
  """Create a zero-filled distributed matrix derived from the input."""
  result = empty_like(mat, **kwargs)
  result.local_array[:] = 0
  return result


def transpose(mat: DistributedMatrix, hconj: bool = False) -> DistributedMatrix:
  """Transpose a distributed matrix.

  Parameters
  ----------
  mat : DistributedMatrix
    The matrix to transpose.
  hconj : bool
    If True, perform Hermitian conjugation (transpose of complex-conjugate).

  Returns
  -------
  DistributedMatrix
    The resulting transposed matrix.
  """
  result = empty_like(mat, shape=mat.shape[::-1])
  args: list[Any] = [*result.shape, 1.0, mat, 0.0, result]
  call_table = {
    ("S", False): (ll.pstran, args),
    ("D", False): (ll.pdtran, args),
    ("S", True): (ll.pstran, args),
    ("D", True): (ll.pdtran, args),
    ("C", False): (ll.pctranu, args),
    ("Z", False): (ll.pztranu, args),
    ("C", True): (ll.pctranc, args),
    ("Z", True): (ll.pztranc, args),
  }
  func, call_args = call_table[mat.sc_dtype, hconj]
  func(*call_args)
  return result


def conj(mat: DistributedMatrix) -> DistributedMatrix:
  """Compute the complex conjugate of a matrix."""
  result = empty_like(mat)
  result.local_array[:] = mat.local_array.conj()
  return result


def hconj(mat: DistributedMatrix) -> DistributedMatrix:
  """Compute the Hermitian conjugate of a matrix."""
  return transpose(mat, hconj=True)


def eye(
  n: int,
  m: Optional[int] = None,
  k: int = 0,
  **kwargs: Any,
) -> DistributedMatrix:
  """Create a matrix with ones on a diagonal and zeros elsewhere."""
  if m is None:
    m = n
  result = zeros((n, m), **kwargs)
  _, r, _, c = result.local_diagonal_indices(diagonal=k)
  result.local_array[r, c] = 1
  return result


def eye_like(
  mat: DistributedMatrix,
  k: int = 0,
  **kwargs: Any,
) -> DistributedMatrix:
  """Create a matrix similar to input with ones on a diagonal."""
  result = zeros_like(mat, **kwargs)
  _, r, _, c = result.local_diagonal_indices(diagonal=k)
  result.local_array[r, c] = 1
  return result


def identity(n: int, **kwargs: Any) -> DistributedMatrix:
  """Create an identity matrix of size n."""
  return eye(n, n, 0, **kwargs)


def identity_like(mat: DistributedMatrix, **kwargs: Any) -> DistributedMatrix:
  """Create an identity matrix similar to the input matrix."""
  return eye_like(mat, 0, **kwargs)


def absolute(
  mat: DistributedMatrix,
  out: Optional[DistributedMatrix] = None,
) -> DistributedMatrix:
  """Compute the absolute value of a distributed matrix."""
  if out is None:
    out = empty_like(mat, dtype=real_equiv(mat.dtype))
  else:
    mat.assert_same_distribution(out)
    if mat.shape != out.shape:
      raise ValueError(f"out.shape = {out.shape} != mat.shape = {mat.shape}")
  out.local_array[:] = np.absolute(mat.local_array)
  return out


def real(
  mat: DistributedMatrix,
  out: Optional[DistributedMatrix] = None,
) -> DistributedMatrix:
  """Extract the real part of a distributed matrix."""
  if out is None:
    out = empty_like(mat, dtype=real_equiv(mat.dtype))
  else:
    mat.assert_same_distribution(out)
    if mat.shape != out.shape:
      raise ValueError(f"out.shape = {out.shape} != mat.shape = {mat.shape}")
  out.local_array[:] = np.real(mat.local_array)
  return out


def imag(
  mat: DistributedMatrix,
  out: Optional[DistributedMatrix] = None,
) -> DistributedMatrix:
  """Extract the imaginary part of a distributed matrix."""
  if out is None:
    out = empty_like(mat, dtype=real_equiv(mat.dtype))
  else:
    mat.assert_same_distribution(out)
    if mat.shape != out.shape:
      raise ValueError(f"out.shape = {out.shape} != mat.shape = {mat.shape}")
  out.local_array[:] = np.imag(mat.local_array)
  return out


def real2complex(
  mat: DistributedMatrix,
  out: Optional[DistributedMatrix] = None,
) -> DistributedMatrix:
  """Convert a real distributed matrix to complex dtype."""
  cdtype = complex_equiv(mat.dtype)
  if out is None:
    out = empty_like(mat, dtype=cdtype)
  else:
    mat.assert_same_distribution(out)
    if mat.shape != out.shape:
      raise ValueError(f"out.shape = {out.shape} != mat.shape = {mat.shape}")
  out.local_array[:] = mat.local_array + mat.local_array * 0j
  return out


def hstack(
  tup: Sequence[Union[DistributedMatrix, np.ndarray]],
  out: Optional[DistributedMatrix] = None,
) -> DistributedMatrix:
  """Horizontally stack two matrices or a matrix and a column vector.

  Parameters
  ----------
  tup : tuple
    A pair of DistributedMatrix objects or a DistributedMatrix and a
    column vector (1D array).
  out : DistributedMatrix, optional
    Output matrix to write into.

  Returns
  -------
  DistributedMatrix
    The resulting matrix.
  """
  if len(tup) != 2:
    raise ValueError(f"{hstack.__name__} expects a 2-tuple of operands")

  A, B = tup
  ma, na = A.shape  # type: ignore[attr-defined]

  if getattr(B, "ndim", None) == 1:
    mb = B.shape[0]  # type: ignore[index]
    nb = 1
  elif getattr(B, "ndim", 0) > 1:
    mb, nb = B.shape  # type: ignore[misc]
  else:
    mb = nb = 0  # will be checked below

  if ma != mb:
    raise ValueError(f"shape mismatch: {ma} vs {mb} (expected equal)")

  if out is not None:
    if out.shape != (ma, na + nb):
      raise ValueError(
        f"out shape mismatch: {out.shape} vs {(ma, na + nb)} (expected equal)"
      )
    dtype = out.dtype
  else:
    dtype = A.dtype  # type: ignore[attr-defined]
    out = zeros((ma, na + nb), dtype=dtype)

  dmA = isinstance(A, core.DistributedMatrix)
  dmB = isinstance(B, core.DistributedMatrix)
  npB = isinstance(B, np.ndarray) and B.ndim == 1

  if dmA and dmB:
    out.local_array[:] = np.hstack(  # type: ignore[union-attr]
      (A.local_array[:], B.local_array[:]),  # type: ignore[union-attr]
      dtype=dtype,
    )
  elif dmA and npB:
    dB = distribute(np.reshape(B, (-1, 1)))
    out.local_array[:] = np.hstack(  # type: ignore[union-attr]
      (A.local_array[:], dB.local_array[:]),  # type: ignore[union-attr]
      dtype=dtype,
    )
  else:
    msg = (
      f" Unexpected input for function {hstack.__name__}. "
      "Fisrt element in tuple should be a DistributedMatrix"
    )
    logger.error(msg)
    sys.exit(1)

  return out  # type: ignore[return-value]


def vstack(
  tup: Sequence[Union[DistributedMatrix, np.ndarray]],
  out: Optional[DistributedMatrix] = None,
) -> DistributedMatrix:
  """Vertically stack two matrices or a matrix and a row vector.

  Parameters
  ----------
  tup : tuple
    A pair of DistributedMatrix objects or a DistributedMatrix and a
    row vector (1D array).
  out : DistributedMatrix, optional
    Output matrix to write into.

  Returns
  -------
  DistributedMatrix
    The resulting matrix.
  """
  if len(tup) != 2:
    raise ValueError(f"{vstack.__name__} expects a 2-tuple of operands")

  A, B = tup
  ma, na = A.shape  # type: ignore[attr-defined]

  if getattr(B, "ndim", None) == 1:
    nb = B.shape[0]  # type: ignore[index]
    mb = 1
  elif getattr(B, "ndim", 0) > 1:
    mb, nb = B.shape  # type: ignore[misc]
  else:
    mb = nb = 0

  if na != nb:
    raise ValueError(f"shape mismatch: {na} vs {nb} (expected equal)")

  if out is not None:
    if out.shape != (ma + mb, na):
      raise ValueError(
        f"out shape mismatch: {out.shape} vs {(ma + mb, na)} (expected equal)"
      )
    dtype = out.dtype
  else:
    dtype = A.dtype  # type: ignore[attr-defined]
    out = zeros((ma + mb, na), dtype=dtype)

  dmA = isinstance(A, core.DistributedMatrix)
  dmB = isinstance(B, core.DistributedMatrix)
  npB = isinstance(B, np.ndarray)

  if dmA and dmB:
    out.local_array[:] = np.vstack(  # type: ignore[union-attr]
      (A.local_array[:], B.local_array[:]),  # type: ignore[union-attr]
      dtype=dtype,
    )
  elif dmA and npB:
    dB = distribute(np.reshape(B, (1, -1)))
    out.local_array[:] = np.vstack(  # type: ignore[union-attr]
      (A.local_array[:], dB.local_array[:]),  # type: ignore[union-attr]
      dtype=dtype,
    )
  else:
    msg = (
      f" Unexpected input for function {hstack.__name__}. "
      "Fisrt element in tuple should be a DistributedMatrix"
    )
    logger.error(msg)
    sys.exit(1)

  return out  # type: ignore[return-value]


class DistributedMatrix(MatrixLikeAlgebra):
  r"""A matrix distributed over multiple MPI processes.

  Parameters
  ----------
  shape : sequence of int
    Size of the global matrix, e.g. ``[Nr, Nc]``.
  dtype : np.dtype, optional
    Datatype of the array.
  block_shape: sequence of int, optional
    Blocking size, packed as ``[Br, Bc]``. If ``None`` uses the default
    blocking (set via :func:`initmpi`).
  context : GridContext, optional
    The process context. If not set uses the default.

  Notes
  -----
  The type of the array must be specified with standard NumPy types. A
  DistributedMatrix has properties for fetching the equivalent MPI
  (:attr:`mpi_dtype`) and Scalapack (:attr:`sc_dtype`) types.
  """

  def __init__(
    self,
    shape: Sequence[int],
    dtype: Any = np.float64,
    block_shape: Optional[Shape2D] = None,
    context: Optional[GridContext] = None,
  ) -> None:
    """Initialise an empty DistributedMatrix."""
    if dtype not in list(typemap.keys()):
      raise Exception(f"dtype={dtype} not supported by Scalapack.")

    self._dtype = dtype

    if not _chk_2d_size(shape, positive=False):
      raise ScalapyException("Array global shape invalid.")

    self._global_shape = tuple(shape)

    if not default_block_shape and not block_shape:
      raise ScalapyException("No supplied or default blocksize.")

    block_shape_use = block_shape if block_shape is not None else default_block_shape
    if not _chk_2d_size(block_shape_use):
      raise ScalapyException("Block shape invalid.")
    self._block_shape = block_shape_use

    if not context and not default_grid_context:
      raise ScalapyException("No supplied or default context.")
    self._context = context if context is not None else default_grid_context

    self._loccal_empty = (
      self.local_shape[0] == 0 or self.local_shape[1] == 0
    )
    if self._loccal_empty:
      self._local_array = np.empty(1, dtype=dtype)
    else:
      self._local_array = np.empty(self.local_shape, order="F", dtype=dtype)

    self._mkdesc()
    self._mk_mpi_dtype()

  def __del__(self) -> None:
    try:
      self._free_mpi_dtype()
    except AttributeError:
      pass

  @property
  def local_array(self) -> np.ndarray:
    """Local block-cyclic segment of the matrix.

    The reference is read-only; the array contents can be modified in place.
    """
    if self._loccal_empty:
      return np.zeros(self.local_shape, order="F", dtype=self.dtype)
    return self._local_array

  @property
  def desc(self) -> np.ndarray:
    """Scalapack array descriptor as an integer array."""
    return self._desc.copy()

  @property
  def context(self) -> GridContext:
    """The process context of this matrix."""
    return self._context

  @property
  def dtype(self) -> Any:
    """The NumPy datatype of this matrix."""
    return self._dtype

  @property
  def mpi_dtype(self) -> MPI.Datatype:
    """The base MPI datatype."""
    return typemap[self.dtype]

  @property
  def sc_dtype(self) -> str:
    """The Scalapack type code as a character."""
    _sc_type = {
      np.int32: "I",
      np.float32: "S",
      np.float64: "D",
      np.complex64: "C",
      np.complex128: "Z",
      np.dtype("int32"): "I",
      np.dtype("float32"): "S",
      np.dtype("float64"): "D",
      np.dtype("complex64"): "C",
      np.dtype("complex128"): "Z",
    }
    return _sc_type[self.dtype]

  @property
  def shape(self) -> Shape2D:
    """Shape of the global matrix."""
    return self._global_shape  # type: ignore[return-value]

  @property
  def local_shape(self) -> Shape2D:
    """Shape of the local matrix."""
    lshape = tuple(
      map(
        blockcyclic.numrc,
        self.shape,
        self.block_shape,
        self.context.pos,
        self.context.shape,
      )
    )
    return tuple(lshape)  # type: ignore[return-value]

  @property
  def block_shape(self) -> Shape2D:
    """Block size for the matrix."""
    return self._block_shape  # type: ignore[return-value]

  def _mkdesc(self) -> None:
    """Create the Scalapack array descriptor."""
    self._desc = np.zeros(9, dtype=np.int32)
    self._desc[0] = 1
    self._desc[1] = self.context
    self._desc[2] = self.shape[0]
    self._desc[3] = self.shape[1]
    self._desc[4] = self.block_shape[0]
    self._desc[5] = self.block_shape[1]
    self._desc[6] = 0
    self._desc[7] = 0
    self._desc[8] = self.local_shape[0]

  def _mk_mpi_dtype(self) -> None:
    """Construct MPI datatypes for distributed array views."""
    if self.shape[0] == 0 or self.shape[1] == 0:
      self._darr_f = None
      self._darr_c = None
      self._darr_list: list[MPI.Datatype] = []
    else:
      rank = self.context.comm.rank
      size = self.context.comm.size

      self._darr_f = self.mpi_dtype.Create_darray(
        size,
        rank,
        self.shape,
        [MPI.DISTRIBUTE_CYCLIC, MPI.DISTRIBUTE_CYCLIC],
        self.block_shape,
        self.context.shape,
        MPI.ORDER_F,
      ).Commit()

      self._darr_c = self.mpi_dtype.Create_darray(
        size,
        rank,
        self.shape,
        [MPI.DISTRIBUTE_CYCLIC, MPI.DISTRIBUTE_CYCLIC],
        self.block_shape,
        self.context.shape,
        MPI.ORDER_C,
      ).Commit()

      self._darr_list = [
        self.mpi_dtype.Create_darray(
          size,
          ri,
          self.shape,
          [MPI.DISTRIBUTE_CYCLIC, MPI.DISTRIBUTE_CYCLIC],
          self.block_shape,
          self.context.shape,
          MPI.ORDER_F,
        ).Commit()
        for ri in range(size)
      ]

  def _free_mpi_dtype(self) -> None:
    for dtype in (self._darr_f, self._darr_c, *self._darr_list):
      if dtype:
        dtype.Free()

  def copy(self) -> DistributedMatrix:
    """Create a full copy of this DistributedMatrix."""
    cp = empty_like(self)
    cp.local_array[:] = self.local_array
    return cp

  def row_indices(self) -> np.ndarray:
    """Row indices of the global array that are local to this process."""
    return blockcyclic.indices_rc(
      self.shape[0],
      self.block_shape[0],
      self.context.pos[0],
      self.context.shape[0],
    )

  def col_indices(self) -> np.ndarray:
    """Column indices of the global array that are local to this process."""
    return blockcyclic.indices_rc(
      self.shape[1],
      self.block_shape[1],
      self.context.pos[1],
      self.context.shape[1],
    )

  def indices(self, full: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    r"""Return indices of elements stored in the local matrix.

    Parameters
    ----------
    full : bool, optional
      If False, return 1D index arrays (like NumPy ogrid). If True,
      return broadcasted 2D grids (like NumPy mgrid).
    """
    ri, ci = tuple(
      map(
        blockcyclic.indices_rc,
        self.shape,
        self.block_shape,
        self.context.pos,
        self.context.shape,
      )
    )

    ri = ri.reshape((-1, 1), order="F")
    ci = ci.reshape((1, -1), order="F")

    if full:
      ri, ci = np.broadcast_arrays(ri, ci)
      ri = np.asfortranarray(ri)
      ci = np.asfortranarray(ci)

    return ri, ci

  def local_diagonal_indices(
    self,
    diagonal: int = 0,
  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return indices of diagonal elements stored locally.

    Returns
    -------
    global_index, local_row_index, global_col_index, local_col_index
      Each is a 1D array describing diagonal entries stored locally.
    """
    ri, ci = tuple(
      map(
        blockcyclic.indices_rc,
        self.shape,
        self.block_shape,
        self.context.pos,
        self.context.shape,
      )
    )

    global_row_index = np.intersect1d(ri, ci - diagonal)
    global_col_index = global_row_index + diagonal

    rank, local_row_index = blockcyclic.localize_indices(
      global_row_index,
      self.block_shape[0],
      self.context.shape[0],
    )
    assert np.all(rank == self.context.pos[0])

    rank, local_col_index = blockcyclic.localize_indices(
      global_col_index,
      self.block_shape[1],
      self.context.shape[1],
    )
    assert np.all(rank == self.context.pos[1])

    return global_row_index, local_row_index, global_col_index, local_col_index

  def trace(self) -> Any:
    """Return the global matrix trace (on all ranks)."""
    _, r, _, c = self.local_diagonal_indices()
    ret = np.array(np.sum(self.local_array[r, c]))
    self.context.comm.Allreduce(ret.copy(), ret, MPI.SUM)
    return ret

  def _load_array(self, mat: np.ndarray) -> None:
    """Copy the local data out of a global dense array."""
    if self.shape[0] == 0 or self.shape[1] == 0:
      return
    self._darr_f.Pack(mat, self.local_array[:], 0, self.context.comm)  # type: ignore[union-attr]

  def numpy(self, rank: Optional[int] = None) -> np.ndarray:
    """Copy distributed data into a global array.

    Intended primarily for testing on small problems.
    """
    if self.shape[0] == 0 or self.shape[1] == 0:
      return np.zeros(self.shape, dtype=self.dtype)

    comm = self.context.comm

    bcast = False
    if rank is None:
      rank = 0
      bcast = True

    if rank < 0 or rank >= comm.size:
      raise ScalapyException("Invalid rank.")

    global_array: Optional[np.ndarray]
    if comm.rank == rank or bcast:
      global_array = np.zeros(self.shape, dtype=self.dtype, order="F")
    else:
      global_array = None

    sreq = comm.Isend([self.local_array, self.mpi_dtype], dest=rank, tag=0)

    if comm.rank == rank:
      assert global_array is not None
      reqs = [
        comm.Irecv([global_array, self._darr_list[sr]], source=sr, tag=0)
        for sr in range(comm.size)
      ]
      MPI.Prequest.Waitall(reqs)

    sreq.Wait()

    if bcast:
      assert global_array is not None
      comm.Bcast([global_array, self.mpi_dtype], root=rank)

    comm.Barrier()
    assert global_array is not None
    return global_array

  def assert_same_distribution(self, *args: DistributedMatrix) -> None:
    """Assert same distribution and parallel blocking scheme."""
    for x in args:
      assert self.block_shape == x.block_shape, (
        f"block_shape mismatch: {self.block_shape} vs {x.block_shape}"
      )
      assert self.context == x.context, (
        f"context mismatch: {self.context} vs {x.context}"
      )

  def __str__(self) -> str:
    return (
      f"{self.__class__.__name__} with shape={self.shape} and "
      f"dtype={self.dtype} distributed over {self.context})"
    )

  def __pos__(self) -> DistributedMatrix:
    return self

  def __neg__(self) -> DistributedMatrix:
    result = self.copy()
    np.negative(result.local_array, out=result.local_array)
    return result

  def __abs__(self) -> DistributedMatrix:
    return absolute(self)

  def __iadd__(
    self,
    x: Union[DistributedMatrix, Number, np.ndarray],
    np_op: Callable[[Any, Any], Any] = np.ndarray.__iadd__,
    op_inplace: bool = True,
  ) -> DistributedMatrix:
    if isinstance(x, DistributedMatrix):
      if self.shape != x.shape:
        raise ValueError(f"operands have different shapes: {self.shape}, {x.shape}")
      self.assert_same_distribution(x)
      op_result = np_op(self.local_array, x.local_array)

    elif isinstance(x, Number):
      op_result = np_op(self.local_array, x)

    elif isinstance(x, np.ndarray):
      if x.ndim != 2:
        raise ValueError(f"the numpy operand is not a matrix: v.shape={x.shape}")
      nr, nc = self.shape
      if x.shape == (nr, nc):
        op_result = np_op(
          self.local_array,
          x[self.row_indices(), :][:, self.col_indices()],
        )
      elif x.shape == (nr, 1):
        op_result = np_op(self.local_array, x[self.row_indices(), :])
      elif x.shape == (1, nc):
        op_result = np_op(self.local_array, x[:, self.col_indices()])
      else:
        raise ValueError(
          f"operands have incompatible shapes: {self.shape}, {x.shape}"
        )

    else:
      raise NotImplementedError(f"cannot perform '{np_op}' on {self} and {x}")

    if not op_inplace:
      self.local_array[:] = op_result
    return self

  def __isub__(self, other: Any) -> DistributedMatrix:
    return self.__iadd__(other, np_op=np.ndarray.__isub__)

  def __imul__(self, x: Any) -> DistributedMatrix:
    return self.__iadd__(x, np_op=np.ndarray.__imul__)

  def __itruediv__(self, other: Any) -> DistributedMatrix:
    return self.__iadd__(other, np_op=np.ndarray.__itruediv__)

  def __rtruediv__(self, other: Any) -> DistributedMatrix:
    def _rev_op(a: Any, b: Any) -> Any:
      return b / a

    result = self.copy()
    result.__iadd__(other, np_op=_rev_op, op_inplace=False)
    return result

  def dot(self, other: Any) -> Any:
    """Matrix product with another matrix or NumPy vector."""
    if isinstance(other, DistributedMatrix):
      return dot_mat_mat(self, other)
    if isinstance(other, np.ndarray):
      return dot_mat_vec(self, other)
    raise NotImplementedError(f"cannot matmul {other}")

  __matmul__ = dot

  def sum(
    self,
    axis: Optional[Union[int, Sequence[int]]] = None,
  ) -> Any:
    """Sum of matrix elements."""
    if axis is None:
      axis_tuple = (0, 1)
    elif isinstance(axis, int):
      axis_tuple = (axis,)
    else:
      axis_tuple = tuple(axis)

    axis_set = set(axis_tuple)

    if axis_set == {0, 1}:
      local_sum = self.local_array.sum()
      local_sum_arr = np.array([local_sum], dtype=self.dtype)
      self.context.comm.Allreduce(MPI.IN_PLACE, local_sum_arr, MPI.SUM)
      return local_sum_arr[0]

    if axis_set in ({0}, {1}):
      sum_axis = axis_set.pop()
      free_axis = int(not sum_axis)
      rc_contexts = (
        create_1d_comm_group(self.context, 1),
        create_1d_comm_group(self.context, 0),
      )
      sum_context = rc_contexts[sum_axis]
      distribution_context = rc_contexts[free_axis]

      local_sum = self.local_array.sum(axis=sum_axis)
      sum_context.Allreduce(MPI.IN_PLACE, local_sum, MPI.SUM)

      result = np.empty(self.shape[free_axis], dtype=self.dtype)
      chunk_dtypes: list[MPI.Datatype] = []
      for remote_rank in range(distribution_context.size):
        dtype = self.mpi_dtype.Create_darray(
          distribution_context.size,
          remote_rank,
          result.shape,
          [MPI.DISTRIBUTE_CYCLIC],
          [self.block_shape[free_axis]],
          [distribution_context.size],
          MPI.ORDER_F,
        )
        dtype.Commit()
        chunk_dtypes.append(dtype)
      send_request = distribution_context.Isend(
        [local_sum, self.mpi_dtype],
        dest=0,
      )
      if distribution_context.rank == 0:
        MPI.Prequest.Waitall(
          [
            distribution_context.Irecv([result, dtype], source=src)
            for src, dtype in enumerate(chunk_dtypes)
          ]
        )
      send_request.Wait()
      distribution_context.Bcast(result, root=0)
      for dtype in chunk_dtypes:
        dtype.Free()
      for comm in rc_contexts:
        comm.Free()
      return result

    raise ValueError(f"unknown axis to sum over: {tuple(axis_set)}")

  def _section(
    self,
    srow: int = 0,
    nrow: Optional[int] = None,
    scol: int = 0,
    ncol: Optional[int] = None,
  ) -> DistributedMatrix:
    """Return a section [srow:srow+nrow, scol:scol+ncol] as new array."""
    nrow_val = self.shape[0] - srow if nrow is None else nrow
    ncol_val = self.shape[1] - scol if ncol is None else ncol
    assert nrow_val > 0 and ncol_val > 0, (
      f"Invalid number of rows/columns: {nrow_val}/{ncol_val}"
    )

    B = DistributedMatrix(
      [nrow_val, ncol_val],
      dtype=self.dtype,
      block_shape=self.block_shape,
      context=self.context,
    )

    args = [
      nrow_val,
      ncol_val,
      self._local_array,
      srow + 1,
      scol + 1,
      self.desc,
      B._local_array,
      1,
      1,
      B.desc,
      self.context,
    ]

    call_table = {
      "S": (ll.psgemr2d, args),
      "D": (ll.pdgemr2d, args),
      "C": (ll.pcgemr2d, args),
      "Z": (ll.pzgemr2d, args),
    }

    func, call_args = call_table[self.sc_dtype]
    func(*call_args)
    return B

  def _sec2sec(
    self,
    B: DistributedMatrix,
    srowb: int = 0,
    scolb: int = 0,
    srow: int = 0,
    nrow: Optional[int] = None,
    scol: int = 0,
    ncol: Optional[int] = None,
  ) -> None:
    """Copy a global section into another distributed array B."""
    nrow_val = self.shape[0] - srow if nrow is None else nrow
    ncol_val = self.shape[1] - scol if ncol is None else ncol

    if nrow_val <= 0 or ncol_val <= 0:
      raise ScalapyException(
        f"Invalid number of rows/columns: {nrow_val}/{ncol_val}"
      )

    args = [
      nrow_val,
      ncol_val,
      self._local_array,
      srow + 1,
      scol + 1,
      self.desc,
      B._local_array,
      srowb + 1,
      scolb + 1,
      B.desc,
      self.context,
    ]

    call_table = {
      "I": (ll.pigemr2d, args),
      "S": (ll.psgemr2d, args),
      "D": (ll.pdgemr2d, args),
      "C": (ll.pcgemr2d, args),
      "Z": (ll.pzgemr2d, args),
    }

    func, call_args = call_table[self.sc_dtype]
    func(*call_args)

  def __getitem__(self, items: Any) -> DistributedMatrix:
    """NumPy-like global slicing, returning a distributed array."""
    def regularize_idx(idx: int, N: int, axis: int) -> Tuple[int, list[Tuple[int, int]]]:
      idx1 = idx if idx >= 0 else idx + N
      if idx1 < 0 or idx1 >= N:
        raise IndexError(
          f"Index {idx} is out of bounds for axis {axis} with size {N}"
        )
      return 1, [(idx1, 1)]

    def regularize_slice(slc: slice, N: int) -> Tuple[int, list[Tuple[int, int]]]:
      start, stop, step = slc.start, slc.stop, slc.step
      step = 1 if step is None else step

      if step == 0:
        raise ValueError("slice step cannot be zero")
      if step > 0:
        start = 0 if start is None else start
        stop = N if stop is None else stop
      else:
        start = N - 1 if start is None else start
        stop_is_none = stop is None
        stop = 0 if stop is None else stop

      start = start if start >= 0 else start + N
      stop = stop if stop >= 0 else stop + N
      start = max(0, min(N, start))
      stop = max(0, min(N, stop))

      if step == 1:
        m = stop - start
        if m > 0:
          return m, [(start, m)]
        return 0, []

      m = 0
      lst: list[Tuple[int, int]] = []
      if step > 0:
        while start < stop:
          lst.append((start, 1))
          m += 1
          start += step
      else:
        while start > stop:
          lst.append((start, 1))
          m += 1
          start += step
        if "stop_is_none" in locals() and stop_is_none and start == stop:
          m += 1
          lst.append((0, 1))

      return m, lst

    nrow, ncol = self.shape

    if items is Ellipsis:
      items = slice(None, None, None)
    elif isinstance(items, tuple):
      items = tuple(
        slice(None, None, None) if item is Ellipsis else item for item in items
      )

    if isinstance(items, int):
      m, rows = regularize_idx(items, nrow, 0)
      n = ncol
      cols = [(0, ncol)]
    elif isinstance(items, slice):
      if items == slice(None, None, None):
        return self.copy()
      m, rows = regularize_slice(items, nrow)
      n = ncol
      cols = [(0, ncol)]
    elif isinstance(items, tuple):
      if len(items) != 2:
        raise ValueError(f"Two many indices for 2D matrix: {items!r}")

      row_idx, col_idx = items
      if not (
        isinstance(row_idx, (int, slice)) or row_idx is Ellipsis
      ) or not (
        isinstance(col_idx, (int, slice)) or col_idx is Ellipsis
      ):
        raise ValueError(f"Invalid indices {items}")

      if isinstance(row_idx, int):
        m, rows = regularize_idx(row_idx, nrow, 0)
        if isinstance(col_idx, int):
          n, cols = regularize_idx(col_idx, ncol, 1)
        elif isinstance(col_idx, slice):
          n, cols = regularize_slice(col_idx, ncol)
        else:
          raise ValueError(f"Invalid indices {items}")
      elif isinstance(row_idx, slice):
        m, rows = regularize_slice(row_idx, nrow)
        if isinstance(col_idx, int):
          n, cols = regularize_idx(col_idx, ncol, 1)
        elif isinstance(col_idx, slice):
          if row_idx == slice(None, None, None) and col_idx == slice(
            None, None, None
          ):
            return self.copy()
          n, cols = regularize_slice(col_idx, ncol)
        else:
          raise ValueError(f"Invalid indices {items}")
      else:
        raise ValueError(f"Invalid indices {items}")
    else:
      raise ValueError(f"Invalid indices {items}")

    B = DistributedMatrix(
      [m, n],
      dtype=self.dtype,
      block_shape=self.block_shape,
      context=self.context,
    )
    srowb = 0

    for srow, nrow_block in rows:
      scolb = 0
      for scol, ncol_block in cols:
        self._sec2sec(
          B,
          srowb,
          scolb,
          srow,
          nrow_block,
          scol,
          ncol_block,
        )
        scolb += ncol_block
      srowb += nrow_block

    return B

  def _copy_from_np(
    self,
    a: np.ndarray,
    asrow: int = 0,
    anrow: Optional[int] = None,
    ascol: int = 0,
    ancol: Optional[int] = None,
    srow: int = 0,
    scol: int = 0,
    block_shape: Optional[Shape2D] = None,
    rank: int = 0,
  ) -> DistributedMatrix:
    """Copy a dense NumPy array into this distributed matrix."""
    Nrow, Ncol = self.shape
    srow = srow if srow >= 0 else srow + Nrow
    srow = max(0, min(srow, Nrow))
    scol = scol if scol >= 0 else scol + Ncol
    scol = max(0, min(scol, Ncol))

    comm = self.context.comm

    if comm.rank == rank:
      if not (a.ndim == 1 or a.ndim == 2):
        raise ScalapyException("Unsupported high dimensional array.")

      a = np.asfortranarray(a.astype(self.dtype))
      a = a.reshape(-1, a.shape[-1])
      am, an = a.shape
      asrow = asrow if asrow >= 0 else asrow + am
      asrow = max(0, min(asrow, am))
      ascol = ascol if ascol >= 0 else ascol + an
      ascol = max(0, min(ascol, an))
      m = am - asrow if anrow is None else anrow
      m = max(0, min(m, am - asrow, Nrow - srow))
      n = an - ascol if ancol is None else ancol
      n = max(0, min(n, an - ascol, Ncol - scol))
    else:
      m, n = 1, 1

    asrow = comm.bcast(asrow, root=rank)
    ascol = comm.bcast(ascol, root=rank)
    m = comm.bcast(m, root=rank)
    n = comm.bcast(n, root=rank)

    if m == 0 or n == 0:
      return self

    block_shape_use = self.block_shape if block_shape is None else block_shape
    if not _chk_2d_size(block_shape_use):
      raise ScalapyException("Invalid block_shape")

    bm, bn = block_shape_use
    br = blockcyclic.num_blocks(m, bm)
    bc = blockcyclic.num_blocks(n, bn)
    rm = m - (br - 1) * bm
    rn = n - (bc - 1) * bn

    GridContext([1, self.context.comm.size], comm=self.context.comm)

    for bri in range(br):
      M = bm if bri != br - 1 else rm
      for bci in range(bc):
        N = bn if bci != bc - 1 else rn
        if comm.rank == rank:
          pc = GridContext([1, 1], comm=MPI.COMM_SELF)
          desc = self.desc
          desc[1] = pc
          desc[2], desc[3] = a.shape
          desc[4], desc[5] = a.shape
          desc[8] = a.shape[0]
          args = [
            M,
            N,
            a,
            asrow + 1 + bm * bri,
            ascol + 1 + bn * bci,
            desc,
            self._local_array,
            srow + 1 + bm * bri,
            scol + 1 + bn * bci,
            self.desc,
            self.context,
          ]
        else:
          desc = np.zeros(9, dtype=np.int32)
          desc[1] = -1
          args = [
            M,
            N,
            np.zeros(1, dtype=self.dtype),
            asrow + 1 + bm * bri,
            ascol + 1 + bn * bci,
            desc,
            self._local_array,
            srow + 1 + bm * bri,
            scol + 1 + bn * bci,
            self.desc,
            self.context,
          ]

        call_table = {
          "S": (ll.psgemr2d, args),
          "D": (ll.pdgemr2d, args),
          "C": (ll.pcgemr2d, args),
          "Z": (ll.pzgemr2d, args),
        }

        func, call_args = call_table[self.sc_dtype]
        func(*call_args)

    return self

  def np2self(
    self,
    a: np.ndarray,
    srow: int = 0,
    scol: int = 0,
    block_shape: Optional[Shape2D] = None,
    rank: int = 0,
  ) -> DistributedMatrix:
    """Copy a NumPy array owned by a rank into this matrix."""
    return self._copy_from_np(
      a,
      asrow=0,
      anrow=None,
      ascol=0,
      ancol=None,
      srow=srow,
      scol=scol,
      block_shape=block_shape,
      rank=rank,
    )

  def self2np(
    self,
    srow: int = 0,
    nrow: Optional[int] = None,
    scol: int = 0,
    ncol: Optional[int] = None,
    block_shape: Optional[Shape2D] = None,
    rank: int = 0,
  ) -> Optional[np.ndarray]:
    """Copy a section of this matrix to a NumPy array owned by rank."""
    Nrow, Ncol = self.shape
    srow = srow if srow >= 0 else srow + Nrow
    srow = max(0, min(srow, Nrow))
    scol = scol if scol >= 0 else scol + Ncol
    scol = max(0, min(scol, Ncol))
    m = Nrow - srow if nrow is None else nrow
    m = max(0, min(m, Nrow - srow))
    n = Ncol - scol if ncol is None else ncol
    n = max(0, min(n, Ncol - scol))

    comm = self.context.comm

    if comm.rank == rank:
      a: Optional[np.ndarray] = np.empty((m, n), dtype=self.dtype, order="F")
    else:
      a = None

    if m == 0 or n == 0:
      return a

    block_shape_use = self.block_shape if block_shape is None else block_shape
    if not _chk_2d_size(block_shape_use):
      raise ScalapyException("Invalid block_shape")

    bm, bn = block_shape_use
    br = blockcyclic.num_blocks(m, bm)
    bc = blockcyclic.num_blocks(n, bn)
    rm = m - (br - 1) * bm
    rn = n - (bc - 1) * bn

    GridContext([1, self.context.comm.size], comm=self.context.comm)

    for bri in range(br):
      M = bm if bri != br - 1 else rm
      for bci in range(bc):
        N = bn if bci != bc - 1 else rn
        if comm.rank == rank:
          assert a is not None
          pc = GridContext([1, 1], comm=MPI.COMM_SELF)
          desc = self.desc
          desc[1] = pc
          desc[2], desc[3] = a.shape
          desc[4], desc[5] = a.shape
          desc[8] = a.shape[0]
          args = [
            M,
            N,
            self._local_array,
            srow + 1 + bm * bri,
            scol + 1 + bn * bci,
            self.desc,
            a,
            1 + bm * bri,
            1 + bn * bci,
            desc,
            self.context,
          ]
        else:
          desc = np.zeros(9, dtype=np.int32)
          desc[1] = -1
          args = [
            M,
            N,
            self._local_array,
            srow + 1 + bm * bri,
            scol + 1 + bn * bci,
            self.desc,
            np.zeros(1, dtype=self.dtype),
            1 + bm * bri,
            1 + bn * bci,
            desc,
            self.context,
          ]

        call_table = {
          "S": (ll.psgemr2d, args),
          "D": (ll.pdgemr2d, args),
          "C": (ll.pcgemr2d, args),
          "Z": (ll.pzgemr2d, args),
        }

        func, call_args = call_table[self.sc_dtype]
        func(*call_args)

    return a

  def is_tiny(self) -> bool:
    """Return True if some MPI processes may contain empty blocks."""
    shape = np.array(self.local_shape, dtype=int)
    out = np.empty_like(shape)
    self.context.comm.Allreduce(shape, out, op=MPI.MIN)
    return np.any(out == 0)

  def assert_not_tiny(self, intro: str = "DistributedMatrix") -> None:
    """Check that the matrix does not contain empty blocks on any process."""
    if self.is_tiny():
      raise ValueError(
        f"{intro}: the matrix with shape {self.shape} "
        f"contains empty blocks; block_shape={self.block_shape} "
        f"mpi_grid_shape={self.context.shape}"
      )

  @classmethod
  def from_file(
    cls,
    filename: str,
    global_shape: Sequence[int],
    dtype: Any,
    block_shape: Optional[Shape2D] = None,
    context: Optional[GridContext] = None,
    order: str = "F",
    displacement: int = 0,
  ) -> Optional[DistributedMatrix]:
    """Read a global array from a file into a distributed matrix."""
    if global_shape[0] == 0 or global_shape[1] == 0:
      return None

    dm = cls(global_shape, dtype=dtype, block_shape=block_shape, context=context)

    f = MPI.File.Open(dm.context.comm, filename, MPI.MODE_RDONLY)
    if order == "F":
      view_type = dm._darr_f
    else:
      view_type = dm._darr_c
    f.Set_view(displacement, dm.mpi_dtype, view_type, "native")  # type: ignore[arg-type]
    f.Read_all(dm.local_array)
    f.Close()

    return dm

  def to_file(
    self,
    filename: str,
    order: str = "F",
    displacement: int = 0,
  ) -> None:
    """Write this DistributedMatrix to a file."""
    if self.shape[0] == 0 or self.shape[1] == 0:
      return

    f = MPI.File.Open(
      self.context.comm,
      filename,
      MPI.MODE_RDWR | MPI.MODE_CREATE,
    )

    filelength = displacement + mpi3util.type_get_extent(self._darr_f)[1]  # type: ignore[arg-type]
    f.Preallocate(filelength)

    view_type = self._darr_f if order == "F" else self._darr_c
    f.Set_view(displacement, self.mpi_dtype, view_type, "native")  # type: ignore[arg-type]
    f.Write_all(self.local_array)
    f.Close()

  def redistribute(
    self,
    block_shape: Optional[Shape2D] = None,
    context: Optional[GridContext] = None,
  ) -> DistributedMatrix:
    """Redistribute a matrix with another grid or block shape."""
    if block_shape is None and context is None:
      import warnings
      warnings.warn("Neither block_shape or context is set.")

    block_shape_use = self.block_shape if block_shape is None else block_shape
    context_use = self.context if context is None else context

    if context_use.comm != self.context.comm:
      raise ScalapyException("Can only redsitribute over the same MPI communicator.")

    dm = DistributedMatrix(
      self.shape,
      dtype=self.dtype,
      block_shape=block_shape_use,
      context=context_use,
    )

    args = [self.shape[0], self.shape[1], self, dm, self.context]

    call_table = {
      "S": (ll.psgemr2d, args),
      "D": (ll.pdgemr2d, args),
      "C": (ll.pcgemr2d, args),
      "Z": (ll.pzgemr2d, args),
    }

    func, call_args = call_table[self.sc_dtype]
    func(*call_args)
    return dm

  def min(
    self,
    op: Callable[[np.ndarray], Any] = np.ndarray.min,
    mpi_op: MPI.Op = MPI.MIN,
  ) -> Any:
    """Minimum of a matrix."""
    buffer = np.empty(1, dtype=real_equiv(self.dtype))
    buffer[:] = op(self.local_array)
    self.context.comm.Allreduce(MPI.IN_PLACE, buffer, op=mpi_op)
    return buffer[0]

  def max(self) -> Any:
    """Maximum of a matrix."""
    return self.min(op=np.ndarray.max, mpi_op=MPI.MAX)

  transpose = transpose
  conj = conj
  hconj = hconj

  @property
  def T(self) -> DistributedMatrix:
    """Transpose view."""
    return self.transpose()

  @property
  def C(self) -> DistributedMatrix:
    """Complex conjugate view."""
    return self.conj()

  @property
  def H(self) -> DistributedMatrix:
    """Hermitian conjugate view."""
    return self.hconj()


def distribute(
  a: np.ndarray,
  intermediate: Optional[IntermediateFn] = None,
) -> DistributedMatrix:
  """Generate a distributed matrix from a dense NumPy array."""
  if intermediate is not None:
    a = intermediate(a)
  a = np.asfortranarray(a)
  return fromnumpy(a, rank=0)


def dot_mat_mat(
  a: DistributedMatrix,
  b: DistributedMatrix,
  trans_a: str = "N",
  trans_b: str = "N",
  alpha: float = 1.0,
  beta: float = 0.0,
  out: Optional[DistributedMatrix] = None,
) -> DistributedMatrix:
  """Matrix–matrix dot product."""
  if trans_a not in "NTC":
    raise ScalapyException(f"trans_a={trans_a} not in 'NTC'")
  if trans_b not in "NTC":
    raise ScalapyException(f"trans_b={trans_b} not in 'NTC'")
  a.assert_same_distribution(b)
  if a.dtype != b.dtype:
    raise ScalapyException(f"a.dtype={a.dtype} != b.dtype={b.dtype}")

  m = a.shape[0] if trans_a == "N" else a.shape[1]
  n = b.shape[1] if trans_b == "N" else b.shape[0]
  k = a.shape[1] if trans_a == "N" else a.shape[0]
  l = b.shape[0] if trans_b == "N" else b.shape[1]

  if l != k:
    raise ScalapyException(
      f"dimension mismatch a.shape={a.shape} trans_a={trans_a} and "
      f"b.shape={b.shape} trans_b={trans_b}"
    )

  a.assert_not_tiny("A")
  b.assert_not_tiny("B")

  if out is not None:
    a.assert_same_distribution(out)
    if out.shape != (m, n):
      raise ScalapyException(f"out.shape={out.shape} != {(m, n)}")
    if a.dtype != out.dtype:
      raise ScalapyException(f"a.dtype={a.dtype} != out.dtype={out.dtype}")
  else:
    out = DistributedMatrix(
      [m, n],
      dtype=a.dtype,
      block_shape=a.block_shape,
      context=a.context,
    )

  args = [trans_a, trans_b, m, n, k, alpha, a, b, beta, out]

  call_table = {
    "S": (ll.psgemm, args),
    "C": (ll.pcgemm, args),
    "D": (ll.pdgemm, args),
    "Z": (ll.pzgemm, args),
  }

  func, call_args = call_table[a.sc_dtype]
  func(*call_args)
  return out


def dot_mat_vec(
  a: DistributedMatrix,
  v: np.ndarray,
  left: bool = False,
) -> np.ndarray:
  """Matrix–vector product with a NumPy vector."""
  if v.ndim != 1:
    raise ValueError(f"the input v is not a vector: v.shape={v.shape}")
  if left:
    return (a * v[:, None]).sum(axis=0)
  return (a * v[None, :]).sum(axis=1)


def tens_vec_vec(
  u: np.ndarray,
  v: np.ndarray,
  intermediate: Optional[IntermediateFn] = None,
) -> DistributedMatrix:
  """Tensor product of two NumPy vectors, distributed."""
  if u.ndim != 1:
    raise ValueError(f"the input u is not a vector: u.shape={u.shape}")
  if v.ndim != 1:
    raise ValueError(f"the input v is not a vector: v.shape={v.shape}")
  mat = u[:, None] * v[None, :]
  if intermediate is not None:
    mat = intermediate(mat)
  return fromnumpy(mat, rank=0)


def l2norm(a: DistributedMatrix) -> float:
  """L2 norm of a distributed matrix."""
  a2 = a * conj(a)
  return float(np.sqrt(a2.sum()))


def fromnumpy(
  mat: np.ndarray,
  rank: Optional[int] = None,
  out: Optional[DistributedMatrix] = None,
) -> DistributedMatrix:
  """Distribute a dense NumPy matrix."""
  if rank is not None:
    comm = default_grid_context.comm

    if rank < 0 or rank >= comm.size:
      raise ScalapyException("Invalid rank.")

    if comm.rank == rank:
      if mat.ndim != 2:
        raise ScalapyException("Array must be 2d.")
      mat = np.asfortranarray(mat)
      mat_shape = mat.shape
      mat_dtype = mat.dtype.type
    else:
      mat_shape = None
      mat_dtype = None

    mat_shape = comm.bcast(mat_shape, root=rank)
    mat_dtype = comm.bcast(mat_dtype, root=rank)

    assert mat_shape is not None
    assert mat_dtype is not None

    if out is not None:
      if out.shape != mat_shape:
        raise ValueError(
          f"out.shape mismatch: expected {mat_shape}, found {out.shape}"
        )
      if out.dtype != mat_dtype:
        raise ValueError(
          f"out.dtype mismatch: expected {mat_dtype}, found {out.dtype}"
        )
    else:
      out = DistributedMatrix(mat_shape, dtype=mat_dtype)

    if mat_shape[0] != 0 and mat_shape[1] != 0:
      rreq = comm.Irecv([out.local_array, out.mpi_dtype], source=rank, tag=0)

      if comm.rank == rank:
        reqs = [
          comm.Isend([mat, out._darr_list[dt]], dest=dt, tag=0)
          for dt in range(comm.size)
        ]
        MPI.Prequest.Waitall(reqs)

      rreq.Wait()

  else:
    if mat.ndim != 2:
      raise ScalapyException("Array must be 2d.")

    out = DistributedMatrix(mat.shape, dtype=mat.dtype.type)
    mat = np.asfortranarray(mat)
    out._load_array(mat)

  return out


def fromsparse_csr(
  source: sparse.csr_matrix,
  rank: Optional[int] = None,
  out: Optional[DistributedMatrix] = None,
) -> DistributedMatrix:
  """Distribute a sparse CSR matrix."""
  comm = default_grid_context.comm
  if rank is not None:
    source_local = source if rank == comm.rank else None
    source = comm.bcast(source_local, rank)

  if out is None:
    out = DistributedMatrix(source.shape, source.dtype.type)
  else:
    if out.shape != source.shape:
      raise ValueError(
        f"out.shape mismatch: expected {source.shape}, found {out.shape}"
      )
    if out.dtype != source.dtype:
      raise ValueError(
        f"out.dtype mismatch: expected {source.dtype}, found {out.dtype}"
      )

  source[out.row_indices(), :][:, out.col_indices()].toarray(out=out.local_array)
  return out
