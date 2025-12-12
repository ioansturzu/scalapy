"""
==========================================
HDF5 Utilities (:mod:`~scalapy.hdf5utils`)
==========================================

Useful routines for dealing with HDF5 files.

Routines
========

.. autosummary::
    :toctree: generated/

    ensure_hdf5_dataset
    write_matrix
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import h5py
import numpy as np

from . import blockcyclic, core


H5Shape = Tuple[int, ...]
H5OffsetAndSize = Tuple[int, int]
H5GroupLike = Union[h5py.File, h5py.Group]


def ensure_hdf5_dataset(
  fname: str,
  dsetname: str,
  shape: H5Shape,
  dtype: Union[np.dtype[Any], type, str],
  create: bool = False,
) -> H5OffsetAndSize:
  """Ensure an HDF5 dataset exists and return its offset and size.

  If it exists, the dataset must have been created contiguously and be
  allocated. If either the file or the dataset does not exist (and ``create``
  is set), it will be created; the dataset will not be filled.

  Parameters
  ----------
  fname:
    Name of the file to write.
  dsetname:
    Name of the dataset to write (must be at root level).
  shape:
    Shape of the dataset.
  dtype:
    Type of the dataset.
  create:
    If the dataset does not exist, create it when this is True.

  Returns
  -------
  offset:
    Offset into the file at which the dataset starts (in bytes).
  size:
    Size of the dataset in bytes.
  """
  with h5py.File(fname, "a" if create else "r") as file_handle:
    if dsetname not in file_handle:
      if create:
        dataspace = h5py.h5s.create_simple(shape, shape)
        h5_dtype = h5py.h5t.py_create(dtype)

        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        plist.set_fill_time(h5py.h5d.FILL_TIME_NEVER)

        dataset = h5py.h5d.create(
          file_handle.id,
          dsetname,
          h5_dtype,
          dataspace,
          plist,
        )
        state: H5OffsetAndSize = (
          dataset.get_offset(),
          dataset.get_storage_size(),
        )
      else:
        raise core.ScalapackException("Dataset does not exist.")
    else:
      dataset_wrapper = file_handle[dsetname]
      dataset_id = dataset_wrapper.id

      if dataset_wrapper.chunks is not None:
        raise core.ScalapyException("Cannot access chunked dataset.")

      if dataset_wrapper.shape != tuple(shape):
        raise core.ScalapyException("Dataset shape does not match.")

      requested_size = int(np.prod(shape)) * np.dtype(dtype).itemsize
      if dataset_id.get_storage_size() < requested_size:
        raise core.ScalapyException("Allocated dataset size is too small.")

      state = dataset_id.get_offset(), dataset_id.get_storage_size()

  return state


def write_matrix(
  a: Union[np.ndarray, "core.DistributedMatrix"],
  f: Optional[H5GroupLike],
  dataset_name: str,
  root: int = 0,
  memlimit_gb: float = 1.0,
  nblocks: Optional[int] = None,
) -> None:
  """Write a matrix to an HDF5 dataset.

  This gathers the matrix onto the root task (in blocks, to avoid exceeding
  memory limits) and then writes the file from the root.

  Parameters
  ----------
  a:
    Matrix to write. Either a rank-2 ``numpy.ndarray`` (serial case) or
    ``scalapy.core.DistributedMatrix`` (parallel).
  f:
    File or group object.
  dataset_name:
    Name of the HDF5 dataset created by this routine.
  root:
    Root MPI task.
  memlimit_gb:
    When ``nblocks`` is not specified, it is chosen to fit within this
    memory cap.
  nblocks:
    Number of blocks to use when gathering the matrix onto the root task.
    If ``None``, then ``memlimit_gb`` determines ``nblocks``.
  """
  if isinstance(a, np.ndarray) and len(a.shape) == 2:
    f.create_dataset(dataset_name, data=a)
    return

  if not isinstance(a, core.DistributedMatrix):
    raise RuntimeError(
      "write_matrix: expected either rank-2 numpy array or "
      "scalapy.core.DistributedMatrix",
    )

  mpi_rank = a.context.comm.rank
  nrows_global = a.shape[0]
  ncols_global = a.shape[1]

  if nblocks is None:
    # Factor 2 accounts for double-buffering needed to unpack mpi_gather.
    gb_per_row = 2 * ncols_global * np.dtype(a.dtype).itemsize / 1.0e9
    rows_per_block = int(memlimit_gb / gb_per_row)

    if rows_per_block == 0:
      raise RuntimeError("write_matrix: memlimit_gb is too small")

    nblocks = (nrows_global + rows_per_block - 1) // rows_per_block

  rindices = [
    blockcyclic.indices_rc(
      nrows_global,
      a.block_shape[0],
      p,
      a.context.shape[0],
    )
    for p in range(a.context.shape[0])
  ]
  cindices = [
    blockcyclic.indices_rc(
      ncols_global,
      a.block_shape[1],
      p,
      a.context.shape[1],
    )
    for p in range(a.context.shape[1])
  ]

  col_counts = np.array([len(c) for c in cindices])
  col_displs = np.concatenate(([0], np.cumsum(col_counts[:-1])))

  assert nblocks > 0
  assert int(np.sum(col_counts)) == ncols_global
  assert 0 <= root < a.context.comm.size

  if mpi_rank == root:
    assert isinstance(f, h5py.Group)
    dset = f.create_dataset(
      dataset_name,
      (nrows_global, ncols_global),
      dtype=a.dtype,
    )

  for block_index in range(nblocks):
    gri = (block_index * nrows_global) // nblocks
    grj = ((block_index + 1) * nrows_global) // nblocks

    lri = [np.searchsorted(r, gri, side="left") for r in rindices]
    lrj = [np.searchsorted(r, grj, side="left") for r in rindices]
    my_lri = lri[a.context.pos[0]]
    my_lrj = lrj[a.context.pos[0]]

    row_counts = [(j - i) for (i, j) in zip(lri, lrj)]
    row_displs = np.concatenate(([0], np.cumsum(row_counts[:-1])))
    mpi_counts = np.array(
      [
        row_counts[p] * col_counts[q]
        for (p, q) in a.context.pos_all
      ],
    )
    mpi_displs = np.array(
      [
        row_displs[p] * ncols_global + row_counts[p] * col_displs[q]
        for (p, q) in a.context.pos_all
      ],
    )
    rbuf = (
      np.zeros((grj - gri) * ncols_global, dtype=a.dtype)
      if mpi_rank == root
      else None
    )
    send_buffer = np.reshape(a.local_array[my_lri:my_lrj, :], (-1,))

    # mpi_gatherv may fail if the buffer is non-contiguous.
    send_buffer = np.ascontiguousarray(send_buffer)

    assert int(np.sum(row_counts)) == (grj - gri)
    assert int(np.sum(mpi_counts)) == (grj - gri) * ncols_global
    assert send_buffer.size == mpi_counts[mpi_rank]

    for r_index, i_index, j_index in zip(rindices, lri, lrj):
      assert 0 <= i_index <= j_index <= len(r_index)
      if i_index != j_index:
        assert gri <= r_index[i_index] < grj
        assert gri <= r_index[j_index - 1] < grj
      if i_index != 0:
        assert r_index[i_index - 1] < gri
      if j_index != len(r_index):
        assert r_index[j_index] >= grj

    a.context.comm.Gatherv(
      send_buffer,
      (rbuf, (mpi_counts, mpi_displs)),
      root=root,
    )
    del send_buffer

    if mpi_rank != root:
      continue

    row_block_size = grj - gri
    rbuf2 = np.zeros((row_block_size, ncols_global), dtype=a.dtype)
    for rk, (p_index, q_index) in enumerate(a.context.pos_all):
      m = row_counts[p_index]
      n = col_counts[q_index]
      disp = mpi_displs[rk]

      rl = rindices[p_index][lri[p_index]:lrj[p_index]] - gri
      cd = col_displs[q_index]

      rbuf2[rl, cd : (cd + n)] = np.reshape(
        rbuf[disp : (disp + m * n)],
        (m, n),
      )

    del rbuf
    rbuf3 = np.zeros((row_block_size, ncols_global), dtype=a.dtype)
    for disp, ncols_block, col_list in zip(col_displs, col_counts, cindices):
      rbuf3[:, col_list] = rbuf2[:, disp : (disp + ncols_block)]

    del rbuf2
    dset[gri:grj, :] = rbuf3
    del rbuf3
