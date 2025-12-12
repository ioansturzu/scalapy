
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

import numpy as np
from numpy.random import default_rng

import mpi4py

import scalapy

from common import random_distributed

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#
""" 
scalapy.misc.assert_mpi_env(
  size = 4 )
 """
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

def run(
  mpi_comm,
  mat_shape = ( 233, 611, ),
  mat_dtype = np.float64,
  block_shape = ( 16, 16, ),
  grid_shape = None,
  rng = None ):

  # Create new grid context
  # NOTE: BLACS context is automatically created with comm not None
  grid_ctx = scalapy.blacs.GridContext(
    shape = grid_shape,
    comm = mpi_comm )

  # Context manager
  with scalapy.core.shape_context(
    context = grid_ctx,
    block_shape = block_shape ):
    mpi_rank = mpi_comm.rank

    a_dist, a = random_distributed(
      shape = mat_shape,
      dtype = mat_dtype )

    u_dist, s, vt_dist = scalapy.routines.svd(
      A = a_dist,
      overwrite_a = False )

    u = u_dist.numpy( )
    vt = vt_dist.numpy( )
    if (mpi_rank == 0):
      ud, sd, vtd = np.linalg.svd(a, full_matrices=False)

    np.testing.assert_equal(a_dist.numpy(), a, err_msg="input matrix changed")

    if (mpi_rank == 0):
      # Singular values should agree with the NumPy reference.
      np.testing.assert_allclose(sd, s, err_msg="sd = s", atol=1e-10)

      # Compare left singular vectors U up to column-wise sign.
      for j in range(u.shape[1]):
        col_u = u[:, j]
        col_ud = ud[:, j]

        # Flip sign of col_u if that makes it closer to col_ud.
        if np.linalg.norm(col_ud - col_u) > np.linalg.norm(col_ud + col_u):
          col_u = -col_u

        np.testing.assert_allclose(
          col_ud,
          col_u,
          err_msg=f"column {j} of U differs beyond sign",
          atol=1e-10,
        )

      # Compare right singular vectors V^T up to row-wise sign.
      for j in range(vt.shape[0]):
        row_vt = vt[j, :]
        row_vtd = vtd[j, :]

        # Flip sign of row_vt if that makes it closer to row_vtd.
        if np.linalg.norm(row_vtd - row_vt) > np.linalg.norm(row_vtd + row_vt):
          row_vt = -row_vt

        np.testing.assert_allclose(
          row_vtd,
          row_vt,
          err_msg=f"row {j} of V^T differs beyond sign",
          atol=1e-10,
        )

    np.testing.assert_allclose( a, u * s[ None, : ] @ vt, err_msg="u @ s @ vt = a", atol=1e-10)

    np.testing.assert_allclose( u.conj().T @ u, np.eye(u.shape[1]), err_msg="u not orthonormal", atol=1e-10)

    np.testing.assert_allclose(vt @ vt.conj().T, np.eye(vt.shape[0]), err_msg="v not orthonormal", atol=1e-10)

    # <- If we got here, all assertions passed on all ranks
    if mpi_rank == 0:
      print("All SVD tests passed.")

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

if __name__ == '__main__':

  rng = default_rng( 12345 )

  # Create new MPI communicator by cloning WORLD_COMM
  mpi_comm = mpi4py.MPI.COMM_WORLD.Clone( )

  run(
    mpi_comm = mpi_comm )

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#
