
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

import numpy as np
from numpy.random import default_rng
import os

import mpi4py

import scalapy

from common import loaded_distributed

wdir = os.path.dirname(os.path.abspath(__file__))
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

# scalapy.misc.assert_mpi_env(
#   size = 4 )

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

def run(
  mpi_comm,
  mat_dtype = np.float64,
  #block_shape = ( 16, 16, ),
  block_shape = ( 2, 2, ),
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
    
    fname = os.path.join( wdir, 'a5.npy' )
    a_dist, a = loaded_distributed(fname, mat_dtype, intermediate=None)

    #print(f'On {mpi_rank} a[0,0] = {a[0,0]}')
    u_dist, s, vt_dist = scalapy.routines.svd(
      A = a_dist,
      overwrite_a = False )

    u = u_dist.numpy( )
    vt = vt_dist.numpy( )
    if (mpi_rank == 0):
      #print(f'On {mpi_rank} running full svd')
      ud, sd, vtd = np.linalg.svd(a, full_matrices=True)

    np.testing.assert_equal( a_dist.numpy( ), a, err_msg="input matrix changed")

    if (mpi_rank == 0):
      #print(f'On {mpi_rank} testing')
      # np.save('a.npy',a)
      # np.save('u.npy',u)
      # np.save('vt.npy',vt)
      # np.save('s.npy',s)
      # np.save('ud.npy',ud)
      # np.save('vtd.npy',vtd)
      # np.save('sd.npy',sd)

      # print(f'a=',a)
      # print(f'u=',u)
      # print(f'vt=',vt)
      # print(f's=',s)
      # print(f'ud=',ud)
      # print(f'vtd=',vtd)
      # print(f'sd=',sd)
      np.testing.assert_allclose( ud, u, err_msg="ud = u", atol=1e-10)
      np.testing.assert_allclose( sd, s, err_msg="sd = s", atol=1e-10)
      np.testing.assert_allclose( vtd, vt, err_msg="vtd = vt", atol=1e-10)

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
