
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

import setuptools
import distutils

import numpy.distutils.core
from numpy.distutils.command.build_ext import build_ext

import subprocess
import os
import re
import warnings
from shutil import which

from distutils.errors import DistutilsSetupError

import numpy as np
import mpi4py

try:
  from Cython.Build import cythonize
  HAVE_CYTHON = True
except ImportError as e:
  warnings.warn( 'Cython not installed.' )
  HAVE_CYTHON = False

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

def cython_file( filename ):

  filename = filename + ('.pyx' if HAVE_CYTHON else '.c')

  return filename

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

def runcommand( cmd ):
  """Run a shell command and return its stdout.

  The command is provided as a list so we avoid invoking an extra shell. A
  ``DistutilsSetupError`` is raised instead of a plain ``RuntimeError`` to
  surface a clearer packaging error when a required tool is missing.
  """

  process = subprocess.Popen(
    cmd,
    shell = False,
    stdout = subprocess.PIPE,
    stderr = subprocess.STDOUT,
    universal_newlines = True )

  c = process.communicate( )

  if process.returncode != 0:
    raise DistutilsSetupError(
      f'Something went wrong whilst running the command: {" ".join(cmd)}.' )

  return c[ 0 ]


def _require_tool(tool, hint=None):
  """Ensure *tool* is available on PATH or raise a DistutilsSetupError."""

  if which(tool) is None:
    extra = f" {hint}" if hint else ""
    raise DistutilsSetupError(
      f'Required build tool "{tool}" was not found on PATH.{extra}' )

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++#

# CONFIG
#------------------------------------------------------------------------------#

class MPIBuildExt( build_ext ):
  """Custom build_ext that lazily resolves MPI/Fortran flags."""

  def _detect_mpi_configuration( self ):
    _require_tool(
      'mpicc',
      hint='Install an MPI implementation such as OpenMPI or set MPICC.' )
    mpilinkargs = runcommand( [ 'mpicc', '-showme:link' ] ).split( )
    mpicompileargs = runcommand( [ 'mpicc', '-showme:compile' ] ).split( )

    _require_tool(
      'gfortran',
      hint='Install gfortran or point FC to an available Fortran compiler.' )
    scalapack_libsdir = [
      os.path.dirname(
        runcommand( [ 'gfortran', '-print-file-name=libgfortran.a' ] ) ) ]

    scalapack_libs = [
      #'scalapack-openmpi',
      'scalapack',
      'gfortran' ]

    # OpenMP flags
    omp_args = [ '-fopenmp' ]

    return mpicompileargs, mpilinkargs, scalapack_libsdir, scalapack_libs, omp_args

  def build_extensions( self ):
    (
      mpicompileargs,
      mpilinkargs,
      scalapack_libsdir,
      scalapack_libs,
      omp_args
    ) = self._detect_mpi_configuration( )

    for ext in self.extensions:
      ext.extra_compile_args = mpicompileargs + ( omp_args if 'lowlevel' in ext.name else [ ] )
      ext.extra_link_args = mpilinkargs + ( omp_args if 'lowlevel' in ext.name else [ ] )
      ext.library_dirs = scalapack_libsdir
      ext.libraries = scalapack_libs

    super( ).build_extensions( )

#print("=============================================================================")
#print("Building Scalapy....")
#print()
#print("  ScaLAPACK: %s" % scalapackversion)
#print("  MPI: %s" % mpiversion)
#print("  OpenMP: %s" % repr(use_omp))
#print()
#print("  Compile args: %s" % repr(mpicompileargs))
#print("  Libraries: %s" % repr(scalapack_libs + mpilinkargs))
#print("  Library path: %s" % repr(scalapack_libsdir))
#print()
#print("=============================================================================")

# Setup the extensions we are going to build
#------------------------------------------------------------------------------#

mpi3_ext = numpy.distutils.core.Extension(
  'scalapy.mpi3util',
  [ cython_file( 'scalapy/mpi3util' ) ],
  include_dirs = [
    '.',
    np.get_include( ),
    mpi4py.get_include( ) ] )

blacs_ext = numpy.distutils.core.Extension(
  'scalapy.blacs',
  [ cython_file( 'scalapy/blacs' ) ],
  include_dirs = [
    '.',
    np.get_include( ),
    mpi4py.get_include( ) ] )

llredist_ext = numpy.distutils.core.Extension(
  'scalapy.lowlevel.redist',
  [ 'scalapy/lowlevel/redist.pyf' ] )

llpblas_ext = numpy.distutils.core.Extension(
  'scalapy.lowlevel.pblas',
  [ 'scalapy/lowlevel/pblas.pyf' ] )

llscalapack_ext = numpy.distutils.core.Extension(
  'scalapy.lowlevel.scalapack',
  [ 'scalapy/lowlevel/scalapack.pyf' ] )

# Apply Cython to the extensions if installed
#------------------------------------------------------------------------------#

exts = [
  mpi3_ext,
  blacs_ext,
  llpblas_ext,
  llscalapack_ext,
  llredist_ext ]

if HAVE_CYTHON:
  cy_exts = cythonize(
    exts,
    include_path = [
      '.',
      np.get_include( ),
      mpi4py.get_include( ) ] )
else:
  cy_exts = exts

#------------------------------------------------------------------------------#

numpy.distutils.core.setup(
  name='scalapy',
  description = 'Python wrappers for ScaLAPACK.',
  license='BSD',
  packages = setuptools.find_packages( ),
  python_requires = '>=3.8,<3.11',
  classifiers = [
    'Programming Language :: Python :: 3',
    'Programming Language :: Python :: 3 :: Only',
    'Programming Language :: Python :: 3.8',
    'Programming Language :: Python :: 3.9',
    'Programming Language :: Python :: 3.10'
  ],
  ext_modules = cy_exts,
  install_requires = [
    'numpy>=1.22.4',
    'scipy>=1.10,<1.11',
    'mpi4py>=4.1'
  ],
  cmdclass = { 'build_ext': MPIBuildExt }
)

#------------------------------------------------------------------------------#
