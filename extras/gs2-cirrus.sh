# Set `GK_SYSTEM` and `MAKEFLAGS` for compiling GS2
export GK_SYSTEM="cirrus" MAKEFLAGS="-I Makefiles"

# Cirrus logs in with PrgEnv-cray; this swaps it for the GNU compilers
module load PrgEnv-gnu/8.6.0
module load cray-python
module load cray-fftw/3.3.10.10
module load cray-hdf5/1.14.3.5
module load cray-netcdf/4.9.0.17

export TESTEXEC="srun -n 288 --hint=nomultithread --distribution=block:block"
