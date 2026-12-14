d=/home/infres/vmorozov/miniconda3/envs/pointnet-torch214
export LD_LIBRARY_PATH="/home/ids/vmorozov/rmwm_h3_ptm_noble_phR3hZZt/usr/lib/x86_64-linux-gnu:$d/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OVITO_THREAD_COUNT=1 UCX_TLS=self,sm,tcp
