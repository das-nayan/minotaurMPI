#!/bin/bash
# One CPU per MPI rank; rank 0 is the master.
cpus=(0 2 4 6 8 10 12 14)
exec taskset -c "${cpus[$OMPI_COMM_WORLD_RANK]}" "$@"
