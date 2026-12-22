// MPIWorkerResult.h
#pragma once
namespace Minotaur {
namespace MPI {

struct WorkerResult {
    double lb;
    double ub;
    int    status;      // SolveStatus cast to int
    int    nodes_proc;  // how many nodes this worker processed
};

} // MPI
} // Minotaur