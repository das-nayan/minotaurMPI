#include "MPIEnvironment.h"
#include <iostream>

namespace Minotaur {
namespace MPI {

MPIEnvironment::MPIEnvironment(int* argc, char*** argv) : rank_(-1), size_(-1) {
    int initialized = 0;
    MPI_Initialized(&initialized);
    
    if (!initialized) {
        // Initialize MPI. If you plan to mix OpenMP on the worker node later, 
        // you would use MPI_Init_thread here instead.
        if (MPI_Init(argc, argv) != MPI_SUCCESS) {
            throw std::runtime_error("Fatal: Failed to initialize MPI.");
        }
    }

    // Cache the world rank and size so we don't have to query them repeatedly
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
}

MPIEnvironment::~MPIEnvironment() {
    int finalized = 0;
    MPI_Finalized(&finalized);
    
    if (!finalized) {
        MPI_Finalize();
    }
}

std::string MPIEnvironment::processor_name() const {
    char name[MPI_MAX_PROCESSOR_NAME];
    int len;
    MPI_Get_processor_name(name, &len);
    return std::string(name, len);
}

} // namespace MPI
} // namespace Minotaur