#pragma once

#include <mpi.h>
#include <string>
#include <stdexcept>

namespace Minotaur {
namespace MPI {

/**
 * @brief RAII wrapper for MPI initialization and finalization.
 * Instantiating this class initializes the MPI environment.
 * When it goes out of scope, it automatically calls MPI_Finalize().
 */
class MPIEnvironment {
public:
    // Constructor initializes MPI
    MPIEnvironment(int* argc, char*** argv);
    
    // Destructor safely finalizes MPI
    ~MPIEnvironment();

    // Prevent copying or moving. MPI is a global singleton state, 
    // so we should never accidentally duplicate this object.
    MPIEnvironment(const MPIEnvironment&) = delete;
    MPIEnvironment& operator=(const MPIEnvironment&) = delete;
    MPIEnvironment(MPIEnvironment&&) = delete;
    MPIEnvironment& operator=(MPIEnvironment&&) = delete;

    // Convenience getters for MPI_COMM_WORLD
    int world_rank() const { return rank_; }
    int world_size() const { return size_; }
    
    // Helpful for debugging cluster layouts
    std::string processor_name() const;

private:
    int rank_;
    int size_;
};

} // namespace MPI
} // namespace Minotaur