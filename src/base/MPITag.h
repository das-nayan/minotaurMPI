#pragma once

#include <cstdint>

namespace Minotaur {
namespace MPI {

/**
 * @brief Strongly typed message tags for BnbParMPI communication.
 * Use the toInt() helper when passing to raw MPI_Send/MPI_Recv calls.
 */
enum class MPITag : int {
    // Worker to Master Messages
    REQ_WORK = 100,         // Worker is idle and requesting a node to evaluate
    // RETURN_NODES = 101,  // Worker finished evaluating and is sending new branches back
    RETURN_RESULT = 101,    // replaces RETURN_NODES — sends UB/LB/status back
    DONATE     = 102,       // Worker -> Master: list of donated subproblems (may be empty)
    TASK_FAILED = 103,      // Worker -> Master: instead of RETURN_RESULT, the task to retry

    // Master to Worker Messages
    SEND_NODE = 200,    // Master sending a serialized node for the worker to process
    NO_WORK = 201,      // Master telling worker the pool is currently empty (wait/spin)
    REQ_DONATE = 202,   // Master -> Worker: please donate open nodes

    // Global State & Termination
    UPDATE_INCUMBENT = 300,     // Point-to-point or broadcast update for a new global upper/lower bound
    TOKEN_PASS = 301,           // Dijkstra-Safra token passing for termination detection
    TERMINATE = 302             // Master broadcasting that the search space is exhausted; shut down
};

/**
 * @brief Worker state tracking for the Master's LoadCoordinator.
 */
enum class MPIWorkerStatus : int {
    WORKER_IDLE = 0,
    WORKER_BUSY = 1
};

// Utility cast helpers for raw MPI C-API integration
inline constexpr int toInt(MPITag tag) {
    return static_cast<int>(tag);
}

inline constexpr int toInt(MPIWorkerStatus status) {
    return static_cast<int>(status);
}

} // namespace MPI
} // namespace Minotaur