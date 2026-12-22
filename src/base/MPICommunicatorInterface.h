#pragma once

#include <vector>
#include "MPITag.h"

namespace Minotaur {
namespace MPI {

constexpr int ANY_SOURCE = -1;
constexpr MPITag ANY_TAG = static_cast<MPITag>(-1);

struct Message {
    std::vector<char> payload;
    int source_rank;
    MPITag tag;
};

class MPICommunicatorInterface {
public:
    virtual ~MPICommunicatorInterface() = default;

    virtual int rank() const = 0;
    virtual int size() const = 0;

    // Point-to-point communication
    virtual void send(const std::vector<char>& data, int dest_rank, MPITag tag) = 0;
    virtual Message receive(int source_rank, MPITag tag) = 0;
    virtual bool probe(int source_rank, MPITag tag, Message& out_metadata) = 0;

    // Collective communication
    // Broadcasts data from root_rank to all other ranks in the communicator
    virtual void bcast(std::vector<char>& data, int root_rank) = 0;
};

} // namespace MPI
} // namespace Minotaur