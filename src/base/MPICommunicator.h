#pragma once

#include "MPICommunicatorInterface.h"

namespace Minotaur {
namespace MPI {

class MPICommunicator : public MPICommunicatorInterface {
public:
    MPICommunicator();
    ~MPICommunicator() override = default;

    int rank() const override;
    int size() const override;

    void send(const std::vector<char>& data, int dest_rank, MPITag tag) override;
    Message receive(int source_rank, MPITag tag) override;
    bool probe(int source_rank, MPITag tag, Message& out_metadata) override;
    void bcast(std::vector<char>& data, int root_rank) override;

private:
    int rank_;
    int size_;
};

} // namespace MPI
} // namespace Minotaur