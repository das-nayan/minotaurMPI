#include "MPICommunicator.h"
#include <mpi.h>
#include <stdexcept>

namespace Minotaur {
namespace MPI {

MPICommunicator::MPICommunicator() {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
}

int MPICommunicator::rank() const { return rank_; }
int MPICommunicator::size() const { return size_; }

void MPICommunicator::send(const std::vector<char>& data, int dest_rank, MPITag tag) {
    int count = static_cast<int>(data.size());
    MPI_Send(data.data(), count, MPI_CHAR, dest_rank, static_cast<int>(tag), MPI_COMM_WORLD);
}

Message MPICommunicator::receive(int source_rank, MPITag tag) {
    int mpi_source = (source_rank == ANY_SOURCE) ? MPI_ANY_SOURCE : source_rank;
    int mpi_tag = (tag == ANY_TAG) ? MPI_ANY_TAG : static_cast<int>(tag);
    
    MPI_Status status;
    MPI_Probe(mpi_source, mpi_tag, MPI_COMM_WORLD, &status);
    
    int count = 0;
    MPI_Get_count(&status, MPI_CHAR, &count);
    
    Message msg;
    msg.payload.resize(count);
    msg.source_rank = status.MPI_SOURCE;
    msg.tag = static_cast<MPITag>(status.MPI_TAG);
    
    MPI_Recv(msg.payload.data(), count, MPI_CHAR, 
             status.MPI_SOURCE, status.MPI_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
             
    return msg;
}

bool MPICommunicator::probe(int source_rank, MPITag tag, Message& out_metadata) {
    int mpi_source = (source_rank == ANY_SOURCE) ? MPI_ANY_SOURCE : source_rank;
    int mpi_tag = (tag == ANY_TAG) ? MPI_ANY_TAG : static_cast<int>(tag);
    
    int flag = 0;
    MPI_Status status;
    MPI_Iprobe(mpi_source, mpi_tag, MPI_COMM_WORLD, &flag, &status);
    
    if (flag) {
        out_metadata.source_rank = status.MPI_SOURCE;
        out_metadata.tag = static_cast<MPITag>(status.MPI_TAG);
        MPI_Get_count(&status, MPI_CHAR, &flag);
        out_metadata.payload.resize(flag); 
        return true;
    }
    return false;
}

void MPICommunicator::bcast(std::vector<char>& data, int root_rank) {
    int count = static_cast<int>(data.size());
    MPI_Bcast(&count, 1, MPI_INT, root_rank, MPI_COMM_WORLD);
    
    if (rank_ != root_rank) {
        data.resize(count);
    }
    MPI_Bcast(data.data(), count, MPI_CHAR, root_rank, MPI_COMM_WORLD);
}

} // namespace MPI
} // namespace Minotaur