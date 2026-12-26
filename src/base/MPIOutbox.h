#pragma once
#include <memory>
#include <utility>
#include <vector>
#include <mpi.h>
#include "MPITag.h"

namespace Minotaur {
namespace MPI {

// Non-blocking sends of double arrays, used by the master and the workers. Each
// buffer stays alive until its send has completed. Messages between two ranks still
// arrive in the order they were sent, which termination detection relies on.
class MPIOutbox {
public:
    typedef std::shared_ptr<std::vector<double>> Buf;

    MPIOutbox() : peak_(0) {}
    MPIOutbox(const MPIOutbox&) = delete;
    MPIOutbox& operator=(const MPIOutbox&) = delete;

    void send(int dest, Buf msg, MPITag tag) {
        progress();
        MPI_Request r;
        MPI_Isend(msg->data(), (int)msg->size(), MPI_DOUBLE, dest, toInt(tag),
                  MPI_COMM_WORLD, &r);
        pending_.push_back(std::make_pair(r, msg));
        if (pending_.size() > peak_) peak_ = pending_.size();
    }
    void send(int dest, std::vector<double> msg, MPITag tag) {
        send(dest, std::make_shared<std::vector<double>>(std::move(msg)), tag);
    }

    // Drop completed sends. Large messages only move while the sender is inside MPI,
    // so call this regularly. Costs nothing if the outbox is empty.
    void progress() {
        for (size_t i = 0; i < pending_.size(); ) {
            int done = 0;
            MPI_Test(&pending_[i].first, &done, MPI_STATUS_IGNORE);
            if (done) { pending_[i] = pending_.back(); pending_.pop_back(); }
            else ++i;
        }
    }

    void waitAll() {
        for (auto& p : pending_) MPI_Wait(&p.first, MPI_STATUS_IGNORE);
        pending_.clear();
    }

    // Before MPI_Abort: pending sends may still read the buffers, so leak them.
    void abandon() {
        new std::vector<std::pair<MPI_Request, Buf>>(std::move(pending_));
        pending_.clear();
    }

    size_t peak() const { return peak_; }      // most sends pending at once

private:
    std::vector<std::pair<MPI_Request, Buf>> pending_;
    size_t peak_;
};

} // MPI
} // Minotaur
