#pragma once
#include <vector>
#include <deque>
#include <mpi.h>
#include "MPISubproblem.h"
#include <memory>

namespace Minotaur {
namespace MPI {

class MPILoadCoordinator {
public:
    explicit MPILoadCoordinator(int numWorkers);
    void addSubproblem(const Subproblem& s) { pool_.push_back(s); }
    void setIncumbent(const Incumbent& i) { inc_ = i; }
    void run();
    void printStats() const;

    const std::vector<SubResult>& results() const { return results_; }
    const Incumbent& incumbent() const { return inc_; }
    int prunedAtDispatch() const { return pruned_; }
    int relayedUpdates() const { return relayed_; }

private:
    int numWorkers_, totalWorkers_;
    std::vector<char> busy_, pendingReq_;
    std::deque<int> parked_;
    std::vector<double> parkedSince_, idleTime_;
    std::vector<Subproblem> pool_;
    std::vector<SubResult> results_;
    Incumbent inc_;
    int pruned_, relayed_, nextId_, rr_;
    int reqSent_, emptyReplies_, donations_, nodesDonated_;
    bool donateOn_;

    bool takeTask_(Subproblem& s);
    void sendTask_(int w, const Subproblem& s);
    void park_(int w);
    void unparkTime_(int w);
    void requestDonation_();
    void serveParked_();
    void maybeFinish_();
    int  countBusy_() const;
    int  countPending_() const;

    typedef std::shared_ptr<std::vector<double>> Buf;
    std::vector<std::pair<MPI_Request, Buf>> outbox_;
    void isend_(int w, Buf msg, int tag);
    void progress_();
};

} // MPI
} // Minotaur