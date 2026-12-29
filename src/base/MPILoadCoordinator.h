#pragma once
#include <vector>
#include <deque>
#include <mpi.h>
#include "MPISubproblem.h"
#include "MPIOutbox.h"
#include "Types.h"

namespace Minotaur {
namespace MPI {

class MPILoadCoordinator {
public:
    explicit MPILoadCoordinator(int numWorkers);
    void addSubproblem(const Subproblem& s) { pool_.push_back(s); }
    void setIncumbent(const Incumbent& i) { inc_ = i; }
    /// Sent along with every task (E3): what the master learned in ramp-up.
    void setPseudocosts(const Pseudocosts& pc) { pc_ = pc; }
    /// No task is handed out after this time (on the MPI_Wtime clock).
    void setDeadline(double t) { deadline_ = t; }
    /// Give up waiting for workers at this time (on the MPI_Wtime clock).
    void setHangTime(double t) { hangTime_ = t; }
    void run();
    /// True if run() gave up. Some workers never answered; the caller must MPI_Abort.
    bool hung() const { return hung_; }
    void printStats() const;

    const std::vector<SubResult>& results() const { return results_; }
    const Incumbent& incumbent() const { return inc_; }
    int prunedAtDispatch() const { return pruned_; }
    int relayedUpdates() const { return relayed_; }
    /// Failed NLP solves on the workers, in finished and in failed tasks.
    const EngineCounts& engineCounts() const { return engine_; }

    /// Global lower bound after run(): the smallest bound of any unsolved part
    /// of the tree (tasks left in the pool, tasks stopped early or given up, tasks
    /// of workers that never answered), at most the
    /// incumbent value.
    double lowerBound() const;
    /// Global status after run(). SolvedOptimal and SolvedInfeasible are
    /// returned only if nothing that matters was left unsolved.
    SolveStatus status() const;

private:
    int numWorkers_, totalWorkers_;
    std::vector<char> busy_, pendingReq_;
    std::deque<int> parked_;
    std::vector<double> parkedSince_, idleTime_;
    std::vector<Subproblem> pool_;
    std::vector<SubResult> results_;
    std::vector<Subproblem> failed_;     // failed twice: given up
    int retries_ = 0;
    EngineCounts engine_;
    Incumbent inc_;
    Pseudocosts pc_;
    int pruned_, relayed_, nextId_, rr_;
    int reqSent_, emptyReplies_, donations_, nodesDonated_;
    bool donateOn_;
    double deadline_, hangTime_;
    bool hung_;
    std::vector<char> terminated_;   // TERMINATE was sent
    std::vector<int> taskId_;        // task last sent to each worker
    std::vector<double> sentAt_;     // and when
    bool timedOut_;                  // open tasks were left in the pool at the deadline
    std::vector<double> taskLb_;     // bound of the task last sent to each worker

    double timeLeft_() const { return deadline_ - MPI_Wtime(); }
    bool pastDeadline_() const { return MPI_Wtime() >= deadline_; }

    bool waitMessage_(MPI_Status& st);
    bool takeTask_(Subproblem& s);
    void sendTask_(int w, const Subproblem& s);
    void park_(int w);
    void unparkTime_(int w);
    void requestDonation_();
    void serveParked_();
    void maybeFinish_();
    int  countBusy_() const;
    int  countPending_() const;

    MPIOutbox outbox_;
};

} // MPI
} // Minotaur