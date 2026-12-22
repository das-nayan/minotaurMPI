#pragma once
#include "Types.h"
#include "Problem.h"
#include "Environment.h"
#include "MPISubproblem.h"
#include "MPIIncSync.h"

namespace Minotaur {
namespace MPI {

class MPIWorker {
public:
    explicit MPIWorker(int rank) : rank_(rank), sync_(rank) {}
    void run(ProblemPtr p, EnvPtr env);
private:
    int rank_;
    IncSync sync_;
    SubResult solveSubproblem_(ProblemPtr p, EnvPtr env,
                               const Subproblem& sub, const Incumbent& inc);
    bool donateReq_ = false;
    double donateHint_ = 1.0;      // NEW: parked workers the master reported
    long donatedTotal_ = 0;
    bool pollDonateReq_();
    void sendDonation_(const std::vector<Subproblem>& v);
    // E1: pseudocost history kept across this worker's tasks
    // counts, and weighted sums (sum of avg*count), indexed by variable
    UIntVector   peerTU_, peerTD_;
    DoubleVector peerSU_, peerSD_;
};

} // MPI
} // Minotaur