#pragma once
#include "Types.h"
#include "Problem.h"
#include "Environment.h"
#include "MPISubproblem.h"
#include "MPIIncSync.h"
#include "MPIOutbox.h"
#include "MPIPseudocosts.h"

namespace Minotaur {
namespace MPI {

class MPIWorker {
public:
    explicit MPIWorker(int rank) : rank_(rank), sync_(rank, &outbox_) { readSwitches_(); }
    void run(ProblemPtr p, EnvPtr env);
private:
    int rank_;
    double deadline_ = INFINITY;   // of the current task, on the env->getWTime() clock
    MPIOutbox outbox_;             // all sends to the master; before sync_, which uses it
    IncSync sync_;
    SubResult solveSubproblem_(ProblemPtr p, EnvPtr env,
                               const Subproblem& sub, const Incumbent& inc);
    bool donateReq_ = false;
    double donateHint_ = 1.0;      // NEW: parked workers the master reported
    long donatedTotal_ = 0;
    // F8: when and how much to donate (environment switches, see readSwitches_)
    int    donateMin_ = 0, donateBatch_ = 0;
    double donateInterval_ = 0, lastDonation_ = -INFINITY;
    void readSwitches_();
    bool pollDonateReq_();
    void sendDonation_(const std::vector<Subproblem>& v);
    Pseudocosts peer_;             // E1: learned in this worker's earlier tasks
    Pseudocosts masterPC_;         // E3: learned in the master's ramp-up, from the last task
};

} // MPI
} // Minotaur