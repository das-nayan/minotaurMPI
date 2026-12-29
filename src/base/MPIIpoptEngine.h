#pragma once
#include <string>
#include "Environment.h"
#include "IpoptEngine.h"
#include "MPISubproblem.h"
#include "MPITiming.h"

namespace Minotaur {
namespace MPI {

// Ipopt with one retry. If a solve fails, the same problem is solved once more by a new
// Ipopt object with fixed fallback options: cold start, mu_strategy monotone, higher
// iteration limit. The core uses adaptive. The strategy has to differ, because the first
// solve of a task is a cold start already and would fail again in the same way.
// If the retry works, its result replaces the failed one, so the node processor, the
// brancher and the warm starts all see the good point. If not, the first result stays and
// everything goes on as without the fallback.
//
// All NLP solves of a tree search go through solve(): node relaxations and strong
// branching. Without a failure, this class does nothing.
//
// Failures: EngineError, ProvenUnbounded ("diverging iterates": the problems are convex
// and the root was bounded) and, for node relaxations only, EngineIterationLimit. In
// strong branching the limit is 25 on purpose. Not visible here: the core reports
// Ipopt's "restoration failed" as ProvenLocalInfeasible.
//
// MPI_NLP_FALLBACK=0 turns the retry off; failures are still counted.
class MPIIpoptEngine : public IpoptEngine {
public:
    MPIIpoptEngine(EnvPtr env, EngineCounts* counts, Timing* timing, const std::string& who);

    EngineStatus solve() override;
    void load(ProblemPtr p) override { p_ = p; IpoptEngine::load(p); }
    void clear() override { p_ = 0; IpoptEngine::clear(); }
    void enableStrBrSetup() override { strBr_ = true; IpoptEngine::enableStrBrSetup(); }
    void disableStrBrSetup() override { strBr_ = false; IpoptEngine::disableStrBrSetup(); }

private:
    static const int fallbackIterLimit_ = 10000;     // the core uses 3000

    EnvPtr env_;
    ProblemPtr p_ = 0;
    bool strBr_ = false, on_;
    bool cold_ = true;                               // no warm start for the last solve; for the log
    EngineCounts* counts_;
    Timing* timing_;
    std::string who_;                                // for the log

    bool failed_() const;
    bool retry_();
};

// The engine for NLP relaxations: the one Minotaur would choose, with the fallback if it
// is Ipopt. 0 if there is none.
EnginePtr newNLPEngine(EnvPtr env, EngineCounts* counts, Timing* timing, const std::string& who);

} // MPI
} // Minotaur
