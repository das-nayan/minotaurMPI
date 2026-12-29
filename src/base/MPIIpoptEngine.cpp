#include "MPIIpoptEngine.h"

#include <cstdlib>
#include <iostream>
#include <sstream>

#ifdef USE_IPOPT
#include "coin-or/IpIpoptApplication.hpp"
#include "coin-or/IpSolveStatistics.hpp"
#include "coin-or/IpTNLP.hpp"
#endif

#include "EngineFactory.h"
#include "NLPEngine.h"
#include "Problem.h"
#ifdef USE_IPOPT
#include "IpoptEngineTnlp.h"
#endif

namespace Minotaur {
namespace MPI {

#ifdef USE_IPOPT

MPIIpoptEngine::MPIIpoptEngine(EnvPtr env, EngineCounts* counts, Timing* timing,
                               const std::string& who)
    : IpoptEngine(env), env_(env), counts_(counts), timing_(timing), who_(who) {
    const char* e = getenv("MPI_NLP_FALLBACK");
    on_ = !(e && std::string(e) == "0");
}

bool MPIIpoptEngine::failed_() const {
    return status_ == EngineError || status_ == ProvenUnbounded ||
           status_ == EngineUnknownStatus || (status_ == EngineIterationLimit && !strBr_);
}

EngineStatus MPIIpoptEngine::solve() {
    WarmStartPtr ws = const_cast<WarmStartPtr>(getWarmStart());
    cold_ = !(ws && ws->hasInfo());
    IpoptEngine::solve();
    if (failed_()) {
        ++counts_->failures;
        if (strBr_) ++counts_->failuresSB;
        if (on_) {
            TimeIn c(*timing_, timing_->fallback);
            ++counts_->retries;
            if (retry_()) {
                ++counts_->rescued;
                if (strBr_) ++counts_->rescuedSB;
            }
        }
    }
    return status_;
}

// Solve the loaded problem again. True if the fallback has a result; then it is in place.
bool MPIIpoptEngine::retry_() {
    const std::string before = getStatusString();
    IpoptSolution* s = new IpoptSolution(0, INFINITY, p_);      // empty: no starting point
    Ipopt::ApplicationReturnStatus st = Ipopt::Internal_Error;
    int iters = 0;
    {
        // same options as the core's engine, except for the fallback set
        Ipopt::SmartPtr<Ipopt::IpoptApplication> app = new Ipopt::IpoptApplication();
        app->Options()->SetIntegerValue("print_level", 0);
        app->Options()->SetStringValue("expect_infeasible_problem", "yes");
        app->Options()->SetStringValue("warm_start_init_point", "no");     // fallback set
        app->Options()->SetStringValue("mu_strategy", "monotone");         // the core: adaptive
        app->Options()->SetIntegerValue("max_iter", fallbackIterLimit_);
        app->Initialize();
        Ipopt::SmartPtr<Ipopt::TNLP> nlp = new Ipopt::IpoptFunInterface(env_, p_, s);
        st = app->OptimizeTNLP(nlp);
        Ipopt::SmartPtr<Ipopt::SolveStatistics> stats = app->Statistics();
        if (Ipopt::IsValid(stats)) iters = stats->IterationCount();
    }

    // Only a proper end counts. "Restoration failed" proves nothing here.
    bool ok = false;
    if ((st == Ipopt::Solve_Succeeded || st == Ipopt::Solved_To_Acceptable_Level) &&
        s->getPrimal()) {
        ok = true;
        status_ = ProvenLocalOptimal;
    } else if (st == Ipopt::Infeasible_Problem_Detected) {
        ok = true;
        status_ = ProvenLocalInfeasible;
    }
    // Write into the engine's own solution object: its function interface and its warm
    // start point to the same one.
    IpoptSolution* own = ok ? const_cast<IpoptSolution*>(
                                  dynamic_cast<const IpoptSolution*>(getSolution())) : 0;
    if (own && s->getPrimal()) {
        own->setPrimal(s->getPrimal());
        own->setObjValue(s->getObjValue());
        if (s->getDualOfCons()) own->setDualOfCons(s->getDualOfCons());
        own->setDualOfVars(s->getLowerDualOfVars(), s->getUpperDualOfVars());
    }

    std::ostringstream o;                                // one piece: ranks share the output
    o << who_ << "NLP " << (strBr_ ? "strong-branching" : "node") << " solve failed (" << before
      << (cold_ ? ", cold start" : ", warm start") << "), fallback " << (ok ? "ok: " + getStatusString() : std::string("failed too"))
      << ", Ipopt status " << (int)st << ", " << iters << " iterations\n";
    std::cout << o.str() << std::flush;
    delete s;
    return ok;
}

#endif

EnginePtr newNLPEngine(EnvPtr env, EngineCounts* counts, Timing* timing, const std::string& who) {
    EngineFactory efac(env);
    EnginePtr e = efac.getNLPEngine();
#ifdef USE_IPOPT
    if (e && e->getName() == "ipopt") {
        delete e;
        e = new MPIIpoptEngine(env, counts, timing, who);
    }
#endif
    return e;
}

} // MPI
} // Minotaur
