#pragma once
#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <string>
#include "EngineFactory.h"
#include "Environment.h"
#include "IntVarHandler.h"
#include "LinearHandler.h"
#include "LPEngine.h"
#include "MPIIncSync.h"
#include "MPIIpoptEngine.h"
#include "MPINlPresHandler.h"
#include "MPIPseudocosts.h"
#include "MPIReliabilityBrancher.h"
#include "NLPEngine.h"
#include "NodeIncRelaxer.h"
#include "Option.h"
#include "Problem.h"
#include "ProblemSize.h"
#include "RCHandler.h"
#include "Relaxation.h"
#include "SOS1Handler.h"
#include "SOS2Handler.h"

namespace Minotaur {
namespace MPI {

// last integer on the first line containing `key`; -1 if not found
inline int statCount(const std::string& text, const std::string& key) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.find(key) == std::string::npos) continue;
        size_t e = line.find_last_of("0123456789");
        if (e == std::string::npos) continue;
        size_t b = line.find_last_not_of("0123456789", e);
        return atoi(line.substr(b == std::string::npos ? 0 : b + 1).c_str());
    }
    return -1;
}

// number after the last '=' on the first line containing `key`; -1 if not found
inline double statValue(const std::string& text, const std::string& key) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.find(key) == std::string::npos) continue;
        size_t e = line.rfind('=');
        if (e != std::string::npos) return atof(line.c_str() + e + 1);
    }
    return -1.0;
}

// Engine, handlers, node processor, brancher and relaxer for one tree search, built
// like Bnb::getBab_(). Used for every task on a worker and for the master's ramp-up.
// Call destroy() when done. After an exception, leak the objects instead: their state
// is unknown.
struct SubtreeSetup {
    EnginePtr engine = 0;
    HandlerVector handlers;
    NodeProcessorPtr nproc = 0;
    MPIReliabilityBrancher* br = 0;
    NodeIncRelaxerPtr nr = 0;
    Pseudocosts imported;        // the brancher keeps pointers to these
    UInt impReliable = 0;        // variables that start as reliable

    SubtreeSetup(const SubtreeSetup&) = delete;
    SubtreeSetup& operator=(const SubtreeSetup&) = delete;

    // `peers`: pseudocosts to start with, capped here (E1, MPI_PC_CAP).
    SubtreeSetup(EnvPtr env, ProblemPtr p, IncSync* sync, const Pseudocosts& peers) {
        OptionDBPtr options = env->getOptions();

        // engine
        EngineFactory efac(env);
        if (p->isLinear()) engine = efac.getLPEngine();
        if (!engine)       engine = newNLPEngine(env, &sync->engine, &sync->timing,
                                sync->rank ? "[Worker " + std::to_string(sync->rank) + "] "
                                           : std::string("[Master] "));
        if (!engine) throw TaskFailure("no engine available");

        // handlers
        SOS1HandlerPtr s1 = (SOS1HandlerPtr) new SOS1Handler(env, p);
        if (s1->isNeeded()) { s1->setModFlags(false, true); handlers.push_back(s1); }
        else delete s1;

        if (options->findBool("rc_fix")->getValue()) {
            RCHandlerPtr rc = (RCHandlerPtr) new RCHandler(env);
            rc->setModFlags(false, true);
            handlers.push_back(rc);
        }

        SOS2HandlerPtr s2 = (SOS2HandlerPtr) new SOS2Handler(env, p);
        if (s2->isNeeded()) { s2->setModFlags(false, true); handlers.push_back(s2); }
        else delete s2;

        IntVarHandlerPtr vh = (IntVarHandlerPtr) new IntVarHandler(env, p);
        handlers.push_back(vh);

        LinearHandlerPtr lh = (LinearHandlerPtr) new LinearHandler(env, p);
        if (options->findBool("presolve")->getValue()) {
            lh->setModFlags(false, true);
            handlers.push_back(lh);
        } else {
            delete lh;
        }

        if (!p->isLinear() && options->findBool("presolve")->getValue() &&
            options->findBool("use_native_cgraph")->getValue() &&
            options->findBool("nl_presolve")->getValue()) {
            NlPresHandlerPtr nlh = (NlPresHandlerPtr) new MPINlPresHandler(env, p);
            nlh->setModFlags(false, true);
            handlers.push_back(nlh);
        }

        // node processor
        if (handlers.size() > 1)
            nproc = (NodeProcessorPtr) new SyncPCBProcessor(env, engine, handlers, p, sync);
        else
            nproc = (NodeProcessorPtr) new SyncBndProcessor(env, engine, handlers, sync);

        // brancher
        UInt thresh = (p->getSize()->ints + p->getSize()->bins) / 10;
        thresh = std::min(std::max(thresh, (UInt)2), (UInt)4);
        imported = peers;
        const char* capEnv = getenv("MPI_PC_CAP");   // on by default, 0 = uncapped
        if (!capEnv || std::string(capEnv) != "0") {
            // below the threshold: a variable still needs one local
            // observation per direction before it counts as reliable
            imported.cap(thresh - 1);
        }
        for (size_t i = 0; i < imported.tu.size(); ++i)
            if (imported.tu[i] >= thresh && imported.td[i] >= thresh) ++impReliable;

        br = new MPIReliabilityBrancher(env, handlers, &imported.tu, &imported.td,
                                        &imported.su, &imported.sd, &sync->timing);
        br->setEngine(engine);
        br->setThresh(thresh);
        // ParReliabilityBrancher stores nodesProc + 1 as the last strong-branching
        // node, so 49 here gives the same cooldown as 50 in ReliabilityBrancher.
        br->setMinNodeDist(49);
        UInt depth = (UInt)p->getSize()->ints + p->getSize()->bins / 20 + 2;
        br->setMaxDepth(std::min(depth, (UInt)10));
        if (engine->getName() == "filter-sqp") br->setIterLim(5);
        nproc->setBrancher(br);

        // node relaxer + relaxation
        nr = (NodeIncRelaxerPtr) new NodeIncRelaxer(env, handlers);
        nr->setModFlag(false);
        RelaxationPtr rel = (RelaxationPtr) new Relaxation(p, env);
        rel->calculateSize();
        if (options->findBool("use_native_cgraph")->getValue() ||
            rel->isQP() || rel->isQuadratic()) {
            rel->setNativeDer();
        } else {
            rel->setJacobian(p->getJacobian());
            rel->setHessian(p->getHessian());
        }
        nr->setRelaxation(rel);
        nr->setEngine(engine);
    }

    std::string brancherStats() const {
        std::ostringstream s, o;
        br->writeStats(s);
        o << "brancher: calls=" << (long)statValue(s.str(), "times called")
          << " strBrCalls=" << (long)statValue(s.str(), "times relaxation solved")
          << " strTime=" << statValue(s.str(), "time in solving relaxations");
        return o.str();
    }

    void destroy() {                   // same order as Bnb::solve()
        for (HandlerVector::iterator it = handlers.begin(); it != handlers.end(); ++it)
            delete (*it);
        handlers.clear();
        delete engine; engine = 0;
        delete nr;     nr = 0;
        delete nproc;  nproc = 0;      // also deletes the brancher
        br = 0;
    }
};

} // MPI
} // Minotaur
