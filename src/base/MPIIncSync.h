#pragma once
#include <vector>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <mpi.h>
#include "MPITag.h"
#include "MPISubproblem.h"
#include "BndProcessor.h"
#include "PCBProcessor.h"
#include "Solution.h"
#include "SolutionPool.h"

namespace Minotaur {
namespace MPI {

// Per-worker incumbent state. Persists across tasks.
struct IncSync {
    int rank, nvars;
    double known;                    // best value this worker knows about
    std::vector<double> knownX;
    int received, published;         // per-task counters
    bool ownFound, injected, enabled;

    explicit IncSync(int r)
        : rank(r), nvars(0), known(INFINITY), received(0), published(0),
          ownFound(false), injected(false),
          enabled(getenv("MPI_NO_SYNC") == 0) {}   // MPI_NO_SYNC=1 -> Phase A behaviour

    // m = [value, x...]
    void absorb(const std::vector<double>& m) {
        if (m.size() < 2 || m[0] >= known - 1e-9) return;
        known = m[0];
        knownX.assign(m.begin() + 1, m.end());
        ++received;
    }

    void beginTask(const Incumbent& inc, int n) {
        nvars = n;
        ownFound = injected = false;
        if (inc.has()) {
            std::vector<double> m(1, inc.value);
            m.insert(m.end(), inc.x.begin(), inc.x.end());
            absorb(m);
        }
        received = published = 0;
    }

    void drain() {                   // pull all pending updates from the master
        if (!enabled) return;
        while (true) {
            int flag = 0; MPI_Status st;
            MPI_Iprobe(0, toInt(MPITag::UPDATE_INCUMBENT), MPI_COMM_WORLD, &flag, &st);
            if (!flag) break;
            int cnt; MPI_Get_count(&st, MPI_DOUBLE, &cnt);
            std::vector<double> m(cnt);
            MPI_Recv(m.data(), cnt, MPI_DOUBLE, 0, toInt(MPITag::UPDATE_INCUMBENT),
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            absorb(m);
        }
    }

    void inject(SolutionPoolPtr sp) {
        injected = false;
        if (!enabled || knownX.empty()) return;
        if (known < sp->getBestSolutionValue() - 1e-9) {
            sp->addSolution(knownX.data(), known);
            injected = true;
            std::cout << "[Worker " << rank << "] using incumbent " << known << "\n";
        }
    }

    void publish(SolutionPoolPtr sp) {
        double v = sp->getBestSolutionValue();
        if (v < known - 1e-9 && sp->getBestSolution()) {
            const double* px = sp->getBestSolution()->getPrimal();
            known = v;
            knownX.assign(px, px + nvars);
            ownFound = true;
            if (!enabled) return;
            std::vector<double> m(1, v);
            m.insert(m.end(), knownX.begin(), knownX.end());
            MPI_Send(m.data(), (int)m.size(), MPI_DOUBLE, 0,
                     toInt(MPITag::UPDATE_INCUMBENT), MPI_COMM_WORLD);
            ++published;
            std::cout << "[Worker " << rank << "] found incumbent " << v << "\n";
        }
    }
};

class SyncPCBProcessor : public PCBProcessor {
public:
    SyncPCBProcessor(EnvPtr env, EnginePtr e, HandlerVector h, ProblemPtr orig, IncSync* s)
        : PCBProcessor(env, e, h, orig), sync_(s) {}
    void process(NodePtr n, RelaxationPtr r, SolutionPoolPtr sp) override {
        sync_->drain();
        sync_->inject(sp);
        PCBProcessor::process(n, r, sp);
        sync_->publish(sp);
    }
    bool foundNewSolution() override {
        return sync_->injected || PCBProcessor::foundNewSolution();
    }
private:
    IncSync* sync_;
};

class SyncBndProcessor : public BndProcessor {
public:
    SyncBndProcessor(EnvPtr env, EnginePtr e, HandlerVector h, IncSync* s)
        : BndProcessor(env, e, h), sync_(s) {}
    void process(NodePtr n, RelaxationPtr r, SolutionPoolPtr sp) override {
        sync_->drain();
        sync_->inject(sp);
        BndProcessor::process(n, r, sp);
        sync_->publish(sp);
    }
    bool foundNewSolution() override {
        return sync_->injected || BndProcessor::foundNewSolution();
    }
private:
    IncSync* sync_;
};

} // MPI
} // Minotaur