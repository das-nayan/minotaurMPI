#pragma once
#include <cstdlib>
#include <mpi.h>
#include <sstream>
#include <string>

namespace Minotaur {
namespace MPI {

// Where a worker's wall time goes. On with MPI_TIMING=1. Off by default: then no clock is
// read and nothing is printed, so all that is left is a test of `on`.
struct Timing {
    bool on;
    double begin = 0;            // start of MPIWorker::run()
    double idleFirst = 0;        // waiting for the first task (the master's ramp-up)
    double idle = 0;             // waiting for a later task
    double idleEnd = 0;          // the last wait, answered by TERMINATE
    double comm = 0;             // sending, receiving, incumbents, donations
    double task = 0;             // solveSubproblem_, the next five included
    double setup = 0;            // engine, handlers, brancher, relaxation, bounds
    double tree = 0;             // the subtree solver, process and part of comm included
    double teardown = 0;         // statistics and deleting everything
    double process = 0;          // NodeProcessor::process, brancher included
    double brancher = 0;         // findBranches, strong-branching solves included
    double fallback = 0;         // second Ipopt solves after a failure (not in nlp)
    double failed = 0;           // tasks that ended in a TaskFailure (also in task)
    // From the engine's own statistics. Its clock is CPU time, which equals wall time
    // if the rank has a core to itself (compare cpu with task).
    double nlp = 0, nlpSB = 0;   // all solves, and strong-branching solves only
    double cpu = 0;              // CPU time of the tasks
    long solves = 0, solvesSB = 0, iters = 0, itersSB = 0, nodes = 0, tasks = 0;

    Timing() : on(false) {
        const char* e = getenv("MPI_TIMING");
        on = e && std::string(e) != "0";
    }
    static double now() { return MPI_Wtime(); }

    std::string line() const {
        std::ostringstream o;
        o << "timing: wall=" << now() - begin << " idleFirst=" << idleFirst << " idle=" << idle
          << " idleEnd=" << idleEnd << " comm=" << comm << " task=" << task << " setup=" << setup
          << " tree=" << tree << " teardown=" << teardown << " process=" << process
          << " brancher=" << brancher << " failed=" << failed << " fallback=" << fallback << " nlp=" << nlp
          << " nlpSB=" << nlpSB << " cpu=" << cpu << " solves=" << solves
          << " solvesSB=" << solvesSB << " iters=" << iters << " itersSB=" << itersSB
          << " nodes=" << nodes << " tasks=" << tasks;
        return o.str();
    }
};

// Adds the time until the end of the scope to `sum`.
class TimeIn {
public:
    TimeIn(const Timing& t, double& sum) : sum_(t.on ? &sum : 0), start_(t.on ? Timing::now() : 0) {}
    ~TimeIn() { if (sum_) *sum_ += Timing::now() - start_; }
    TimeIn(const TimeIn&) = delete;
    TimeIn& operator=(const TimeIn&) = delete;
private:
    double* sum_;
    double start_;
};

} // MPI
} // Minotaur
