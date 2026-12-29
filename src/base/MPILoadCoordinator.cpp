#include "MPILoadCoordinator.h"
#include "MPITag.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <sstream>

namespace Minotaur {
namespace MPI {

MPILoadCoordinator::MPILoadCoordinator(int n)
    : numWorkers_(n), totalWorkers_(n),
      busy_(n + 1, 0), pendingReq_(n + 1, 0),
      parkedSince_(n + 1, 0.0), idleTime_(n + 1, 0.0),
      pruned_(0), relayed_(0), nextId_(1000000), rr_(0),
      reqSent_(0), emptyReplies_(0), donations_(0), nodesDonated_(0),
      donateOn_(getenv("MPI_NO_DONATE") == 0),
      deadline_(INFINITY), hangTime_(INFINITY), hung_(false),
      terminated_(n + 1, 0), taskId_(n + 1, 0), sentAt_(n + 1, 0.0), timedOut_(false), taskLb_(n + 1, -INFINITY) {}


int MPILoadCoordinator::countBusy_() const {
    int c = 0;
    for (int w = 1; w <= totalWorkers_; ++w) c += busy_[w];
    return c;
}
int MPILoadCoordinator::countPending_() const {
    int c = 0;
    for (int w = 1; w <= totalWorkers_; ++w) c += pendingReq_[w];
    return c;
}

bool MPILoadCoordinator::takeTask_(Subproblem& s) {
    while (!pool_.empty()) {
        auto it = std::min_element(pool_.begin(), pool_.end(),
            [](const Subproblem& a, const Subproblem& b){ return a.lb < b.lb; });
        if (it->lb >= inc_.value - 1e-6) { pool_.erase(it); ++pruned_; continue; }
        if (pastDeadline_()) { timedOut_ = true; return false; }   // stays in the pool
        s = *it;
        pool_.erase(it);
        return true;
    }
    return false;
}

void MPILoadCoordinator::sendTask_(int w, const Subproblem& s) {
    outbox_.send(w, packTask(s, inc_, timeLeft_(), pc_), MPITag::SEND_NODE);
    busy_[w] = 1;
    taskLb_[w] = s.lb;
    taskId_[w] = s.id;
    sentAt_[w] = MPI_Wtime();
    std::cout << "[Master] Task " << s.id << " (lb=" << s.lb << ", "
              << s.bounds.size() << " bounds, UB sent=" << inc_.value
              << ") -> worker " << w << "\n";
}

void MPILoadCoordinator::park_(int w) {
    parked_.push_back(w);
    parkedSince_[w] = MPI_Wtime();
}

void MPILoadCoordinator::unparkTime_(int w) {
    idleTime_[w] += MPI_Wtime() - parkedSince_[w];
}

// at most one outstanding request per parked worker, one per busy worker
void MPILoadCoordinator::requestDonation_() {
    if (!donateOn_ || pastDeadline_()) return;
    if (countPending_() >= (int)parked_.size()) return;
    for (int i = 0; i < totalWorkers_; ++i) {
        rr_ = rr_ % totalWorkers_ + 1;
        int w = rr_;
        if (busy_[w] && !pendingReq_[w]) {
            outbox_.send(w, std::vector<double>(1, (double)parked_.size()),
                         MPITag::REQ_DONATE);
            pendingReq_[w] = 1;
            ++reqSent_;
            std::cout << "[Master] REQ_DONATE -> worker " << w
                      << " (" << parked_.size() << " parked)\n";
            return;
        }
    }
}

void MPILoadCoordinator::serveParked_() {
    Subproblem s;
    while (!parked_.empty() && takeTask_(s)) {
        int w = parked_.front();
        parked_.pop_front();
        unparkTime_(w);
        sendTask_(w, s);
    }
}

void MPILoadCoordinator::maybeFinish_() {
    if ((!pool_.empty() && !timedOut_) || countBusy_() > 0 || countPending_() > 0) return;
    while (!parked_.empty()) {
        int w = parked_.front();
        parked_.pop_front();
        unparkTime_(w);
        outbox_.send(w, std::vector<double>(1, 0.0), MPITag::TERMINATE);
        terminated_[w] = 1;
        --numWorkers_;
    }
}

// Wait for the next message. A blocking MPI_Probe would wait forever for a worker
// that hangs, so poll instead. False: the hang time has passed.
bool MPILoadCoordinator::waitMessage_(MPI_Status& st) {
    int flag = 0;
    while (true) {
        MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, &st);
        if (flag) return true;
        if (MPI_Wtime() >= hangTime_) return false;
    }
}

void MPILoadCoordinator::run() {
    std::cout << "[Master] " << pool_.size() << " subproblems, " << numWorkers_
              << " workers, initial UB=" << inc_.value
              << (donateOn_ ? ", donation ON" : ", donation OFF") << "\n";

    while (numWorkers_ > 0) {
        outbox_.progress();
        MPI_Status st;
        if (!waitMessage_(st)) {
            hung_ = true;
            for (int w = 1; w <= totalWorkers_; ++w) {
                if (terminated_[w] ||
                    std::find(parked_.begin(), parked_.end(), w) != parked_.end()) continue;
                std::ostringstream o;             // one piece: other ranks share the output
                o << "[Master] HANG: no answer from worker " << w;
                if (busy_[w]) o << " (task " << taskId_[w] << ", sent "
                                << MPI_Wtime() - sentAt_[w] << " s ago)";
                else          o << " (no task)";
                o << "\n";
                std::cerr << o.str() << std::flush;
            }
            outbox_.abandon();
            return;
        }
        int cnt;
        MPI_Get_count(&st, MPI_DOUBLE, &cnt);
        std::vector<double> buf(cnt);
        MPI_Recv(buf.data(), cnt, MPI_DOUBLE, st.MPI_SOURCE, st.MPI_TAG,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        int src = st.MPI_SOURCE, tag = st.MPI_TAG;

        if (tag == toInt(MPITag::REQ_WORK)) {
            Subproblem s;
            if (takeTask_(s)) {
                sendTask_(src, s);
            } else {
                park_(src);
                requestDonation_();
                maybeFinish_();
            }

        } else if (tag == toInt(MPITag::RETURN_RESULT)) {
            busy_[src] = 0;
            SubResult r = unpackResult(buf);
            r.worker = src;
            r.lb = std::max(r.lb, taskLb_[src]);    // never weaker than the parent's bound
            results_.push_back(r);
            engine_.add(r.engine);
            std::cout << "[Master] Result task " << r.taskId << " from worker "
                      << src << ": UB=" << r.ub << " nodes=" << r.nodes << "\n";
            if (r.inc.has() && r.ub < inc_.value) {
                inc_ = r.inc;
                std::cout << "[Master] New incumbent " << inc_.value << "\n";
            }
            maybeFinish_();

        } else if (tag == toInt(MPITag::TASK_FAILED)) {
            busy_[src] = 0;
            EngineCounts c;
            Subproblem s = unpackFailed(buf, c);
            engine_.add(c);
            s.lb = taskLb_[src];
            ++s.tries;
            // Nodes it donated before failing are solved twice, which is harmless.
            if (s.tries < 2) {
                ++retries_;
                pool_.push_back(s);
            } else {
                failed_.push_back(s);
            }
            std::ostringstream o;                 // one piece: other ranks share the output
            o << "[Master] TASK FAILED: task " << s.id << " on worker " << src
              << (s.tries < 2 ? ", will be retried" : " again, given up") << "\n";
            std::cerr << o.str() << std::flush;
            serveParked_();
            maybeFinish_();

        } else if (tag == toInt(MPITag::DONATE)) {
            pendingReq_[src] = 0;
            std::vector<Subproblem> v = unpackSubproblems(buf);
            if (v.empty()) {
                ++emptyReplies_;
            } else {
                ++donations_;
                nodesDonated_ += (int)v.size();
                for (auto& s : v) { s.id = nextId_++; pool_.push_back(s); }
                std::cout << "[Master] DONATE " << v.size() << " from worker " << src
                          << ", pool=" << pool_.size() << "\n";
            }
            serveParked_();
            if (!parked_.empty()) requestDonation_();
            maybeFinish_();

        } else if (tag == toInt(MPITag::UPDATE_INCUMBENT)) {
            if (buf[0] < inc_.value - 1e-9) {
                inc_.value = buf[0];
                inc_.x.assign(buf.begin() + 1, buf.end());
                std::cout << "[Master] Incumbent update " << inc_.value
                          << " from worker " << src << ", relaying\n";
                MPIOutbox::Buf msg = std::make_shared<std::vector<double>>(buf);
                for (int w = 1; w <= totalWorkers_; ++w) {
                    if (w == src || !busy_[w]) continue;
                    outbox_.send(w, msg, MPITag::UPDATE_INCUMBENT);
                    ++relayed_;
                }
            }
        }
    }

    outbox_.waitAll();
}

// True if the task's subtree was not fully explored.
static bool stoppedEarly(const SubResult& r) {
    return r.status != SolvedOptimal && r.status != SolvedInfeasible &&
           r.status != SolvedUnbounded;
}

double MPILoadCoordinator::lowerBound() const {
    double lb = inc_.value;
    for (const auto& s : pool_) lb = std::min(lb, s.lb);
    for (const auto& s : failed_) lb = std::min(lb, s.lb);
    for (int w = 1; w <= totalWorkers_; ++w)         // only after a hang
        if (busy_[w]) lb = std::min(lb, taskLb_[w]);
    for (const auto& r : results_) {
        if (r.status == SolvedUnbounded) return -INFINITY;
        if (stoppedEarly(r)) lb = std::min(lb, r.lb);
    }
    return lb;
}

SolveStatus MPILoadCoordinator::status() const {
    if (hung_) return TimeLimitReached;
    bool time = timedOut_, gap = false;
    int other = -1;                              // node limit, solution limit, ...
    for (const auto& r : results_) {
        if (r.status == SolvedUnbounded) return SolvedUnbounded;
        if (r.status == TimeLimitReached)    time = true;
        else if (r.status == SolvedGapLimit) gap = true;
        else if (stoppedEarly(r))            other = r.status;
    }
    // Whatever was left open cannot beat the incumbent (same tolerance as takeTask_).
    if (inc_.value < INFINITY && lowerBound() >= inc_.value - 1e-6) return SolvedOptimal;
    if (!failed_.empty()) return SolveError;
    if (time)       return TimeLimitReached;
    if (other >= 0) return (SolveStatus)other;
    if (gap)        return SolvedGapLimit;
    return SolvedInfeasible;
}

void MPILoadCoordinator::printStats() const {
    double poolLb = INFINITY, taskLb = INFINITY;
    int stopped = 0; long open = 0;
    for (const auto& s : pool_) poolLb = std::min(poolLb, s.lb);
    for (const auto& r : results_) {
        if (!stoppedEarly(r)) continue;
        ++stopped;
        open += r.open;
        taskLb = std::min(taskLb, r.lb);
    }
    if (stopped > 0 || !pool_.empty())
        std::cout << "[Master] Left unsolved: " << pool_.size()
                  << " tasks in the pool (min bound " << poolLb << "), " << stopped
                  << " tasks stopped early with " << open << " open nodes (min bound "
                  << taskLb << ")\n";
    std::cout << "\n========== LOAD BALANCING ==========\n"
              << "Donation requests sent : " << reqSent_ << "\n"
              << "Empty replies          : " << emptyReplies_ << "\n"
              << "Donations received     : " << donations_ << "\n"
              << "Nodes donated          : " << nodesDonated_ << "\n"
              << "Pruned at dispatch     : " << pruned_ << "\n"
              << "Incumbent relays       : " << relayed_ << "\n"
              << "Tasks retried / failed : " << retries_ << " / " << failed_.size() << "\n";
    for (int w = 1; w <= totalWorkers_; ++w)
        std::cout << "Worker " << w << " idle (parked) s : " << idleTime_[w] << "\n";
    std::cout << "====================================\n";
}

} // MPI
} // Minotaur