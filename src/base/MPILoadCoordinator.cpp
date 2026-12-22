#include "MPILoadCoordinator.h"
#include "MPITag.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace Minotaur {
namespace MPI {

MPILoadCoordinator::MPILoadCoordinator(int n)
    : numWorkers_(n), totalWorkers_(n),
      busy_(n + 1, 0), pendingReq_(n + 1, 0),
      parkedSince_(n + 1, 0.0), idleTime_(n + 1, 0.0),
      pruned_(0), relayed_(0), nextId_(1000000), rr_(0),
      reqSent_(0), emptyReplies_(0), donations_(0), nodesDonated_(0),
      donateOn_(getenv("MPI_NO_DONATE") == 0) {}
      

void MPILoadCoordinator::isend_(int w, Buf msg, int tag) {
    MPI_Request r;
    MPI_Isend(msg->data(), (int)msg->size(), MPI_DOUBLE, w, tag, MPI_COMM_WORLD, &r);
    outbox_.push_back(std::make_pair(r, msg));      // buffer stays alive until sent
}

void MPILoadCoordinator::progress_() {              // drop completed sends
    for (size_t i = 0; i < outbox_.size(); ) {
        int done = 0;
        MPI_Test(&outbox_[i].first, &done, MPI_STATUS_IGNORE);
        if (done) { outbox_[i] = outbox_.back(); outbox_.pop_back(); }
        else ++i;
    }
}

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
        s = *it;
        pool_.erase(it);
        return true;
    }
    return false;
}

void MPILoadCoordinator::sendTask_(int w, const Subproblem& s) {
    std::vector<double> msg = packTask(s, inc_);
    isend_(w, std::make_shared<std::vector<double>>(packTask(s, inc_)),
           toInt(MPITag::SEND_NODE));
    busy_[w] = 1;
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
    if (!donateOn_) return;
    if (countPending_() >= (int)parked_.size()) return;
    for (int i = 0; i < totalWorkers_; ++i) {
        rr_ = rr_ % totalWorkers_ + 1;
        int w = rr_;
        if (busy_[w] && !pendingReq_[w]) {
            double hint = (double)parked_.size();
            isend_(w, std::make_shared<std::vector<double>>(1, (double)parked_.size()),
            toInt(MPITag::REQ_DONATE));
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
    if (!pool_.empty() || countBusy_() > 0 || countPending_() > 0) return;
    while (!parked_.empty()) {
        int w = parked_.front();
        parked_.pop_front();
        unparkTime_(w);
        double d = 0;
        isend_(w, std::make_shared<std::vector<double>>(1, 0.0), toInt(MPITag::TERMINATE));
        --numWorkers_;
    }
}

void MPILoadCoordinator::run() {
    std::cout << "[Master] " << pool_.size() << " subproblems, " << numWorkers_
              << " workers, initial UB=" << inc_.value
              << (donateOn_ ? ", donation ON" : ", donation OFF") << "\n";

    while (numWorkers_ > 0) {
        progress_();
        MPI_Status st;
        MPI_Probe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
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
            results_.push_back(r);
            std::cout << "[Master] Result task " << r.taskId << " from worker "
                      << src << ": UB=" << r.ub << " nodes=" << r.nodes << "\n";
            if (r.inc.has() && r.ub < inc_.value) {
                inc_ = r.inc;
                std::cout << "[Master] New incumbent " << inc_.value << "\n";
            }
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
                Buf msg = std::make_shared<std::vector<double>>(buf);
                for (int w = 1; w <= totalWorkers_; ++w) {
                    if (w == src || !busy_[w]) continue;
                    isend_(w, msg, toInt(MPITag::UPDATE_INCUMBENT));
                    ++relayed_;
                }
            }
        }
    }

    for (auto& o : outbox_) MPI_Wait(&o.first, MPI_STATUS_IGNORE);
    outbox_.clear();
}

void MPILoadCoordinator::printStats() const {
    std::cout << "\n========== LOAD BALANCING ==========\n"
              << "Donation requests sent : " << reqSent_ << "\n"
              << "Empty replies          : " << emptyReplies_ << "\n"
              << "Donations received     : " << donations_ << "\n"
              << "Nodes donated          : " << nodesDonated_ << "\n"
              << "Pruned at dispatch     : " << pruned_ << "\n"
              << "Incumbent relays       : " << relayed_ << "\n";
    for (int w = 1; w <= totalWorkers_; ++w)
        std::cout << "Worker " << w << " idle (parked) s : " << idleTime_[w] << "\n";
    std::cout << "====================================\n";
}

} // MPI
} // Minotaur