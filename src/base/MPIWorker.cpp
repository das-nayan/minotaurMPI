#include "MPIWorker.h"
#include "MPITag.h"
#include "MPISubtreeSetup.h"
#include "MPISubtreeSolver.h"
#include "mpi.h"

#include "BranchAndBound.h"
#include "Option.h"
#include "Relaxation.h"
#include "Variable.h"
#include "Heuristic.h"
#include "SolutionPool.h"
#include "Solution.h"

#include <iostream>
#include <algorithm>
#include <sstream>

namespace Minotaur {
    namespace MPI {

        // Injects the master's incumbent into the solution pool before the root.
        class IncumbentHeur : public Heuristic {
        public:
            IncumbentHeur(const std::vector<double>& x, double v) : x_(x), v_(v) {}
            void solve(NodePtr, RelaxationPtr, SolutionPoolPtr sp) {
                sp->addSolution(x_.data(), v_);
            }
            void writeStats(std::ostream&) const {}
        private:
            std::vector<double> x_;
            double v_;
        };

        bool MPIWorker::pollDonateReq_() {
            int flag = 0; MPI_Status st;
            MPI_Iprobe(0, toInt(MPITag::REQ_DONATE), MPI_COMM_WORLD, &flag, &st);
            if (!flag) return false;
            double hint = 1.0;
            MPI_Recv(&hint, 1, MPI_DOUBLE, 0, toInt(MPITag::REQ_DONATE),
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            donateHint_ = hint > 0 ? hint : 1.0;          // NEW
            return true;
        }

        // Non-negative number from the environment, or the default.
        static double envNumber(const char* name, double def) {
            const char* e = getenv(name);
            if (!e) return def;
            char* end = 0;
            double v = strtod(e, &end);
            if (end != e && *end == '\0' && v >= 0) return v;
            std::ostringstream o;                    // one piece: other ranks share the output
            o << "ignoring invalid " << name << "='" << e << "', using " << def << "\n";
            std::cerr << o.str();
            return def;
        }

        void MPIWorker::readSwitches_() {
            donateMin_      = (int)envNumber("MPI_DONATE_MIN", 10);
            donateInterval_ = envNumber("MPI_DONATE_INTERVAL", 0.2);
            donateBatch_    = (int)envNumber("MPI_DONATE_BATCH", 16);
        }

        void MPIWorker::sendDonation_(const std::vector<Subproblem>& v) {
            outbox_.send(0, packSubproblems(v), MPITag::DONATE);
        }

        void MPIWorker::run(ProblemPtr p, EnvPtr env) {
            std::cout << "[Worker " << rank_ << "] ready\n";
            Timing& t = sync_.timing;
            if (t.on) t.begin = Timing::now();
            while (true) {
                { TimeIn c(t, t.comm); outbox_.send(0, std::vector<double>(1, rank_), MPITag::REQ_WORK); }
                double waited = 0;

                std::vector<double> buf;
                int tag;
                while (true) {                       // handle messages while idle
                    MPI_Status st;
                    { TimeIn c(t, waited); MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &st); }
                    TimeIn c(t, t.comm);
                    int cnt; MPI_Get_count(&st, MPI_DOUBLE, &cnt);
                    buf.resize(cnt);
                    MPI_Recv(buf.data(), cnt, MPI_DOUBLE, 0, st.MPI_TAG,
                            MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    tag = st.MPI_TAG;
                    if (tag == toInt(MPITag::UPDATE_INCUMBENT)) { sync_.absorb(buf); continue; }
                    if (tag == toInt(MPITag::REQ_DONATE)) {                 // NEW: idle -> nothing to give
                        sendDonation_(std::vector<Subproblem>());
                        continue;
                    }
                    break;
                }

                if (t.on) (tag == toInt(MPITag::TERMINATE) ? t.idleEnd : t.tasks ? t.idle : t.idleFirst) += waited;
                if (tag == toInt(MPITag::TERMINATE)) {
                    outbox_.waitAll();       // the master has received everything by now
                    std::cout << "[Worker " << rank_ << "] terminating, donated "
                            << donatedTotal_ << " nodes in total, at most "
                            << outbox_.peak() << " sends pending\n";
                    if (t.on) std::cout << "[Worker " + std::to_string(rank_) + "] " + t.line() + "\n";
                    break;
                }

                Subproblem sub; Incumbent inc;
                double timeLeft = INFINITY;
                unpackTask(buf, sub, inc, timeLeft, masterPC_);
                deadline_ = env->getWTime() + timeLeft;
                sync_.beginTask(inc, p->getNumVars());
                std::cout << "[Worker " << rank_ << "] task " << sub.id << " ("
                        << sub.bounds.size() << " bounds, UB=" << sync_.known << ")\n";

                SubResult r;
                std::string failure;
                ++t.tasks;
                const double taskStart = t.on ? Timing::now() : 0, cpuStart = t.on ? env->getTime() : 0;
                try {
                    r = solveSubproblem_(p, env, sub, inc);
                } catch (const std::exception& e) {
                    failure = e.what();
                } catch (...) {
                    failure = "unknown exception";
                }
                if (t.on) {
                    const double used = Timing::now() - taskStart;
                    t.task += used;
                    t.cpu += env->getTime() - cpuStart;
                    if (!failure.empty()) t.failed += used;
                }
                TimeIn c(t, t.comm);
                if (!failure.empty()) {
                    std::cerr << "[Worker " + std::to_string(rank_) + "] task " +
                                 std::to_string(sub.id) + " failed: " + failure + "\n" << std::flush;
                    outbox_.send(0, packFailed(sub, sync_.engine), MPITag::TASK_FAILED);
                    if (donateReq_) {
                        sendDonation_(std::vector<Subproblem>());
                        donateReq_ = false;
                    }
                    continue;
                }

                std::cout << "[Worker " << rank_ << "] task " << sub.id << " done: nodes="
                        << r.nodes << " hadInc=" << r.hadInc << " finalUB="
                        << r.ub << " updates received=" << sync_.received
                        << " published=" << sync_.published << "\n";

                outbox_.send(0, packResult(r), MPITag::RETURN_RESULT);

                // NEW: a request that arrived during the task but never hit a safe point
                if (donateReq_) {
                    sendDonation_(std::vector<Subproblem>());
                    donateReq_ = false;
                }
            }
        }

        // Builds and runs a BranchAndBound exactly like Bnb::getBab_() + Bnb::solve()
        SubResult MPIWorker::solveSubproblem_(ProblemPtr p, EnvPtr env,
                                      const Subproblem& sub, const Incumbent& inc) {
            OptionDBPtr options = env->getOptions();
            Timing& timing = sync_.timing;
            const double setupStart = timing.on ? Timing::now() : 0;

            // 1. apply the branching bound to the local problem copy. The guard restores
            // it at the end, also if the task fails. After a failure, the solver objects
            // are leaked on purpose: their state is unknown.
            std::vector<double> oldVals(sub.bounds.size());
            struct Restore {
                ProblemPtr p; const std::vector<BoundChange>& b; const std::vector<double>& old;
                size_t n;                               // changes applied so far
                ~Restore() {
                    while (n-- > 0)
                        p->changeBound(p->getVariable(b[n].var), b[n].isUpper ? Upper : Lower, old[n]);
                }
            } restore = {p, sub.bounds, oldVals, 0};
            for (size_t i = 0; i < sub.bounds.size(); ++i) {
                const BoundChange& b = sub.bounds[i];
                VariablePtr v = p->getVariable(b.var);
                oldVals[i] = b.isUpper ? v->getUb() : v->getLb();
                p->changeBound(v, b.isUpper ? Upper : Lower, b.value);
                restore.n = i + 1;
            }
            p->calculateSize();

            // 2.-5. engine, handlers, node processor, brancher, relaxation.
            // The brancher starts with this worker's own history (E1) plus what the master
            // learned in ramp-up (E3). The master's part comes with every task, so it must
            // not be added to `peer_` itself.
            Pseudocosts start;
            if (!getenv("MPI_NO_PC_REUSE")) { start = peer_; start.add(masterPC_); }
            SubtreeSetup& s = *new SubtreeSetup(env, p, &sync_, start);   // leaked if the task fails
            EnginePtr engine = s.engine;
            NodeProcessorPtr nproc = s.nproc;
            NodeIncRelaxerPtr nr = s.nr;

            if (timing.on) timing.setup += Timing::now() - setupStart;

            // 6. solve the whole sub-tree
            // hadInc must describe the initial incumbent, not one received during solving.
            const bool hadIncAtStart = inc.has();
            // MPI_USE_DRIVER=0 falls back to BranchAndBound, which cannot donate nodes.
            const char* drvEnv = getenv("MPI_USE_DRIVER");
            const bool useDriver = !(drvEnv && std::string(drvEnv) == "0");

            const double treeStart = timing.on ? Timing::now() : 0;
            SolveStatus st = NotStarted;
            double lb = 0, ub = INFINITY;
            UInt nodes = 0, created = 0, open = 0;
            SolutionPtr sol = 0;
            BranchAndBound* bab = 0;
            MPISubtreeSolver* drv = 0;

            if (useDriver) {
                drv = new MPISubtreeSolver(env, p, nproc, nr);
                drv->setBase(sub.bounds);
                drv->setDeadline(deadline_);
                drv->setHook([this](MPISubtreeSolver& d) {
                    TimeIn c(sync_.timing, sync_.timing.comm);
                    if (!donateReq_) donateReq_ = pollDonateReq_();
                    if (!donateReq_ || !d.canDonate()) return;           // wait for a safe point
                    // Keep the request until there is enough to give and the last
                    // donation is old enough. If the task ends first, the reply is empty.
                    if ((int)d.openNodes() < donateMin_) return;
                    if (donateInterval_ > 0 && MPI_Wtime() - lastDonation_ < donateInterval_) return;
                    std::vector<Subproblem> out;
                    // at least 2 per parked worker, at most half of the open nodes
                    size_t want = std::max<size_t>(std::max(1, donateBatch_), (size_t)(2 * donateHint_));
                    size_t k    = std::min(want, std::max<size_t>(1, d.openNodes() / 2));
                    if (d.donate(k, out) > 0) {
                        sendDonation_(out);
                        donateReq_ = false;
                        lastDonation_ = MPI_Wtime();
                        donatedTotal_ += (long)out.size();
                        std::cout << "[Worker " << rank_ << "] donated " << out.size()
                            << " nodes, " << d.openNodes() << " open left\n";
                        }
                });
                
                if (!sync_.knownX.empty())
                    drv->addPreRootHeur((HeurPtr) new IncumbentHeur(sync_.knownX, sync_.known));
                drv->solve();
                st = drv->getStatus();
                lb = drv->getLb();
                open = drv->openLeft();
                ub = drv->getUb();
                nodes = drv->numProcNodes();
                created = drv->treeSize();
                sol = drv->getSolution();
            } else {
                // BranchAndBound compares time_limit with this process's CPU time.
                // Rewrite it for each task so that the limit follows wall time.
                options->findDouble("time_limit")->setValue(
                    env->getTime() + deadline_ - env->getWTime());
                bab = new BranchAndBound(env, p);
                bab->setNodeProcessor(nproc);
                bab->setNodeRelaxer(nr);
                bab->shouldCreateRoot(false);   // same as Bnb: processRoot_ makes its own root
                if (!sync_.knownX.empty())
                    bab->addPreRootHeur((HeurPtr) new IncumbentHeur(sync_.knownX, sync_.known));
                bab->solve();
                st = bab->getStatus();
                lb = bab->getLb();
                open = bab->getTreeManager()->getActiveNodes();   // without a node being dived into
                ub = bab->getUb();
                nodes = bab->numProcNodes();
                created = bab->getTreeManager()->getSize();
                sol = bab->getSolution();
            }

            if (timing.on) timing.tree += Timing::now() - treeStart;
            TimeIn teardown(timing, timing.teardown);
            if (st == SolveError || st == NotStarted)
                throw TaskFailure("tree search ended with an error");

            SubResult r;
            r.hadInc  = hadIncAtStart ? 1 : 0;
            r.taskId  = sub.id;
            r.worker  = rank_;
            r.status  = (int)st;
            r.lb      = lb;
            r.ub      = ub;
            r.nodes   = (int)nodes;
            r.created = (int)created;
            r.open    = (int)open;
            r.engine  = sync_.engine;

            std::ostringstream stats;
            nproc->writeStats(stats);                       // node-processor counters
            r.engineProblems = statCount(stats.str(), "problem");   // -1 = not parsed

            std::cout << "[Worker " << rank_ << "] task " << sub.id << " " << s.brancherStats()
                    << " importedReliable=" << s.impReliable << "\n";

            if (timing.on) {                                // engine statistics, as printed by Ipopt
                std::ostringstream es;
                engine->writeStats(es);
                timing.nlp      += statValue(es.str(), "total time in solving");
                timing.nlpSB    += statValue(es.str(), "time in str branching");
                timing.solves   += (long)statValue(es.str(), "total calls");
                timing.solvesSB += (long)statValue(es.str(), "strong branching calls");
                timing.iters    += (long)statValue(es.str(), "total iterations");
                timing.itersSB  += (long)statValue(es.str(), "strong br iterations");
                timing.nodes    += nodes;
            }

            r.improved = sync_.ownFound ? 1 : 0;
            // read the solution BEFORE bab/drv (which own the pool) are deleted
            if (sol && r.improved) {
                const double* px = sol->getPrimal();
                r.inc.x.assign(px, px + p->getNumVars());
                r.inc.value = r.ub;
            }

            peer_.add(Pseudocosts::learnedBy(*s.br));

            // 7. cleanup in the same order as Bnb::solve()
            s.destroy();
            delete &s;
            if (bab) delete bab;
            if (drv) delete drv;
            return r;            // `restore` resets the bounds for the next task
        }

    } // MPI
} // Minotaur
