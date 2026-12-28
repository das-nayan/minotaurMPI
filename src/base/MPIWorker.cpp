#include "MPIWorker.h"
#include "MPITag.h"
#include "MPISubtreeSolver.h"
#include "mpi.h"

#include "BndProcessor.h"
#include "BranchAndBound.h"
#include "EngineFactory.h"
#include "IntVarHandler.h"
#include "LinearHandler.h"
#include "MPINlPresHandler.h"
#include "NodeIncRelaxer.h"
#include "Option.h"
#include "PCBProcessor.h"
#include "RCHandler.h"
#include "Relaxation.h"
#include "MPIReliabilityBrancher.h"
#include "SOS1Handler.h"
#include "SOS2Handler.h"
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
                unpackTask(buf, sub, inc, timeLeft);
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
                    outbox_.send(0, packFailed(sub), MPITag::TASK_FAILED);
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

        // last integer on the first line containing `key`; -1 if not found
        static int statCount(const std::string& text, const std::string& key) {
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
        static double statValue(const std::string& text, const std::string& key) {
            std::istringstream in(text);
            std::string line;
            while (std::getline(in, line)) {
                if (line.find(key) == std::string::npos) continue;
                size_t e = line.rfind('=');
                if (e != std::string::npos) return atof(line.c_str() + e + 1);
            }
            return -1.0;
        }

        // Limit imported counts to `cap`, scaling the sums so the averages stay the same.
        static void capCounts(UIntVector& cnt, DoubleVector& sum, UInt cap) {
            for (size_t i = 0; i < cnt.size(); ++i) {
                if (cnt[i] <= cap) continue;
                sum[i] *= (double)cap / cnt[i];
                cnt[i] = cap;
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

            // 2. engine
            EngineFactory efac(env);
            EnginePtr engine = 0;
            if (p->isLinear()) engine = efac.getLPEngine();
            if (!engine)       engine = efac.getNLPEngine();
            if (!engine) throw TaskFailure("no engine available");

            // 3. handlers (as in Bnb::getBab_)
            HandlerVector handlers;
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

            // 4. node processor + brancher
            NodeProcessorPtr nproc = 0;
            if (handlers.size() > 1)
                nproc = (NodeProcessorPtr) new SyncPCBProcessor(env, engine, handlers, p, &sync_);
            else
                nproc = (NodeProcessorPtr) new SyncBndProcessor(env, engine, handlers, &sync_);

            UInt thresh = (p->getSize()->ints + p->getSize()->bins) / 10;
            thresh = std::min(std::max(thresh, (UInt)2), (UInt)4);

            // E1: pseudocosts from this worker's earlier tasks. These copies must
            // outlive the solve, because the brancher keeps pointers to them.
            UIntVector impTU, impTD;
            DoubleVector impSU, impSD;
            if (!getenv("MPI_NO_PC_REUSE")) {
                impTU = peerTU_; impTD = peerTD_;
                impSU = peerSU_; impSD = peerSD_;
                const char* capEnv = getenv("MPI_PC_CAP");   // on by default, 0 = uncapped
                if (!capEnv || std::string(capEnv) != "0") {
                    // below the threshold: a variable still needs one local
                    // observation per direction before it counts as reliable
                    capCounts(impTU, impSU, thresh - 1);
                    capCounts(impTD, impSD, thresh - 1);
                }
            }
            UInt impReliable = 0;     // variables that start the task as reliable
            for (size_t i = 0; i < impTU.size(); ++i)
                if (impTU[i] >= thresh && impTD[i] >= thresh) ++impReliable;

            MPIReliabilityBrancher* br = new MPIReliabilityBrancher(env, handlers,
                &impTU, &impTD, &impSU, &impSD, &timing);
            br->setEngine(engine);
            br->setThresh(thresh);
            // ParReliabilityBrancher stores nodesProc + 1 as the last strong-branching
            // node, so 49 here gives the same cooldown as 50 in ReliabilityBrancher.
            br->setMinNodeDist(49);
            UInt depth = (UInt)p->getSize()->ints + p->getSize()->bins / 20 + 2;
            br->setMaxDepth(std::min(depth, (UInt)10));
            if (engine->getName() == "filter-sqp") br->setIterLim(5);
            nproc->setBrancher(br);

            // 5. node relaxer + relaxation
            NodeIncRelaxerPtr nr = (NodeIncRelaxerPtr) new NodeIncRelaxer(env, handlers);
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

            std::ostringstream stats;
            nproc->writeStats(stats);                       // node-processor counters
            r.engineProblems = statCount(stats.str(), "problem");   // -1 = not parsed

            std::ostringstream brStats;
            br->writeStats(brStats);
            std::cout << "[Worker " << rank_ << "] task " << sub.id << " brancher: calls="
                    << (long)statValue(brStats.str(), "times called")
                    << " strBrCalls=" << (long)statValue(brStats.str(), "times relaxation solved")
                    << " strTime=" << statValue(brStats.str(), "time in solving relaxations")
                    << " importedReliable=" << impReliable << "\n";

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

            UIntVector tu = br->getTimesUp(), td = br->getTimesDown();
            DoubleVector pu = br->getPCUp(), pd = br->getPCDown();
            if (!tu.empty()) {
                if (peerTU_.size() < tu.size()) { peerTU_.resize(tu.size(),0); peerTD_.resize(tu.size(),0);
                                                    peerSU_.resize(tu.size(),0.); peerSD_.resize(tu.size(),0.); }
                for (size_t i = 0; i < tu.size(); ++i) {
                    peerSU_[i] += pu[i]*tu[i]; peerTU_[i] += tu[i];
                    peerSD_[i] += pd[i]*td[i]; peerTD_[i] += td[i];
                }
            }

            // 7. cleanup in the same order as Bnb::solve()
            for (HandlerVector::iterator it = handlers.begin(); it != handlers.end(); ++it)
                delete (*it);
            delete engine;
            delete nr;
            delete nproc;
            if (bab) delete bab;
            if (drv) delete drv;
            return r;            // `restore` resets the bounds for the next task
        }

    } // MPI
} // Minotaur
