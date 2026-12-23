#include "MPIWorker.h"
#include "MPITag.h"
#include "MPISubtreeSolver.h"
#include "mpi.h"

#include "BndProcessor.h"
#include "BranchAndBound.h"
#include "EngineFactory.h"
#include "IntVarHandler.h"
#include "LinearHandler.h"
#include "NlPresHandler.h"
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

        void MPIWorker::sendDonation_(const std::vector<Subproblem>& v) {
            std::vector<double> m = packSubproblems(v);
            MPI_Send(m.data(), (int)m.size(), MPI_DOUBLE, 0,
                    toInt(MPITag::DONATE), MPI_COMM_WORLD);
        }

        void MPIWorker::run(ProblemPtr p, EnvPtr env) {
            std::cout << "[Worker " << rank_ << "] ready\n";
            while (true) {
                double req = rank_;
                MPI_Send(&req, 1, MPI_DOUBLE, 0, toInt(MPITag::REQ_WORK), MPI_COMM_WORLD);

                std::vector<double> buf;
                int tag;
                while (true) {                       // handle messages while idle
                    MPI_Status st;
                    MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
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

                if (tag == toInt(MPITag::TERMINATE)) {
                    std::cout << "[Worker " << rank_ << "] terminating, donated "
                            << donatedTotal_ << " nodes in total\n";
                    break;
                }

                Subproblem sub; Incumbent inc;
                unpackTask(buf, sub, inc);
                sync_.beginTask(inc, p->getNumVars());
                std::cout << "[Worker " << rank_ << "] task " << sub.id << " ("
                        << sub.bounds.size() << " bounds, UB=" << sync_.known << ")\n";

                SubResult r = solveSubproblem_(p, env, sub, inc);

                std::cout << "[Worker " << rank_ << "] task " << sub.id << " done: nodes="
                        << r.nodes << " hadInc=" << r.hadInc << " finalUB="
                        << r.ub << " updates received=" << sync_.received
                        << " published=" << sync_.published << "\n";

                std::vector<double> out = packResult(r);
                MPI_Send(out.data(), (int)out.size(), MPI_DOUBLE, 0,
                        toInt(MPITag::RETURN_RESULT), MPI_COMM_WORLD);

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

            // 1. apply the branching bound to the local problem copy
            std::vector<double> oldVals(sub.bounds.size());
            for (size_t i = 0; i < sub.bounds.size(); ++i) {
                const BoundChange& b = sub.bounds[i];
                VariablePtr v = p->getVariable(b.var);
                oldVals[i] = b.isUpper ? v->getUb() : v->getLb();
                p->changeBound(v, b.isUpper ? Upper : Lower, b.value);
            }
            p->calculateSize();

            // 2. engine
            EngineFactory efac(env);
            EnginePtr engine = 0;
            if (p->isLinear()) engine = efac.getLPEngine();
            if (!engine)       engine = efac.getNLPEngine();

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
                NlPresHandlerPtr nlh = (NlPresHandlerPtr) new NlPresHandler(env, p);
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
                &impTU, &impTD, &impSU, &impSD);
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

            // 6. solve the whole sub-tree
            // hadInc must describe the initial incumbent, not one received during solving.
            const bool hadIncAtStart = inc.has();
            const bool useDriver = getenv("MPI_USE_DRIVER") != 0;

            SolveStatus st = NotStarted;
            double lb = 0, ub = INFINITY;
            UInt nodes = 0, created = 0;
            SolutionPtr sol = 0;
            BranchAndBound* bab = 0;
            MPISubtreeSolver* drv = 0;

            if (useDriver) {
                drv = new MPISubtreeSolver(env, p, nproc, nr);
                drv->setBase(sub.bounds);
                drv->setHook([this](MPISubtreeSolver& d) {
                    if (!donateReq_) donateReq_ = pollDonateReq_();
                    if (!donateReq_ || !d.canDonate()) return;           // wait for a safe point
                    std::vector<Subproblem> out;
                    // was: size_t k = std::max<size_t>(1, d.openNodes() / 2);
                    size_t want = std::max<size_t>(1, (size_t)(2 * donateHint_));      // ~2 per parked worker
                    size_t k    = std::min(want, std::max<size_t>(1, d.openNodes() / 2));
                    if (d.donate(k, out) > 0) {
                        sendDonation_(out);
                        donateReq_ = false;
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
                ub = drv->getUb();
                nodes = drv->numProcNodes();
                created = drv->treeSize();
                sol = drv->getSolution();
            } else {
                bab = new BranchAndBound(env, p);
                bab->setNodeProcessor(nproc);
                bab->setNodeRelaxer(nr);
                bab->shouldCreateRoot(false);   // same as Bnb: processRoot_ makes its own root
                if (!sync_.knownX.empty())
                    bab->addPreRootHeur((HeurPtr) new IncumbentHeur(sync_.knownX, sync_.known));
                bab->solve();
                st = bab->getStatus();
                lb = bab->getLb();
                ub = bab->getUb();
                nodes = bab->numProcNodes();
                created = bab->getTreeManager()->getSize();
                sol = bab->getSolution();
            }

            SubResult r;
            r.hadInc  = hadIncAtStart ? 1 : 0;
            r.taskId  = sub.id;
            r.worker  = rank_;
            r.status  = (int)st;
            r.lb      = lb;
            r.ub      = ub;
            r.nodes   = (int)nodes;
            r.created = (int)created;

            std::ostringstream stats;
            nproc->writeStats(stats);                       // node-processor counters
            if (getenv("MPI_DUMP_STATS"))
                std::cout << "[Worker " << rank_ << "] stats dump:\n" << stats.str();
            r.engineProblems = statCount(stats.str(), "problem");   // -1 = not parsed

            std::ostringstream brStats;
            br->writeStats(brStats);
            std::cout << "[Worker " << rank_ << "] task " << sub.id << " brancher: calls="
                    << (long)statValue(brStats.str(), "times called")
                    << " strBrCalls=" << (long)statValue(brStats.str(), "times relaxation solved")
                    << " strTime=" << statValue(brStats.str(), "time in solving relaxations")
                    << " importedReliable=" << impReliable << "\n";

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

            // 8. restore the bound so the next task starts from the original problem
            for (int i = (int)sub.bounds.size() - 1; i >= 0; --i) {
                const BoundChange& b = sub.bounds[i];
                p->changeBound(p->getVariable(b.var), b.isUpper ? Upper : Lower, oldVals[i]);
            }
            return r;
        }

    } // MPI
} // Minotaur
