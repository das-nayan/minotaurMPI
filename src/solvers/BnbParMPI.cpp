//
// Minotaur -- It's only half bull!
//
// (C)opyright 2009 - 2026 The Minotaur Team.
//

/**
 * \file BnbParMPI.cpp
 * \brief Implementation of the distributed MPI branch-and-bound solver.
 * \author Nayan Das, IIT Delhi
 */

#include "BnbParMPI.h"

#include <iomanip>
#include <iostream>
#include <mpi.h>
#include <math.h>
#include <climits>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <limits>

#include "Types.h"
#include "MinotaurConfig.h"
#include "EngineFactory.h"
#include "Environment.h"
#include "IntVarHandler.h"
#include "LinearHandler.h"
#include "Logger.h"
#include "LPEngine.h"
#include "NLPEngine.h"
#include "NlPresHandler.h"
#include "PCBProcessor.h"
#include "NodeIncRelaxer.h"
#include "Option.h"
#include "Problem.h"
#include "Presolver.h"
#include "Relaxation.h"
#include "Solution.h"
#include "SolutionPool.h"
#include "Node.h"
#include "Handler.h"
#include "BndProcessor.h"
#include "BranchAndBound.h"
#include "EngineFactory.h"
#include "FixVarsHeur.h"
#include "LinFeasPump.h"
#include "MINLPDiving.h"
#include "RCHandler.h"
#include "SOS1Handler.h"
#include "SOS2Handler.h"
#include "SamplingHeur.h"
#include "TreeManager.h"
#include "AMPLInterface.h"
#include "AMPLJacobian.h"
#include "AMPLHessian.h"
#include "Variable.h"
#include "MPIWorker.h"
#include "MPILoadCoordinator.h"
#include "MPISubproblem.h"
#include "MPISubtreeSetup.h"
#include "MPISubtreeSolver.h"

// Branchers
#include "ReliabilityBrancher.h"
#include "MaxVioBrancher.h"
#include "LexicoBrancher.h"
#include "RandomBrancher.h"
#include "MaxFreqBrancher.h"

using namespace Minotaur;
using namespace Minotaur::MPI;

const std::string BnbParMPI::me_ = "BnbParMPI: ";

BnbParMPI::BnbParMPI(EnvPtr env)
  : objSense_(1.0),
    sol_(nullptr),
    lb_(-INFINITY),
    ub_(INFINITY),
    status_(NotStarted),
    rank_(0),
    size_(1),
    nodes_(0),
    tasks_(0)
{
    env_ = env;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
}

BnbParMPI::~BnbParMPI() { 
    if (sol_) {
        delete sol_;
    }
}

void BnbParMPI::doSetup() {
    setInitialOptions_();
}

void BnbParMPI::setInitialOptions_() {
    OptionDBPtr options = env_->getOptions();
    options->findString("interface_type")->setValue("ampl");
    options->findBool("presolve")->setValue(true);
    options->findBool("nl_presolve")->setValue(true);
    options->findBool("lin_presolve")->setValue(true);
    // options->findString("nlp_engine")->setValue("ipopt"); 
    // Default to the standard reliability brancher instead of parrel
    options->findString("brancher")->setValue("rel");
    options->findBool("use_native_cgraph")->setValue(true); 
}

void BnbParMPI::showHelp() const {
    if (rank_ == 0) {
        env_->getLogger()->errStream()
            << "MPI-based distributed branch-and-bound solver for convex MINLP\n"
            << "Usage: mpirun -np <cores> ./mbnbparmpi [options] <instance.nl>\n";
    }
}

int BnbParMPI::showInfo() {
    OptionDBPtr options = env_->getOptions();
    if(options->findBool("display_options")->getValue() || options->findFlag("=")->getValue()) {
        if (rank_ == 0) options->write(std::cout);
        return 1;
    }
    if(options->findBool("display_help")->getValue() || options->findFlag("?")->getValue()) {
        showHelp();
        return 1;
    }
    if (rank_ == 0) {
        env_->getLogger()->msgStream(LogInfo)
            << me_ << "Minotaur MPI Distributed Solver (Version " << env_->getVersion() << ")\n";
    }
    return 0;
}

int BnbParMPI::getEngines_(Engine** nlp_e, LPEngine** lp_e) {
    EngineFactory* efac = new EngineFactory(env_);
    oinst_->calculateSize();

    if(oinst_->isLinear()) {
        *lp_e = efac->getLPEngine();
    } else {
        *nlp_e = efac->getNLPEngine();
    }
    delete efac;
    return 0;
}

BrancherPtr BnbParMPI::getBrancher_(HandlerVector handlers, EnginePtr e) {
    BrancherPtr br = nullptr;
    std::string br_opt = env_->getOptions()->findString("brancher")->getValue();
    
    if (br_opt == "rel") {
        ReliabilityBrancherPtr rel_br = (ReliabilityBrancherPtr) new ReliabilityBrancher(env_, handlers);
        rel_br->setEngine(e);
        UInt t = (oinst_->getSize()->ints + oinst_->getSize()->bins) / 10;
        t = std::max(t, (UInt) 2);
        t = std::min(t, (UInt) 4);
        rel_br->setThresh(t);
        
        t = (UInt) oinst_->getSize()->ints + oinst_->getSize()->bins / 20 + 2;
        t = std::min(t, (UInt) 10);
        rel_br->setMaxDepth(t);
        
        if (e && e->getName() == "filter-sqp") {
            rel_br->setIterLim(5);
        }
        br = rel_br;
    } else if (br_opt == "maxvio") {
        br = (MaxVioBrancherPtr) new MaxVioBrancher(env_, handlers);
    } else if (br_opt == "lex") {
        br = (LexicoBrancherPtr) new LexicoBrancher(env_, handlers);
    } else if (br_opt == "rand") {
        br = (RandomBrancherPtr) new RandomBrancher(env_, handlers);
    } else if (br_opt == "maxfreq") {
        br = (MaxFreqBrancherPtr) new MaxFreqBrancher(env_, handlers);
    }
    
    env_->getLogger()->msgStream(LogExtraInfo) << me_ << "brancher used = " << br->getName() << std::endl;
    return br;
}

PresolverPtr BnbParMPI::presolve_(HandlerVector &handlers) {
    PresolverPtr pres = nullptr;
    oinst_->calculateSize();
    
    if(env_->getOptions()->findBool("presolve")->getValue() == true) {
        // Same settings as Bnb::presolve_().
        const bool nativeCG = env_->getOptions()->findBool("use_native_cgraph")->getValue();
        LinearHandlerPtr lhandler = (LinearHandlerPtr) new LinearHandler(env_, oinst_);
        handlers.push_back(lhandler);

        // AMPL's own derivatives need the original variables and constraints.
        const bool purge = nativeCG || oinst_->isQP() || oinst_->isQuadratic() ||
                           oinst_->isLinear();
        lhandler->setPreOptPurgeVars(purge);
        lhandler->setPreOptPurgeCons(purge);
        lhandler->setPreOptCoeffImp(purge);
        lhandler->setPreOptDualFix(!(iface_ && iface_->getNumDefs() > 0));

        if(!oinst_->isLinear() && nativeCG &&
           env_->getOptions()->findBool("nl_presolve")->getValue()) {
            NlPresHandlerPtr nlhand = new NlPresHandler(env_, oinst_);
            handlers.push_back(nlhand);
        }
    }
    
    pres = new Presolver(oinst_, env_, handlers);
    pres->standardize();
    
    if(env_->getOptions()->findBool("presolve")->getValue() == true) {
        pres->solve();
    }
    return pres;
}

int BnbParMPI::solve(ProblemPtr p) {
    oinst_ = p;
    OptionDBPtr options = env_->getOptions();
    env_->initRand();

    if (oinst_->isQuadratic() && options->findBool("cgtoqf")->getValue())
        oinst_->cg2qf();
    oinst_->calculateSize();
    oinst_->classifyCon();

    // Jacobian/Hessian: exactly as Bnb::solve(), on EVERY rank, before presolve
    if (false == options->findBool("use_native_cgraph")->getValue()) {
        JacobianPtr jac = new MINOTAUR_AMPL::AMPLJacobian(iface_);
        oinst_->setJacobian(jac);
        HessianOfLagPtr hess = new MINOTAUR_AMPL::AMPLHessian(iface_);
        oinst_->setHessian(hess);
        oinst_->setInitialPoint(iface_->getInitialPoint(),
                                oinst_->getNumVars() - iface_->getNumDefs());
    }

    // std::cout << "[DEBUG] After Jacobian initialization: "
    //       << oinst_->getJacobian() << std::endl;

    // std::cout << "[DEBUG] Native CGraph: "
    //       << options->findBool("use_native_cgraph")->getValue()
    //       << std::endl;

    objSense_ = (oinst_->getObjective() &&
                 oinst_->getObjective()->getObjectiveType() == Maximize) ? -1.0 : 1.0;
    if (rank_ == 0) {
        env_->getLogger()->msgStream(LogInfo)
            << me_ << "Executing on " << size_ << " MPI ranks\n";
    }

    // The original variables, for writing the solution after postsolve.
    VarVector origV(oinst_->varsBegin(), oinst_->varsEnd());

    // identical presolve on all ranks so variable indices match
    HandlerVector handlers;
    PresolverPtr pres = presolve_(handlers);
    for (auto h : handlers) delete h;     // like Bnb: presolve handlers are not reused
    handlers.clear();

    // std::cout << "[DEBUG] After presolve: "
    //       << oinst_->getJacobian() << std::endl;

    status_ = pres->getStatus();
    if (Finished != status_ && NotStarted != status_) {
        if (rank_ == 0)
            env_->getLogger()->msgStream(LogInfo) << me_ << "Solved in presolve\n";
        if (status_ == SolvedOptimal && pres->getSolution())
            lb_ = ub_ = pres->getSolution()->getObjValue();
        else if (status_ == SolvedInfeasible)
            lb_ = INFINITY;
        else if (status_ == SolvedUnbounded)
            ub_ = -INFINITY;
        if (pres->getSolution())
            sol_ = pres->getPostSol(pres->getSolution());
        if (rank_ == 0)
            writeSol_(env_, &origV, sol_, status_, iface_);
        delete pres;
        return 0;
    }

    double wallStart = env_->getWTime();
    clock_t clockStart = clock();

    if (rank_ == 0) {

        // std::cout << "[DEBUG] Before runMaster: "
        //   << oinst_->getJacobian() << std::endl;

        runMaster_(oinst_);
        if (sol_) {                       // back to the original variables
            SolutionPtr presolved = sol_;
            sol_ = pres->getPostSol(presolved);
            delete presolved;
        }
        writeSol_(env_, &origV, sol_, status_, iface_);
        writeBnbMPIStatus_(wallStart, clockStart);
    } else {
        runWorker_(oinst_);
    }

    delete pres;
    return 0;
}

// void BnbParMPI::runMaster_(ProblemPtr p) {
//     env_->getLogger()->msgStream(LogInfo)
//         << "[Master] Initializing...\n";

//     // ── BUILD BAB EXACTLY LIKE Bnb::getBab_() ───────────────────────────
//     EngineFactory efac(env_);
//     EnginePtr engine = nullptr;
//     p->calculateSize();
//     if (p->isLinear()) engine = efac.getLPEngine();
//     if (!engine)       engine = efac.getNLPEngine();
//     if (!engine) {
//         env_->getLogger()->errStream() << "[Master] No engine available.\n";
//         return;
//     }

//     HandlerVector handlers;
//     OptionDBPtr options = env_->getOptions();

//     SOS1HandlerPtr s1 = new SOS1Handler(env_, p);
//     if (s1->isNeeded()) { s1->setModFlags(false,true); handlers.push_back(s1); }
//     else delete s1;

//     SOS2HandlerPtr s2 = new SOS2Handler(env_, p);
//     if (s2->isNeeded()) { s2->setModFlags(false,true); handlers.push_back(s2); }
//     else delete s2;

//     IntVarHandlerPtr vh = new IntVarHandler(env_, p);
//     handlers.push_back(vh);

//     LinHandlerPtr lh = new LinearHandler(env_, p);
//     if (options->findBool("presolve")->getValue()) {
//         lh->setModFlags(false, true);
//         handlers.push_back(lh);
//     } else delete lh;

//     if (!p->isLinear() &&
//         options->findBool("presolve")->getValue() &&
//         options->findBool("use_native_cgraph")->getValue() &&
//         options->findBool("nl_presolve")->getValue()) {
//         NlPresHandlerPtr nlh = new NlPresHandler(env_, p);
//         nlh->setModFlags(false, true);
//         handlers.push_back(nlh);
//     }

//     NodeProcessorPtr nproc = nullptr;
//     if (handlers.size() > 1)
//         nproc = new PCBProcessor(env_, engine, handlers, p);
//     else
//         nproc = new BndProcessor(env_, engine, handlers);

//     BrancherPtr br = getBrancher_(handlers, engine);
//     nproc->setBrancher(br);

//     // Setup Jacobian and Hessian — mirrors Bnb::solve() exactly
//     // iface_ is inherited from Solver base class, populated by readProblem()
//     if (false == options->findBool("use_native_cgraph")->getValue()) {
//         if (iface_) {
//             JacobianPtr jac = (JacobianPtr) new MINOTAUR_AMPL::AMPLJacobian(iface_);
//             p->setJacobian(jac);

//             HessianOfLagPtr hess = (HessianOfLagPtr) new MINOTAUR_AMPL::AMPLHessian(iface_);
//             p->setHessian(hess);

//             p->setInitialPoint(iface_->getInitialPoint(),
//                             p->getNumVars() - iface_->getNumDefs());
//         } else {
//             env_->getLogger()->errStream() 
//                 << "[Master] iface_ is null — Jacobian/Hessian not set.\n";
//             return;
//         }
//     }

//     NodeIncRelaxerPtr nr = new NodeIncRelaxer(env_, handlers);
//     nr->setModFlag(false);
//     RelaxationPtr rel = new Relaxation(p, env_);
//     rel->calculateSize();
//     if (options->findBool("use_native_cgraph")->getValue() ||
//         rel->isQP() || rel->isQuadratic())
//         rel->setNativeDer();
//     else {
//         rel->setJacobian(p->getJacobian());
//         rel->setHessian(p->getHessian());
//     }
//     nr->setRelaxation(rel);
//     nr->setEngine(engine);

//     // ── PROCESS ROOT WITH NODE LIMIT = 1 ────────────────────────────────
//     // This lets BranchAndBound create and process the root properly,
//     // then stops after branching — leaving children in the tree manager
//     BranchAndBound* bab = new BranchAndBound(env_, p);
//     bab->setNodeProcessor(nproc);
//     bab->setNodeRelaxer(nr);
//     bab->shouldCreateRoot(true);  // BnB creates root normally — engine loads correctly

//     // Set node limit to 1 so BnB stops after processing root
//     // This leaves the children in the tree manager for us to extract
//     env_->getOptions()->findInt("node_limit")->setValue(1);
//     bab->solve();
//     // Reset node limit to unlimited for workers
//     env_->getOptions()->findInt("node_limit")->setValue(INT_MAX);

//     double root_ub = bab->getUb();
//     double root_lb = bab->getLb();
//     SolveStatus root_status = bab->getStatus();

//     env_->getLogger()->msgStream(LogInfo)
//         << "[Master] Root processed. LB=" << root_lb
//         << " UB=" << root_ub
//         << " Status=" << getSolveStatusString(root_status) << "\n";

//     // ── EXTRACT CHILDREN FROM TREE MANAGER ──────────────────────────────
//     std::vector<NodePtr> children;
//     TreeManagerPtr tm = bab->getTreeManager();
//     NodePtr child = tm->getCandidate();
//     while (child != nullptr) {
//         tm->removeActiveNode(child);
//         children.push_back(child);
//         child = tm->getCandidate();
//     }

//     env_->getLogger()->msgStream(LogInfo)
//         << "[Master] Extracted " << children.size()
//         << " child nodes to distribute.\n";

//     // ── IF ROOT SOLVED EVERYTHING — no children, report directly ─────────
//     if (children.empty()) {
//         status_ = root_status;
//         ub_     = root_ub;
//         lb_     = root_lb;
//         // cleanup
//         bab->setNodeProcessor(nullptr);
//         bab->setNodeRelaxer(nullptr);
//         delete bab;
//         for (auto h : handlers) delete h;
//         delete engine;
//         delete nr;
//         delete nproc;
//         // terminate all workers immediately
//         MPI::MPILoadCoordinator master(size_ - 1, p);
//         master.terminateAllImmediate();
//         return;
//     }

//     // ── HAND OFF TO LOAD COORDINATOR ────────────────────────────────────
//     // Detach nproc/nr from bab before deleting so they aren't freed
//     bab->setNodeProcessor(nullptr);
//     bab->setNodeRelaxer(nullptr);
//     delete bab;  // safe — tree is now empty (we drained it above)

//     MPI::MPILoadCoordinator master(size_ - 1, p);
//     master.setInitialUb(root_ub);   // warm-start workers with root's UB

//     for (NodePtr n : children) {
//         master.seedNode(n);
//     }

//     master.run();

//     // ── COLLECT RESULTS ──────────────────────────────────────────────────
//     status_ = master.getStatus();
//     ub_     = std::min(root_ub, master.getGlobalUb());
//     lb_     = master.getGlobalLb();

//     // cleanup
//     for (auto h : handlers) delete h;
//     delete engine;
//     delete nr;
//     delete nproc;
// }

enum class RampNode { Solved, Infeasible, Unbounded, Failed };

// Apply bounds, solve the NLP relaxation, restore bounds.
static RampNode solveNode(RelaxationPtr rel, EnginePtr engine,
                      const std::vector<BoundChange>& bc,
                      double& obj, std::vector<double>& x) {
    std::vector<double> old(bc.size());
    for (size_t i = 0; i < bc.size(); ++i) {
        VariablePtr v = rel->getVariable(bc[i].var);
        old[i] = bc[i].isUpper ? v->getUb() : v->getLb();
        rel->changeBound(v, bc[i].isUpper ? Upper : Lower, bc[i].value);
    }

    // std::cout << "[DEBUG] Problem being loaded: "
    //       << rel << std::endl;

    // std::cout << "[DEBUG] Jacobian being loaded: "
    //       << rel->getJacobian() << std::endl;

    EngineStatus s = EngineError;
    try {
        engine->load(rel);
        engine->solve();
        s = engine->getStatus();
    } catch (const std::exception& e) {       // counts as Failed: left to a worker
        std::cerr << "[Master] relaxation failed: " << e.what() << std::endl;
    }
    RampNode res = RampNode::Failed;          // engine trouble: nothing is proven
    if (s == ProvenOptimal || s == ProvenLocalOptimal) {
        res = RampNode::Solved;
        obj = engine->getSolutionValue();
        const double* px = engine->getSolution()->getPrimal();
        x.assign(px, px + rel->getNumVars());
    } else if (s == ProvenInfeasible || s == ProvenLocalInfeasible) {
        res = RampNode::Infeasible;
    } else if (s == ProvenUnbounded) {
        res = RampNode::Unbounded;
    }
    engine->clear();
    for (int i = (int)bc.size() - 1; i >= 0; --i)
        rel->changeBound(rel->getVariable(bc[i].var),
                       bc[i].isUpper ? Upper : Lower, old[i]);
    return res;
}

// most fractional integer variable, or -1 if integer feasible
static int pickBranchVar(ProblemPtr p, const std::vector<double>& x) {
    int best = -1; double bestFrac = 1e-6;
    for (auto it = p->varsBegin(); it != p->varsEnd(); ++it) {
        VariablePtr v = *it;
        if (v->getType() != Binary && v->getType() != Integer) continue;
        double xv = x[v->getIndex()];
        double fr = std::fabs(xv - std::floor(xv + 0.5));
        if (fr > bestFrac) { bestFrac = fr; best = v->getIndex(); }
    }
    return best;
}

static const char* termReason(int st) {
    switch ((SolveStatus)st) {
    case SolvedOptimal:         return "tree exhausted";
    case SolvedInfeasible:      return "tree exhausted, no solution";
    case SolvedUnbounded:       return "unbounded";
    case SolvedGapLimit:        return "gap limit";
    case TimeLimitReached:      return "time limit";
    case IterationLimitReached: return "node limit";
    case SolLimitReached:       return "solution limit";
    default:                    return "other";
    }
}

static std::string classify(const Minotaur::MPI::SubResult& r, bool hadIncumbent) {
    if (r.improved)                       return "OPTIMAL (new incumbent)";
    if (r.status == SolvedUnbounded)      return "UNBOUNDED";
    if (r.status != SolvedOptimal && r.status != SolvedInfeasible)
                                          return "STOPPED EARLY (not exhausted)";
    if (r.engineProblems > 0)
        return "SUSPECT: no solution, engine problems=" +
               std::to_string(r.engineProblems) + " (possible SOLVER FAILURE)";
    if (r.hadInc)                         return "PRUNED BY INCUMBENT";
    if (r.engineProblems < 0)             return "NO SOLUTION (infeasible? engine stats unavailable)";
    return "INFEASIBLE (no engine problems)";
}

Pseudocosts BnbParMPI::rampUp_(ProblemPtr p, size_t target, int maxNodes, double rootLb,
                               std::vector<Subproblem>& open, Incumbent& inc) {
    // The same objects and tree loop as in a worker. Incumbent messages are switched off:
    // the workers get the incumbent with their tasks.
    MPIOutbox outbox;
    IncSync sync(0, &outbox);
    sync.enabled = false;
    sync.beginTask(Incumbent(), p->getNumVars());
    // Leaked if ramp-up fails, like in MPIWorker::solveSubproblem_.
    SubtreeSetup& s = *new SubtreeSetup(env_, p, &sync, Pseudocosts());
    MPISubtreeSolver drv(env_, p, s.nproc, s.nr);
    drv.setRampUp((UInt)target, (UInt)maxNodes);
    drv.setDeadline(env_->getOptions()->findDouble("time_limit")->getValue());
    drv.solve();

    engine_.add(sync.engine);
    rampNodes_ += drv.numProcNodes();
    if (drv.getUb() < INFINITY && drv.getSolution()) {
        const double* px = drv.getSolution()->getPrimal();
        inc.value = drv.getUb();
        inc.x.assign(px, px + p->getNumVars());
    }
    if (drv.openTasksComplete()) {
        open = drv.openTasks();
        for (auto& o : open) o.lb = std::max(o.lb, rootLb);
    } else {                                     // not seen so far
        std::cerr << "[Master] WARNING: an open node has modifications that can't be sent; "
                  << "the whole problem becomes one task\n";
        open.assign(1, Subproblem());
        open[0].lb = rootLb;
    }
    for (size_t i = 0; i < open.size(); ++i) open[i].id = (int)i + 1;

    Pseudocosts pc = Pseudocosts::learnedBy(*s.br);
    std::cout << "[Master] ramp-up " << s.brancherStats() << " variables with pseudocosts="
              << pc.known() << " bounds not sent=" << drv.boundsNotSent() << "\n";
    if (!drv.failure().empty()) {
        std::cerr << "[Master] ramp-up stopped early: " + drv.failure() +
                     ". The node goes to a worker.\n" << std::flush;
        return pc;
    }
    s.destroy();
    delete &s;
    return pc;
}

void BnbParMPI::runMaster_(ProblemPtr p) {
    const double rampStart = MPI_Wtime();
    std::cout << "[Master] partitioning\n";
    EngineFactory efac(env_);
    p->calculateSize();
    EnginePtr engine = 0;
    Timing noTiming;
    if (p->isLinear()) engine = efac.getLPEngine();
    if (!engine)       engine = newNLPEngine(env_, &engine_, &noTiming, "[Master] ");

    // Construct and configure the NLP relaxation, following serial Bnb.
    RelaxationPtr rel = new Relaxation(p, env_);
    rel->calculateSize();

    if (env_->getOptions()->findBool("use_native_cgraph")->getValue()
        || rel->isQP() || rel->isQuadratic()) {
        rel->setNativeDer();
    } else {
        rel->setJacobian(p->getJacobian());
        rel->setHessian(p->getHessian());
    }

    // std::cout << "[DEBUG] Original problem Jacobian: "
    //       << p->getJacobian() << std::endl;

    // std::cout << "[DEBUG] Relaxation Jacobian: "
    //       << rel->getJacobian() << std::endl;

    // std::cout << "[DEBUG] Relaxation Hessian: "
    //       << rel->getHessian() << std::endl;

    const int numWorkers = size_ - 1;
    const char* tpw = getenv("MPI_TASKS_PER_WORKER");
    const size_t target = (size_t)numWorkers * (tpw ? atoi(tpw) : 2);
    const int maxRelax   = 50 * (int)target;

    // Ablation switches (E3): MPI_RAMPUP=mostfrac brings back the old ramp-up below, which
    // branches on the most fractional variable and learns no pseudocosts.
    const char* ru = getenv("MPI_RAMPUP");
    const bool mostFrac = ru && std::string(ru) == "mostfrac";
    if (ru && !mostFrac)
        std::cerr << me_ << "ignoring invalid MPI_RAMPUP='" << ru << "' (only: mostfrac)\n";
    // MPI_MASTER_PC=1 sends the pseudocosts learned here with every task. Off by default:
    // no benefit measured (bench/e3_20261228).
    const char* mpc = getenv("MPI_MASTER_PC");
    const bool sendPC = mpc && std::string(mpc) != "0";
    Pseudocosts masterPC;

    Incumbent inc;
    std::vector<Subproblem> open(1);          // root: no bounds
    std::vector<Subproblem> unsolved;         // engine failed here: left to a worker
    int nextId = 1, nRelax = 0;
    bool unbounded = false;
    const double timeLimit = env_->getOptions()->findDouble("time_limit")->getValue();
    const double deadline = MPI_Wtime() + timeLimit - env_->getWTime();
    const char* drv = getenv("MPI_USE_DRIVER");
    if (drv && std::string(drv) == "0" && timeLimit < 1e20)      // 1e20: the default, no limit
        std::cerr << me_ << "WARNING: time_limit with MPI_USE_DRIVER=0 is not supported for "
                  << "timed runs: BranchAndBound measures CPU time, so the run can take longer\n";

    // The root is always solved here, even if no splitting is wanted: Minotaur's
    // node processor crashes or reports "optimal" on an unbounded relaxation, so
    // an unbounded root must not reach a worker.
    while (!open.empty() && MPI_Wtime() < deadline &&
           (nRelax == 0 ||
            (open.size() + unsolved.size() < target && nRelax < maxRelax))) {
        auto it = std::min_element(open.begin(), open.end(),
            [](const Subproblem& a, const Subproblem& b){ return a.lb < b.lb; });
        Subproblem s = *it;
        open.erase(it);

        double obj = INFINITY; std::vector<double> x;
        ++nRelax;
        RampNode res = solveNode(rel, engine, s.bounds, obj, x);
        if (res == RampNode::Infeasible) continue;
        if (res == RampNode::Unbounded && s.bounds.empty()) {    // root relaxation
            unbounded = true;
            break;
        }
        if (res != RampNode::Solved) { unsolved.push_back(s); continue; }
        if (obj >= inc.value - 1e-6) continue;                   // pruned by bound

        int bi = pickBranchVar(p, x);
        if (bi < 0) { inc.value = obj; inc.x = x; continue; }    // integer feasible

        if (target <= 1) {                                       // root as the only task
            s.lb = obj;
            open.push_back(s);
            break;
        }

        if (!mostFrac) {                                         // E3, solves the root again
            masterPC = rampUp_(p, target, maxRelax, obj, open, inc);
            break;
        }

        double v = x[bi];
        Subproblem lo = s, hi = s;
        lo.id = nextId++; lo.lb = obj; lo.bounds.push_back({bi, 1, std::floor(v)});
        hi.id = nextId++; hi.lb = obj; hi.bounds.push_back({bi, 0, std::ceil(v)});
        open.push_back(lo); open.push_back(hi);
    }
    delete engine;
    open.insert(open.end(), unsolved.begin(), unsolved.end());

    nRelax += (int)rampNodes_;
    rampNodes_ = nRelax;
    rampTime_  = MPI_Wtime() - rampStart;
    std::cout << "[Master] " << open.size() << " subproblems after " << nRelax
              << " relaxations, incumbent=" << inc.value << "\n";

    MPI::MPILoadCoordinator coord(numWorkers);
    for (auto& s : open) coord.addSubproblem(s);
    coord.setIncumbent(inc);
    if (sendPC) coord.setPseudocosts(masterPC);
    coord.setDeadline(deadline);
    coord.setHangTime(MPI_Wtime() + hangTimeLeft());
    coord.run();
    hung_ = coord.hung();
    engine_.add(coord.engineCounts());
    coord.printStats();

    std::cout << "\n========== RESULTS ==========\n";
    for (const auto& r : coord.results())
        std::cout << "Task " << r.taskId << " (worker " << r.worker << "): "
                  << getSolveStatusString((SolveStatus)r.status)
                  << "  UB=" << r.ub << "  nodes=" << r.nodes << "\n";
    std::cout << "Pruned at dispatch : " << coord.prunedAtDispatch() << "\n";

    ub_     = unbounded ? -INFINITY : coord.incumbent().value;
    lb_     = unbounded ? -INFINITY : coord.lowerBound();
    status_ = unbounded ? SolvedUnbounded : coord.status();
    if (!unbounded && coord.incumbent().has())      // solve() postsolves it
        sol_ = new Solution(coord.incumbent().value, coord.incumbent().x, p);
    nodes_  = nRelax;
    for (const auto& r : coord.results()) nodes_ += r.nodes;
    tasks_  = (long)coord.results().size();
    std::cout << "Best objective     : " << objSense_ * ub_ << "\n"
              << "=============================\n";

    std::cout << "\n========== PER-TASK REPORT ==========\n";
    printf("%-5s %-6s %-9s %-9s %-14s %-9s %-10s %s\n",
       "Task", "Worker", "Processed", "Created", "Termination",
       "LocalObj", "LocalBound", "Outcome");
    for (const auto& r : coord.results()) {
        printf("%-5d %-6d %-9d %-9d %-14s %-9.4g %-10s %s\n",
            r.taskId, r.worker, r.nodes, r.created, termReason(r.status),
            r.ub, r.lb >= INFINITY ? "exhausted" : std::to_string(r.lb).c_str(),
            classify(r, coord.incumbent().has()).c_str());
    }
}

void BnbParMPI::runWorker_(ProblemPtr p) {
    MPI::MPIWorker worker(rank_);
    worker.run(p, env_);
}

// void BnbParMPI::writeBnbMPIStatus_(double wallTimeStart, clock_t clockTimeStart) {
//     if (status_ == NotStarted) {
//         env_->getLogger()->msgStream(LogInfo)
//             << me_ << "status of branch-and-bound: " << getSolveStatusString(NotStarted) << "\n";
//         return;
//     }

//     double gap = std::max(0.0, ub_ - lb_);
//     double gap_perc = (ub_ != 0.0 && ub_ != INFINITY) ? (gap / std::abs(ub_)) * 100.0 : INFINITY;

//     env_->getLogger()->msgStream(LogInfo)
//         << me_ << std::fixed << std::setprecision(4) 
//         << "best solution value = " << objSense_ * ub_ << "\n"
//         << me_ << "best bound estimate from remaining nodes = " << objSense_ * lb_ << "\n"
//         << me_ << "gap = " << gap << "\n"
//         << me_ << "gap percentage = " << gap_perc << "%\n"
//         << me_ << "wall time used (s) = " << std::fixed << std::setprecision(2)
//         << env_->getWTime() - wallTimeStart << "\n"
//         << me_ << "process time used (s) = " << std::fixed << std::setprecision(2)
//         << (double)(clock() - clockTimeStart)/CLOCKS_PER_SEC << "\n"
//         << me_ << "status of branch-and-bound: " << getSolveStatusString(status_) << "\n";
// }

void BnbParMPI::writeBnbMPIStatus_(double wallTimeStart, clock_t clockTimeStart) {
    double gap = (ub_ < INFINITY) ? std::max(0.0, ub_ - lb_) : INFINITY;

    env_->getLogger()->msgStream(LogInfo)
        << me_ << std::fixed << std::setprecision(4)
        << "best solution value = " << objSense_ * ub_ << "\n"
        << me_ << "best bound estimate = " << objSense_ * lb_ << "\n"
        << me_ << "gap = " << gap << "\n"
        << me_ << "gap percentage = " << perGap_() << "%\n"
        << me_ << "wall time used (s) = " << std::fixed << std::setprecision(2)
        << env_->getWTime() - wallTimeStart << "\n"
        << me_ << "process time used (s) = " << std::fixed << std::setprecision(2)
        << (double)(clock() - clockTimeStart) / CLOCKS_PER_SEC << "\n"
        << me_ << "status of branch-and-bound: "
        << getSolveStatusString(status_) << "\n";
}

double BnbParMPI::hangTimeLeft() const {
    // Must be longer than the slowest node: workers check the limit only between nodes.
    double grace = 120.0;
    if (const char* e = getenv("MPI_HANG_GRACE")) {
        char* end = 0;
        double v = strtod(e, &end);
        if (end != e && *end == '\0' && v >= 0) grace = v;
        else std::cerr << me_ << "ignoring invalid MPI_HANG_GRACE='" << e << "', using "
                       << grace << " s\n";
    }
    return env_->getOptions()->findDouble("time_limit")->getValue() + grace - env_->getWTime();
}

double BnbParMPI::perGap_() const {
    if (std::isinf(ub_) || std::isinf(lb_)) return INFINITY;
    return std::max(0.0, (ub_ - lb_) / (std::fabs(ub_) + 1e-6) * 100.0);
}

static const char* resultStatus(SolveStatus s) {
    switch (s) {
    case SolvedOptimal:
    case SolvedGapLimit:   return "OPTIMAL";     // optimal within obj_gap_percent
    case SolvedInfeasible: return "INFEASIBLE";
    case SolvedUnbounded:  return "UNBOUNDED";
    case TimeLimitReached: return "TIME_LIMIT";
    default:               return "ERROR";       // also node and solution limits
    }
}

void BnbParMPI::printResult(const std::string& fname, SolveStatus status) const {
    std::string name = fname.substr(fname.find_last_of('/') + 1);
    if (name.size() > 3 && name.compare(name.size() - 3, 3, ".nl") == 0)
        name.resize(name.size() - 3);
    if (name.empty()) name = "none";
    std::replace(name.begin(), name.end(), ' ', '_');

    // Backstop: engines return a huge finite value (about -1.8e20) on an unbounded
    // relaxation, and Minotaur's tree code then calls it optimal. ub_ is in
    // minimisation form, so this also covers maximisation.
    double ub = ub_, lb = lb_, gap = perGap_();
    if (ub <= -1e19) {
        status = SolvedUnbounded;
        ub = lb = -INFINITY;
        gap = INFINITY;
    }

    const std::string st = hung_ ? "HANG" : resultStatus(status);
    if (st == "ERROR")
        std::cerr << me_ << "RESULT status=ERROR because: "
                  << getSolveStatusString(status) << std::endl;

    // Written in one piece, after a newline: other ranks share this stdout.
    std::ostringstream o;
    o << "\nRESULT instance=" << name << " np=" << size_ << " status=" << st
      << std::setprecision(10)
      << " obj=" << objSense_ * ub + 0.0         // + 0.0 turns -0 into 0
      << " bound=" << objSense_ * lb + 0.0
      << " gap=" << gap
      << " nodes=" << nodes_ << " tasks=" << tasks_ << " ramp_nodes=" << rampNodes_
      << " nlp_fail=" << engine_.failures << " fb_tried=" << engine_.retries
      << " fb_ok=" << engine_.rescued << " nlp_fail_sb=" << engine_.failuresSB
      << " fb_ok_sb=" << engine_.rescuedSB
      << std::fixed << std::setprecision(2) << " ramp_time=" << rampTime_ << " wall=" << env_->getWTime() << "\n";
    std::cout << o.str() << std::flush;
}
