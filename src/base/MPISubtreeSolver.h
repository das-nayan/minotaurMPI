#pragma once
#include <algorithm>
#include <vector>
#include <cmath>
#include "Types.h"
#include "Environment.h"
#include "Option.h"
#include "Problem.h"
#include "Node.h"
#include "NodeProcessor.h"
#include "NodeRelaxer.h"
#include "Heuristic.h"
#include "SolutionPool.h"
#include "Solution.h"
#include "TreeManager.h"
#include "Timer.h"
#include <functional>
#include <string>
#include "MPISubproblem.h"
#include "VarBoundMod.h"
#include "Modification.h"
#include "Variable.h"
#include "Branch.h"

namespace Minotaur {
namespace MPI {

class MPISubtreeSolver {
public:
    MPISubtreeSolver(EnvPtr env, ProblemPtr p, NodeProcessorPtr np, NodeRelaxerPtr nr)
        : env_(env), p_(p), np_(np), nr_(nr), tm_(0), pool_(0),
          status_(NotStarted), nodesProc_(0), created_(0),
          lb_(-INFINITY), ub_(INFINITY), openLeft_(0), deadline_(INFINITY),
          dfsThresh_(30000)
    {
        OptionDBPtr o = env->getOptions();
        nodeLimit_   = o->findInt("node_limit")->getValue();
        perGapLimit_ = o->findDouble("obj_gap_percent")->getValue();
        solLimit_    = o->findInt("sol_limit")->getValue();
        if (o->findInt("dfsthresh")) dfsThresh_ = o->findInt("dfsthresh")->getValue();
    }
    ~MPISubtreeSolver() {
        delete pool_;
        for (size_t i = 0; i < heurs_.size(); ++i) delete heurs_[i];
    }

    void addPreRootHeur(HeurPtr h) { heurs_.push_back(h); }
    SolveStatus getStatus() const  { return status_; }
    /// Smallest bound among the nodes left unsolved, INFINITY if there are none.
    double getLb() const           { return lb_; }
    /// Number of nodes left unsolved.
    UInt   openLeft() const        { return openLeft_; }
    /// Stop at the first node boundary after this time (wall clock, env->getWTime()).
    void   setDeadline(double t)   { deadline_ = t; }
    double getUb() const           { return ub_; }
    UInt   numProcNodes() const    { return nodesProc_; }
    UInt   treeSize() const        { return created_; }
    SolutionPtr getSolution()      { return pool_->getBestSolution(); }
    void setHook(std::function<void(MPISubtreeSolver&)> h) { hook_ = h; }
    void setBase(const std::vector<BoundChange>& b) { base_ = b; }
    UInt openNodes() const { return tm_ ? tm_->getActiveNodes() : 0; }
    bool canDonate() const { return tm_ && !dived_ && tm_->getActiveNodes() >= 2; }

    /// Ramp-up (E3): search best-first and stop as soon as `target` nodes are open or
    /// `maxNodes` nodes were processed. Whatever is left open when solve() ends, for any
    /// reason, is then in openTasks(), smallest bound first. Siblings have equal bounds; the
    /// one that the brancher prefers comes first.
    void setRampUp(UInt target, UInt maxNodes) { rampTarget_ = target; rampMax_ = maxNodes; }
    const std::vector<Subproblem>& openTasks() const { return openTasks_; }
    /// False if some open node could not be written as bound changes.
    bool openTasksComplete() const { return openComplete_; }
    /// Why ramp-up ended early, empty if it did not. The node where it happened is one of
    /// the open ones, and the solver objects are in an unknown state.
    const std::string& failure() const { return failure_; }
    /// Bound changes of the open nodes' ancestors that were found by presolve and strong
    /// branching. toSub_() leaves them out, so the receiver has to find them again.
    size_t boundsNotSent() const { return notSent_; }

    void solve() {
        bool should_dive = false, dived_prev = false, should_prune = false;
        NodePtr cur = 0, nxt = 0;
        tm_   = new TreeManager(env_);
        if (rampTarget_) tm_->setSearchType(BestFirst);
        pool_ = (SolutionPoolPtr) new SolutionPool(env_, p_, 1);
        p_->calculateSize();

        // pre-root heuristics, as in BranchAndBound::solve()
        RelaxationPtr rel = RelaxationPtr();
        for (size_t i = 0; i < heurs_.size(); ++i) {
            heurs_[i]->solve(cur, rel, pool_);
            if (pool_->getBestSolutionValue() < INFINITY) break;
        }
        tm_->setUb(pool_->getBestSolutionValue());

        // ---- root: processRoot_ with createRoot == false ----
        cur = (NodePtr) new Node();
        tm_->insertRoot(cur);
        rel = nr_->getRelaxation();
        tm_->setUb(pool_->getBestSolutionValue());
        if (!process_(cur, rel, true)) { release_(cur, false); return; }
        ++nodesProc_;
        if (np_->foundNewSolution()) tm_->setUb(pool_->getBestSolutionValue());
        should_prune = nodePrunable_(cur);
        if (should_prune) {
            nr_->reset(cur, false);
            tm_->pruneNode(cur);
            tm_->removeActiveNode(cur);
        } else {
            Branches br = np_->getBranches();
            WarmStartPtr ws = np_->getWarmStart();
            tm_->removeActiveNode(cur);
            should_dive = tm_->shouldDive();
            nxt = tm_->branch(br, cur, ws);
            if (!should_dive) {
                nr_->reset(cur, false);
                nxt = tm_->getCandidate();
            }
        }
        dived_prev = should_dive;
        cur = nxt;
        tm_->updateLb();

        // ---- main loop, as BranchAndBound::solve() ----
        bool stop = done_(cur) || rampFull_();
        while (!stop) {
            should_dive = false;
            rel = nr_->createNodeRelaxation(cur, dived_prev, should_prune);
            if (!process_(cur, rel, false)) break;       // only in ramp-up, never diving
            ++nodesProc_;
            if (np_->foundNewSolution()) tm_->setUb(pool_->getBestSolutionValue());

            should_prune = nodePrunable_(cur);
            if (should_prune) {
                nr_->reset(cur, false);
                tm_->pruneNode(cur);
                if (!dived_prev) tm_->removeActiveNode(cur);
                nxt = tm_->getCandidate();
                dived_prev = false;
            } else {
                Branches br = np_->getBranches();
                WarmStartPtr ws = np_->getWarmStart();
                if (!dived_prev) tm_->removeActiveNode(cur);
                should_dive = tm_->shouldDive();
                nxt = tm_->branch(br, cur, ws);
                if (should_dive) {
                    dived_prev = true;
                } else {
                    nr_->reset(cur, false);
                    nxt = tm_->getCandidate();
                    dived_prev = false;
                }
            }
            cur = nxt;

            // >>> C2 hook: if (!dived_prev) donate here (after getCandidate) <<<
            dived_ = dived_prev;
            if (hook_ && cur) {
                hook_(*this);
                if (dirty_) { cur = tm_->getCandidate(); dirty_ = false; }
            }

            if (tm_->getActiveNodes() >= (UInt)dfsThresh_ &&
                tm_->getSearchType() != DepthFirst)
                tm_->setSearchType(DepthFirst);

            stop = done_(cur) || rampFull_();
        }

        // record results BEFORE the tree goes away
        ub_ = tm_->getUb();
        created_ = tm_->getSize();
        release_(cur, dived_prev);              // also sets lb_ and openLeft_
    }

    // Call only from the hook. Returns how many nodes were donated.
    size_t donate(size_t k, std::vector<Subproblem>& out) {
        size_t got = 0;
        while (got < k && canDonate()) {
            NodePtr n = tm_->getCandidate();     // top of store; may prune others
            if (!n) break;
            Subproblem s;
            s.id = -1;
            if (!toSub_(n, s)) break;            // unsupported mod: leave n in place
            std::cout << "  donated node lb=" << s.lb << " path bounds="
                << (s.bounds.size() - base_.size()) << "\n";
            tm_->removeActiveNode(n);            // pops n
            tm_->pruneNode(n);                   // frees n and childless ancestors
            out.push_back(s);
            ++got;
        }
        dirty_ = true;                           // cur must be re-fetched
        return got;
    }

private:
    EnvPtr env_; ProblemPtr p_; NodeProcessorPtr np_; NodeRelaxerPtr nr_;
    TreeManagerPtr tm_; SolutionPoolPtr pool_;
    std::vector<HeurPtr> heurs_;
    SolveStatus status_; UInt nodesProc_, created_;
    double lb_, ub_;
    UInt openLeft_; double deadline_;
    UInt nodeLimit_, solLimit_; double perGapLimit_; int dfsThresh_;
    std::function<void(MPISubtreeSolver&)> hook_;
    std::vector<BoundChange> base_;
    bool dived_ = false, dirty_ = false;
    UInt rampTarget_ = 0, rampMax_ = 0;       // 0 = a normal search
    std::vector<Subproblem> openTasks_;
    bool openComplete_ = true;
    std::string failure_;
    size_t notSent_ = 0;

    bool rampFull_() {
        if (!rampTarget_ || (tm_->getActiveNodes() < rampTarget_ && nodesProc_ < rampMax_))
            return false;
        status_ = Started;
        return true;
    }

    // Process a node. In ramp-up, a failure ends the search with the node still open, so
    // that a worker gets it. False: that happened.
    bool process_(NodePtr n, RelaxationPtr rel, bool root) {
        const double lb = n->getLb();
        try {
            if (root) np_->processRootNode(n, rel, pool_);
            else      np_->process(n, rel, pool_);
            return true;
        } catch (const std::exception& e) {
            if (!rampTarget_) throw;
            failure_ = e.what();
        }
        n->setLb(lb);                         // a failed solve proves nothing
        ++nodesProc_;
        status_ = SolveError;
        ub_ = tm_->getUb();
        created_ = tm_->getSize();
        return false;
    }

    void keepOpen_(NodePtr n) {
        Subproblem s;
        s.id = (int)n->getId();               // only for sorting in release_
        if (toSub_(n, s)) openTasks_.push_back(s); else openComplete_ = false;
        for (NodePtr x = n->getParent(); x; x = x->getParent())
            notSent_ += x->modsrEnd() - x->modsrBegin();
    }

    bool nodePrunable_(NodePtr n) {           // BranchAndBound::shouldPrune_
        switch (n->getStatus()) {
        case NodeOptimal: case NodeHitUb:
        case NodeInfeasible: case NodeDominated: return true;
        default: return false;
        }
    }

    bool done_(NodePtr cur) {                 // end-of-iteration checks
        if (!cur) {
            tm_->updateLb();
            if (tm_->getUb() <= -INFINITY)   status_ = SolvedUnbounded;
            else if (tm_->getUb() < INFINITY) status_ = SolvedOptimal;
            else                              status_ = SolvedInfeasible;
            return true;
        }
        if (shouldStop_()) { tm_->updateLb(); return true; }
        return false;
    }

    bool shouldStop_() {                      // BranchAndBound::shouldStop_
        if (tm_->getPerGap() <= 0.0)               { status_ = SolvedOptimal; return true; }
        if (tm_->getPerGap() <= perGapLimit_)      { status_ = SolvedGapLimit; return true; }
        if (env_->getWTime() >= deadline_)         { status_ = TimeLimitReached; return true; }
        if (nodesProc_ >= nodeLimit_)              { status_ = IterationLimitReached; return true; }
        if (pool_->getNumSolsFound() >= solLimit_) { status_ = SolLimitReached; return true; }
        return false;
    }

    // Frees the tree and records what was left open in it. While diving, cur is
    // not in the node store, so it is counted separately.
    void release_(NodePtr cur, bool diving) { // rule R4
        lb_ = INFINITY;
        openLeft_ = 0;
        if (diving && cur) {
            lb_ = cur->getLb();
            ++openLeft_;
            tm_->pruneNode(cur);
        }
        tm_->getCandidate();                  // resets aNode_
        while (tm_->getActiveNodes() > 0) {
            NodePtr n = tm_->getCandidate();
            if (!n) break;
            lb_ = std::min(lb_, n->getLb());
            ++openLeft_;
            if (rampTarget_) keepOpen_(n);
            tm_->removeActiveNode(n);
            tm_->pruneNode(n);
        }
        // Among equal bounds the node store returns the newest node first, but the brancher
        // creates the preferred child first.
        std::sort(openTasks_.begin(), openTasks_.end(), [](const Subproblem& a, const Subproblem& b) {
            return a.lb < b.lb || (a.lb == b.lb && a.id < b.id);
        });
        delete tm_; tm_ = 0;
    }

    // append one modification; false if unsupported
    bool addMod_(ModificationPtr m, std::vector<BoundChange>& out) {
        if (VarBoundMod* a = dynamic_cast<VarBoundMod*>(m)) {
            BoundChange change;
            change.var = static_cast<int>(a->getVar()->getIndex());
            change.isUpper = (a->getLU() == Upper) ? 1 : 0;
            change.value = a->getNewVal();

            out.push_back(change);
            return true;
        }

        if (VarBoundMod2* b = dynamic_cast<VarBoundMod2*>(m)) {
            BoundChange lowerChange;
            lowerChange.var = static_cast<int>(b->getVar()->getIndex());
            lowerChange.isUpper = 0;
            lowerChange.value = b->getNewLb();
            out.push_back(lowerChange);

            BoundChange upperChange;
            upperChange.var = static_cast<int>(b->getVar()->getIndex());
            upperChange.isUpper = 1;
            upperChange.value = b->getNewUb();
            out.push_back(upperChange);

            return true;
        }

        return false;
    }

    bool toSub_(NodePtr n, Subproblem& s) {
        std::vector<NodePtr> chain;                      // n up to (not incl.) local root
        for (NodePtr x = n; x->getParent(); x = x->getParent()) chain.push_back(x);
        s.bounds = base_;
        for (size_t i = chain.size(); i-- > 0; ) {       // root side first
            NodePtr x = chain[i];
            BranchPtr br = x->getBranch();
            if (br) {                                    // the branching decision
                for (auto it = br->pModsBegin(); it != br->pModsEnd(); ++it)
                    if (!addMod_(*it, s.bounds)) return false;
            }
            for (auto it = x->modsBegin(); it != x->modsEnd(); ++it)   // node's own (e.g. presolve)
                if (!addMod_(*it, s.bounds)) return false;
        }
        s.lb = n->getLb();
        return true;
    }
};

} // MPI
} // Minotaur