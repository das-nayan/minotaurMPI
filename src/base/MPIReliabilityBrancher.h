#pragma once
#include <cmath>
#include "BrCand.h"
#include "BrVarCand.h"
#include "Engine.h"
#include "Environment.h"
#include "Handler.h"
#include "MPIIncSync.h"
#include "Modification.h"
#include "Option.h"
#include "ParReliabilityBrancher.h"
#include "Relaxation.h"
#include "Solution.h"
#include "Variable.h"

namespace Minotaur { namespace MPI {

// Peers: counts and weighted SUMS (sum of avg*count) from earlier tasks/ranks.
// findCandidates_ adds this task's local learning itself.
class MPIReliabilityBrancher : public ParReliabilityBrancher {
public:
  MPIReliabilityBrancher(EnvPtr e, HandlerVector& h,
                         const UIntVector* tu, const UIntVector* td,
                         const DoubleVector* su, const DoubleVector* sd, Timing* t)
    : ParReliabilityBrancher(e, h), ptu_(tu), ptd_(td), psu_(su), psd_(sd), nodes_(0), timing_(t),
      hands_(h), eng_(0), intTol_(e->getOptions()->findDouble("int_tol")->getValue()) {}

  using ParReliabilityBrancher::findBranches;

  void setEngine(EnginePtr e) { eng_ = e; ParReliabilityBrancher::setEngine(e); }

  Branches findBranches(RelaxationPtr rel, NodePtr node, ConstSolutionPtr sol,
                        SolutionPoolPtr sp, BrancherStatus& st, ModVector& mods) {
    TimeIn total(*timing_, timing_->brancher);
    checkCandidates_(rel, sol);
    ++nodes_;                                   // monotonic node counter for the 50-node cooldown
    const size_t n = rel->getNumVars();
    return ParReliabilityBrancher::findBranches(rel, node, sol, sp, st, mods,
             sized_(ptu_, n), sized_(ptd_, n), sized_(psu_, n), sized_(psd_, n), nodes_);
  }

private:
  const UIntVector *ptu_, *ptd_; const DoubleVector *psu_, *psd_; UInt nodes_;
  Timing* timing_;
  HandlerVector hands_;
  EnginePtr eng_;
  double intTol_;

  // The base class dereferences a null pointer if no handler has a candidate. That
  // happens when the engine returns a point that is integral but violates the
  // constraints (fo7_ar3_1: Ipopt points with values of 1e20). There is nothing to
  // branch on, and the node can't be pruned either, so give up the task.
  void checkCandidates_(RelaxationPtr rel, ConstSolutionPtr sol) {
    const double* x = sol->getPrimal();
    for (VariableConstIterator it = rel->varsBegin(); it != rel->varsEnd(); ++it) {
      const VariableType t = (*it)->getType();
      const double v = x[(*it)->getIndex()];
      // same test as IntVarHandler::getBranchingCandidates
      if ((t == Binary || t == Integer) && fabs(floor(v + 0.5) - v) > intTol_) return;
    }

    // No fractional variable (rare). Other handlers may still have candidates or changes.
    const DoubleVector xv(x, x + rel->getNumVars());
    bool found = false;
    for (HandlerIterator h = hands_.begin(); h != hands_.end() && !found; ++h) {
      BrVarCandSet vars; BrCandVector gens; ModVector mods; bool isInf = false;
      (*h)->getBranchingCandidates(rel, xv, mods, vars, gens, isInf);
      found = isInf || !mods.empty() || !vars.empty() || !gens.empty();
      for (BrVarCandIter it = vars.begin(); it != vars.end(); ++it) delete *it;
      for (BrCandVIter it = gens.begin(); it != gens.end(); ++it) delete *it;
      for (ModificationConstIterator it = mods.begin(); it != mods.end(); ++it) delete *it;
    }
    if (!found)
      throw TaskFailure("infeasible point with nothing to branch on (engine status: " +
                        (eng_ ? eng_->getStatusString() : std::string("unknown")) + ")");
  }

  template <class V> static V sized_(const V* p, size_t n) {
    V v = p ? *p : V();
    v.resize(n, 0);                             // empty peers -> zeros, never out of range
    return v;
  }
};
}}