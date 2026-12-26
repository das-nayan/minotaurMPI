#pragma once
#include "NlPresHandler.h"
#include "Objective.h"
#include "Problem.h"
#include "SolutionPool.h"

#include <vector>

namespace Minotaur { namespace MPI {

// NlPresHandler::simplePresolve compares the incumbent value, which includes the
// objective constant, with a bound that does not. With a negative constant it can
// discard nodes that hold better solutions, or fix binaries wrongly (st_test3).
// We pass it a pool whose best value has the constant subtracted; that value is
// the only thing it reads from the pool. LinearHandler does this itself.
// See doc/bug_NlPresHandler_objective_constant.md.
class MPINlPresHandler : public NlPresHandler {
public:
  MPINlPresHandler(EnvPtr env, ProblemPtr p)
    : NlPresHandler(env, p), penv_(env), prob_(p), shifted_(0), shiftedVal_(0.0) {}
  ~MPINlPresHandler() { delete shifted_; }

  MPINlPresHandler(const MPINlPresHandler&) = delete;
  MPINlPresHandler& operator=(const MPINlPresHandler&) = delete;

  // Also covers presolveNode(), which calls this.
  void simplePresolve(ProblemPtr p, SolutionPoolPtr pool, ModVector& mods,
                      SolveStatus& status) {
    const double c = p->getObjective() ? p->getObjective()->getConstant() : 0.0;
    if (c != 0.0 && pool && pool->getNumSols() > 0)
      pool = shiftedPool_(pool->getBestSolutionValue() - c);
    NlPresHandler::simplePresolve(p, pool, mods, status);
  }

private:
  EnvPtr penv_;
  ProblemPtr prob_;
  SolutionPoolPtr shifted_;   // one dummy point, only its value matters
  double shiftedVal_;

  // Rebuilt only when the value changes, not at every node.
  SolutionPoolPtr shiftedPool_(double val) {
    if (!shifted_ || val != shiftedVal_) {
      delete shifted_;
      shifted_ = new SolutionPool(penv_, prob_, 1);
      const std::vector<double> x(prob_->getNumVars(), 0.0);
      shifted_->addSolution(x.data(), val);
      shiftedVal_ = val;
    }
    return shifted_;
  }
};
}}
