#pragma once
#include "ParReliabilityBrancher.h"
#include "Relaxation.h"

namespace Minotaur { namespace MPI {

// Peers: counts and weighted SUMS (sum of avg*count) from earlier tasks/ranks.
// findCandidates_ adds this task's local learning itself.
class MPIReliabilityBrancher : public ParReliabilityBrancher {
public:
  MPIReliabilityBrancher(EnvPtr e, HandlerVector& h,
                         const UIntVector* tu, const UIntVector* td,
                         const DoubleVector* su, const DoubleVector* sd)
    : ParReliabilityBrancher(e, h), ptu_(tu), ptd_(td), psu_(su), psd_(sd), nodes_(0) {}

  using ParReliabilityBrancher::findBranches;

  Branches findBranches(RelaxationPtr rel, NodePtr node, ConstSolutionPtr sol,
                        SolutionPoolPtr sp, BrancherStatus& st, ModVector& mods) {
    ++nodes_;                                   // monotonic node counter for the 50-node cooldown
    const size_t n = rel->getNumVars();
    return ParReliabilityBrancher::findBranches(rel, node, sol, sp, st, mods,
             sized_(ptu_, n), sized_(ptd_, n), sized_(psu_, n), sized_(psd_, n), nodes_);
  }

private:
  const UIntVector *ptu_, *ptd_; const DoubleVector *psu_, *psd_; UInt nodes_;

  template <class V> static V sized_(const V* p, size_t n) {
    V v = p ? *p : V();
    v.resize(n, 0);                             // empty peers -> zeros, never out of range
    return v;
  }
};
}}