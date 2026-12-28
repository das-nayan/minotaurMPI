// Preload library for rampfail.sh: the master's ramp-up hits trouble. Only rank 0 is
// affected, so every task can still be solved by a worker.
// RAMPFAIL=engine:K  the engine reports an error from its K-th status query on, K > 1:
//                    query 1 is the separate root solve
// RAMPFAIL=nocand:K  from the K-th feasibility check on, no point is feasible
#include <mpi.h>
#include <dlfcn.h>
#include <cstdlib>
#include <cstring>
#include "IpoptEngine.h"
#include "Problem.h"
static bool now(const char* kind) {
  static int rank = -1, calls = 0;
  if (rank < 0) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const char* e = getenv("RAMPFAIL"); const size_t n = strlen(kind);
  return rank == 0 && e && !strncmp(e, kind, n) && ++calls >= atoi(e + n + 1);
}
namespace Minotaur {
EngineStatus IpoptEngine::getStatus() { return now("engine") ? EngineError : status_; }
bool Problem::isFeasible(const double* x, double o, double& v) const {
  typedef bool (*F)(const Problem*, const double*, double, double&);
  static F f = (F)dlsym(RTLD_NEXT, "_ZNK8Minotaur7Problem10isFeasibleEPKddRd");
  return now("nocand") ? false : f(this, x, o, v);
}
}
