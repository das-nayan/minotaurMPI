// Preload library for nocand.sh. Reproduces "infeasible point, but nothing to branch on":
// Problem::isFeasible says "no" for every point, in the first NOCAND_TASKS tasks
// (counted per worker) that this process receives.
#include <mpi.h>
#include <dlfcn.h>
#include <cstdlib>
#include "Problem.h"
static int tasks = 0;
extern "C" int MPI_Recv(void* b, int n, MPI_Datatype t, int s, int tag, MPI_Comm c, MPI_Status* st) {
  if (tag == 200) ++tasks;
  return PMPI_Recv(b, n, t, s, tag, c, st);
}
namespace Minotaur {
bool Problem::isFeasible(const double* x, double o, double& v) const {
  typedef bool (*F)(const Problem*, const double*, double, double&);
  static F f = (F)dlsym(RTLD_NEXT, "_ZNK8Minotaur7Problem10isFeasibleEPKddRd");
  const char* e = getenv("NOCAND_TASKS");
  if (tasks > 0 && e && tasks <= atoi(e)) return false;
  return f(this, x, o, v);
}
}
