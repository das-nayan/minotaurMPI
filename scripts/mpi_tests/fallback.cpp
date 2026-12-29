// Preload library for fallback.sh: Ipopt reports a failure although it solved the problem.
// FB_STATUS  Ipopt return code to report (-3 error in step computation, 4 diverging
//            iterates, -1 iteration limit, -2 restoration failed)
// FB_FROM    first solve of each process that fails (1, 2, ...), FB_EVERY: then every k-th
// FB_BOTH    Ipopt return code of the fallback solve, if that has to fail too
// Failed points are spoiled, so using one would give wrong answers. A fallback solve is
// recognised by its iteration limit.
#include <dlfcn.h>
#include <cstdlib>
#include <set>
#include <vector>
#include "coin-or/IpIpoptApplication.hpp"
using namespace Ipopt;
static int num(const char* n, int d) { const char* e = getenv(n); return e ? atoi(e) : d; }
static bool fallback = false;
static std::set<IpoptApplication*> ready;           // had a real solve, so it can re-optimise
static bool hit(IpoptApplication* a) {
  static int calls = 0;
  Index lim = 0;
  a->Options()->GetIntegerValue("max_iter", lim, "");
  fallback = lim == 10000;
  if (fallback) return num("FB_BOTH", 0) != 0;
  const int k = ++calls - num("FB_FROM", 1);
  return k >= 0 && k % num("FB_EVERY", 1) == 0;
}
// Solves nothing, but returns a useless point, as Ipopt may after a failure.
static ApplicationReturnStatus spoil(const SmartPtr<TNLP>& t) {
  static std::set<TNLP*> kept;
  if (kept.insert(GetRawPtr(t)).second) t->AddRef(0);  // Ipopt would keep a reference too
  Index n, m, a, b; TNLP::IndexStyleEnum s;
  t->get_nlp_info(n, m, a, b, s);
  std::vector<Number> x(n, 1e20), z(n, 0), g(m, 0);
  t->finalize_solution(INTERNAL_ERROR, n, x.data(), z.data(), z.data(), m, g.data(), g.data(), -1e20, 0, 0);
  return (ApplicationReturnStatus)(fallback ? num("FB_BOTH", 0) : num("FB_STATUS", -3));
}
typedef ApplicationReturnStatus (*F)(IpoptApplication*, const SmartPtr<TNLP>&);
ApplicationReturnStatus IpoptApplication::OptimizeTNLP(const SmartPtr<TNLP>& t) {
  static F f = (F)dlsym(RTLD_NEXT, "_ZN5Ipopt16IpoptApplication12OptimizeTNLPERKNS_8SmartPtrINS_4TNLPEEE");
  if (hit(this)) { ready.erase(this); return spoil(t); }   // may be a new object at an old address
  ready.insert(this);
  return f(this, t);
}
ApplicationReturnStatus IpoptApplication::ReOptimizeTNLP(const SmartPtr<TNLP>& t) {
  static F f = (F)dlsym(RTLD_NEXT, "_ZN5Ipopt16IpoptApplication14ReOptimizeTNLPERKNS_8SmartPtrINS_4TNLPEEE");
  if (hit(this)) return spoil(t);
  if (ready.insert(this).second) {
    static F g = (F)dlsym(RTLD_NEXT, "_ZN5Ipopt16IpoptApplication12OptimizeTNLPERKNS_8SmartPtrINS_4TNLPEEE");
    return g(this, t);
  }
  return f(this, t);
}
