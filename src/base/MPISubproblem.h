#pragma once
#include <vector>
#include <cmath>

namespace Minotaur {
namespace MPI {

struct BoundChange { int var; int isUpper; double value; };

struct Subproblem {
    int id;
    double lb;                         // parent's relaxation objective
    std::vector<BoundChange> bounds;   // path from root
    Subproblem() : id(0), lb(-INFINITY) {}
};

struct Incumbent {
    double value;
    std::vector<double> x;             // primal vector, empty if none
    Incumbent() : value(INFINITY) {}
    bool has() const { return !x.empty(); }
};

struct SubResult {
    int taskId, worker, status, nodes, created, engineProblems, improved;
    int hadInc;
    double lb, ub;
    Incumbent inc;

    SubResult() : taskId(0), worker(0), status(0), nodes(0), created(0),
                  engineProblems(0), improved(0), hadInc(0),
                  lb(0), ub(INFINITY) {}
};

// task: [id, nB, (var,isUpper,value)*nB, incValue, hasInc, x...]
inline std::vector<double> packTask(const Subproblem& s, const Incumbent& inc) {
    std::vector<double> m;
    m.push_back(s.id);
    m.push_back((double)s.bounds.size());
    for (const auto& b : s.bounds) {
        m.push_back(b.var); m.push_back(b.isUpper); m.push_back(b.value);
    }
    m.push_back(inc.value);
    m.push_back(inc.has() ? 1.0 : 0.0);
    if (inc.has()) m.insert(m.end(), inc.x.begin(), inc.x.end());
    return m;
}

inline void unpackTask(const std::vector<double>& m, Subproblem& s, Incumbent& inc) {
    size_t k = 0;
    s.id = (int)m[k++];
    size_t nB = (size_t)m[k++];
    s.bounds.clear();
    for (size_t i = 0; i < nB; ++i) {
        BoundChange b;
        b.var = (int)m[k++]; b.isUpper = (int)m[k++]; b.value = m[k++];
        s.bounds.push_back(b);
    }
    inc.value = m[k++];
    bool has = (m[k++] != 0.0);
    inc.x.clear();
    if (has) inc.x.assign(m.begin() + k, m.end());
}

// result: [id,status,lb,ub,nodes,created,engineProblems,improved,hasSol,x...]
inline std::vector<double> packResult(const SubResult& r) {
    std::vector<double> m = {
        (double)r.taskId, (double)r.status, r.lb, r.ub,
        (double)r.nodes, (double)r.created, (double)r.engineProblems,
        (double)r.improved, (double)r.hadInc,
        r.inc.has() ? 1.0 : 0.0
    };

    if (r.inc.has())
        m.insert(m.end(), r.inc.x.begin(), r.inc.x.end());

    return m;
}

inline SubResult unpackResult(const std::vector<double>& m) {
    SubResult r;

    r.taskId = (int)m[0];
    r.status = (int)m[1];
    r.lb = m[2];
    r.ub = m[3];
    r.nodes = (int)m[4];
    r.created = (int)m[5];
    r.engineProblems = (int)m[6];
    r.improved = (int)m[7];
    r.hadInc = (int)m[8];

    if (m[9] != 0.0) {
        r.inc.x.assign(m.begin() + 10, m.end());
        r.inc.value = r.ub;
    }

    return r;
}

// donation: [count, then per subproblem: lb, nB, (var,isUpper,value)*nB]
inline std::vector<double> packSubproblems(const std::vector<Subproblem>& v) {
    std::vector<double> m;
    m.push_back((double)v.size());
    for (const auto& s : v) {
        m.push_back(s.lb);
        m.push_back((double)s.bounds.size());
        for (const auto& b : s.bounds) {
            m.push_back(b.var); m.push_back(b.isUpper); m.push_back(b.value);
        }
    }
    return m;
}

inline std::vector<Subproblem> unpackSubproblems(const std::vector<double>& m) {
    std::vector<Subproblem> v;
    size_t k = 0, n = (size_t)m[k++];
    for (size_t i = 0; i < n; ++i) {
        Subproblem s;
        s.lb = m[k++];
        size_t nB = (size_t)m[k++];
        for (size_t j = 0; j < nB; ++j) {
            BoundChange b;
            b.var = (int)m[k++]; b.isUpper = (int)m[k++]; b.value = m[k++];
            s.bounds.push_back(b);
        }
        v.push_back(s);
    }
    return v;
}

} // MPI
} // Minotaur