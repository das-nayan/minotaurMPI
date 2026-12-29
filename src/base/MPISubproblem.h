#pragma once
#include <vector>
#include <cmath>
#include "MPIPseudocosts.h"

namespace Minotaur {
namespace MPI {

struct BoundChange { int var; int isUpper; double value; };

struct Subproblem {
    int id;
    int tries;                         // how often it has failed on a worker
    double lb;                         // parent's relaxation objective
    std::vector<BoundChange> bounds;   // path from root
    Subproblem() : id(0), tries(0), lb(-INFINITY) {}
};

// Failed NLP solves and what the fallback made of them (MPIIpoptEngine.h).
struct EngineCounts {
    long failures = 0, retries = 0, rescued = 0;     // all solves
    long failuresSB = 0, rescuedSB = 0;              // the strong-branching part of them
    void add(const EngineCounts& c) {
        failures += c.failures; retries += c.retries; rescued += c.rescued;
        failuresSB += c.failuresSB; rescuedSB += c.rescuedSB;
    }
    void pack(std::vector<double>& m) const {
        for (long v : {failures, retries, rescued, failuresSB, rescuedSB}) m.push_back((double)v);
    }
    void unpack(const std::vector<double>& m, size_t& k) {
        for (long* v : {&failures, &retries, &rescued, &failuresSB, &rescuedSB}) *v = (long)m[k++];
    }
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
    int open;                          // nodes left unsolved when the task was stopped
    double lb, ub;                     // lb: smallest bound among them, INFINITY if none
    EngineCounts engine;
    Incumbent inc;

    SubResult() : taskId(0), worker(0), status(0), nodes(0), created(0),
                  engineProblems(0), improved(0), hadInc(0), open(0),
                  lb(0), ub(INFINITY) {}
};

// task: [id, tries, timeLeft, nB, (var,isUpper,value)*nB, nPC, (var,tu,td,su,sd)*nPC,
//        incValue, hasInc, x...]
// The pseudocosts are the master's from ramp-up; variables without any are left out.
// timeLeft is in seconds, not a clock time: clocks on different nodes do not agree.
inline std::vector<double> packTask(const Subproblem& s, const Incumbent& inc,
                                    double timeLeft, const Pseudocosts& pc) {
    std::vector<double> m;
    m.push_back(s.id);
    m.push_back(s.tries);
    m.push_back(timeLeft);
    m.push_back((double)s.bounds.size());
    for (const auto& b : s.bounds) {
        m.push_back(b.var); m.push_back(b.isUpper); m.push_back(b.value);
    }
    m.push_back((double)pc.known());
    for (size_t i = 0; i < pc.tu.size(); ++i) {
        if (!pc.tu[i] && !pc.td[i]) continue;
        m.push_back((double)i);
        m.push_back(pc.tu[i]); m.push_back(pc.td[i]);
        m.push_back(pc.su[i]); m.push_back(pc.sd[i]);
    }
    m.push_back(inc.value);
    m.push_back(inc.has() ? 1.0 : 0.0);
    if (inc.has()) m.insert(m.end(), inc.x.begin(), inc.x.end());
    return m;
}

inline void unpackTask(const std::vector<double>& m, Subproblem& s, Incumbent& inc,
                       double& timeLeft, Pseudocosts& pc) {
    size_t k = 0;
    s.id = (int)m[k++];
    s.tries = (int)m[k++];
    timeLeft = m[k++];
    size_t nB = (size_t)m[k++];
    s.bounds.clear();
    for (size_t i = 0; i < nB; ++i) {
        BoundChange b;
        b.var = (int)m[k++]; b.isUpper = (int)m[k++]; b.value = m[k++];
        s.bounds.push_back(b);
    }
    pc = Pseudocosts();
    for (size_t nPC = (size_t)m[k++]; nPC > 0; --nPC) {
        const size_t i = (size_t)m[k++];       // ascending
        pc.grow(i + 1);
        pc.tu[i] = (UInt)m[k++]; pc.td[i] = (UInt)m[k++];
        pc.su[i] = m[k++];       pc.sd[i] = m[k++];
    }
    inc.value = m[k++];
    bool has = (m[k++] != 0.0);
    inc.x.clear();
    if (has) inc.x.assign(m.begin() + k, m.end());
}

// result: [id,status,lb,ub,nodes,created,engineProblems,improved,hadInc,open,
//          5 engine counts,hasSol,x...]
inline std::vector<double> packResult(const SubResult& r) {
    std::vector<double> m = {
        (double)r.taskId, (double)r.status, r.lb, r.ub,
        (double)r.nodes, (double)r.created, (double)r.engineProblems,
        (double)r.improved, (double)r.hadInc, (double)r.open
    };
    r.engine.pack(m);
    m.push_back(r.inc.has() ? 1.0 : 0.0);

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

    r.open = (int)m[9];

    size_t k = 10;
    r.engine.unpack(m, k);
    if (m[k++] != 0.0) {
        r.inc.x.assign(m.begin() + k, m.end());
        r.inc.value = r.ub;
    }

    return r;
}

// failed task: [id, tries before this one, nB, (var,isUpper,value)*nB,
//               5 engine counts]
inline std::vector<double> packFailed(const Subproblem& s, const EngineCounts& c) {
    std::vector<double> m = {(double)s.id, (double)s.tries, (double)s.bounds.size()};
    for (const auto& b : s.bounds) {
        m.push_back(b.var); m.push_back(b.isUpper); m.push_back(b.value);
    }
    c.pack(m);
    return m;
}

inline Subproblem unpackFailed(const std::vector<double>& m, EngineCounts& c) {
    Subproblem s;
    size_t k = 0;
    s.id = (int)m[k++];
    s.tries = (int)m[k++];
    s.bounds.resize((size_t)m[k++]);
    for (auto& b : s.bounds) {
        b.var = (int)m[k++]; b.isUpper = (int)m[k++]; b.value = m[k++];
    }
    c.unpack(m, k);
    return s;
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