#pragma once
#include <cstddef>
#include <vector>
#include "Types.h"
#include "Timer.h"                     // ParTreeManager.h needs it
#include "ParReliabilityBrancher.h"

namespace Minotaur {
namespace MPI {

// Pseudocosts per variable of the presolved problem, in the form in which
// ParReliabilityBrancher takes them from its peers: counts, and weighted sums
// (sum of average * count). Empty or shorter vectors mean zeros.
struct Pseudocosts {
    UIntVector   tu, td;               // counts up, down
    DoubleVector su, sd;               // sums up, down

    bool empty() const { return tu.empty(); }

    void grow(size_t n) {
        if (tu.size() >= n) return;
        tu.resize(n, 0);  td.resize(n, 0);
        su.resize(n, 0.); sd.resize(n, 0.);
    }

    void add(const Pseudocosts& o) {
        grow(o.tu.size());
        for (size_t i = 0; i < o.tu.size(); ++i) {
            tu[i] += o.tu[i]; su[i] += o.su[i];
            td[i] += o.td[i]; sd[i] += o.sd[i];
        }
    }

    // What the brancher has learned itself, without what it was given.
    static Pseudocosts learnedBy(const ParReliabilityBrancher& b) {
        Pseudocosts c;
        c.tu = b.getTimesUp(); c.td = b.getTimesDown();
        c.su = b.getPCUp();    c.sd = b.getPCDown();
        for (size_t i = 0; i < c.tu.size(); ++i) { c.su[i] *= c.tu[i]; c.sd[i] *= c.td[i]; }
        return c;
    }

    // Limit the counts to `max`, scaling the sums so the averages stay the same.
    void cap(UInt max) { cap_(tu, su, max); cap_(td, sd, max); }

    // Variables with at least one observation.
    size_t known() const {
        size_t k = 0;
        for (size_t i = 0; i < tu.size(); ++i) if (tu[i] || td[i]) ++k;
        return k;
    }

private:
    static void cap_(UIntVector& cnt, DoubleVector& sum, UInt max) {
        for (size_t i = 0; i < cnt.size(); ++i) {
            if (cnt[i] <= max) continue;
            sum[i] *= (double)max / cnt[i];
            cnt[i] = max;
        }
    }
};

} // MPI
} // Minotaur
