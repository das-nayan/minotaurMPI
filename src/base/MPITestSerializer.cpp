// test_serializer.cpp
#include "MPINodeSerializer.h"
#include "Problem.h"
#include "Node.h"
#include "Branch.h"
#include "Types.h"
#include <cassert>
#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cstring>
#include <stdexcept>
#include "VarBoundMod.h"
#include "Modification.h"
#include "Environment.h"

using namespace Minotaur;
using namespace Minotaur::MPI;

// Helper to compare doubles safely
bool is_equal(double a, double b, double epsilon = 1e-12) {
    return std::abs(a - b) < epsilon;
}

// Helper to compare DoubleVectors safely
bool is_equal_vec(const DoubleVector& a, const DoubleVector& b, double epsilon = 1e-12) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!is_equal(a[i], b[i], epsilon)) return false;
    }
    return true;
}

// Deep comparison of two Minotaur nodes
void assert_nodes_equal(Node* original, Node* reconstructed) {
    // 1. Assert Base Scalars
    assert(original->getId() == reconstructed->getId());
    assert(original->getDepth() == reconstructed->getDepth());
    assert(original->getStatus() == reconstructed->getStatus());
    assert(is_equal(original->getLb(), reconstructed->getLb()));
    assert(is_equal(original->getTbScore(), reconstructed->getTbScore()));
    assert(is_equal(original->getVioVal(), reconstructed->getVioVal()));

    // 2. Assert Vectors (Math / Bounds / Counts)
    assert(original->getTimesDown() == reconstructed->getTimesDown());
    assert(original->getTimesUp() == reconstructed->getTimesUp());
    assert(is_equal_vec(original->getPCDown(), reconstructed->getPCDown()));
    assert(is_equal_vec(original->getPCUp(), reconstructed->getPCUp()));

    // 3. Assert Branch & Activity
    bool orig_has_branch = (original->getBranch() != nullptr);
    bool rec_has_branch = (reconstructed->getBranch() != nullptr);
    assert(orig_has_branch == rec_has_branch);
    
    if (orig_has_branch) {
        assert(is_equal(original->getBranch()->getActivity(), 
                        reconstructed->getBranch()->getActivity()));
    }

    // 4. Assert Modifications (Size check via iterators)
    size_t orig_pmods = std::distance(original->modsBegin(), original->modsEnd());
    size_t rec_pmods = std::distance(reconstructed->modsBegin(), reconstructed->modsEnd());
    assert(orig_pmods == rec_pmods);

    size_t orig_rmods = std::distance(original->modsrBegin(), original->modsrEnd());
    size_t rec_rmods = std::distance(reconstructed->modsrBegin(), reconstructed->modsrEnd());
    assert(orig_rmods == rec_rmods);

    // 5. Assert Branching Candidates
    assert(original->getBrCands() == reconstructed->getBrCands());
}

void run_roundtrip_tests() {
    using namespace Minotaur;
    using namespace Minotaur::MPI;

    std::cout << "[Test] Starting NodeSerializer Round-Trip Suite...\n";

    // Root node
    NodePtr root = new Node();
    root->setId(0);
    root->setDepth(0);
    root->setLb(-1e20);

    // Deep node
    BranchPtr br1 = new Branch();
    br1->setActivity(42.123456789);
    NodePtr parent1 = new Node();        // dummy parent
    NodePtr n1 = new Node(parent1, br1);
    n1->setId(105);
    n1->setDepth(14);
    n1->setLb(-15.5);

    std::vector<NodePtr> test_cases = {root, n1};

    EnvPtr env = (EnvPtr) new Environment();
    ProblemPtr dummy_prob = (ProblemPtr) new Problem(env);

    int passed = 0;
    for (NodePtr node : test_cases) {
        std::cout << "  -> Testing Node ID " << node->getId() << "... ";
        
        auto buffer = MPINodeSerializer::serialize(node);
        NodePtr reconstructed = MPINodeSerializer::deserialize(buffer, dummy_prob);
        
        assert_nodes_equal(node, reconstructed);
        std::cout << "PASS (" << buffer.size() << " bytes)\n";
        passed++;
        
        // Safe Cleanup for Reconstructed Node: Delete child first, then dummy parent
        NodePtr rec_parent = reconstructed->getParent();
        delete reconstructed;
        if (rec_parent != nullptr) {
            delete rec_parent;
        }
    }

    std::cout << "[Test] SUCCESS! " << passed << "/" << test_cases.size() 
              << " node round-trips validated flawlessly.\n";

    // Safe Cleanup for Original Test Cases
    for (NodePtr n : test_cases) {
        NodePtr p = n->getParent();
        delete n;
        if (p != nullptr) {
            delete p; // Safely deletes parent1 for n1, skips for root
        }
    }   

    // Clean up environment
    delete dummy_prob;
    delete env;
}

int main() {
    run_roundtrip_tests();
    return 0;
}