#include "MPINodeSerializer.h"
#include <cstring>
#include <stdexcept>
#include "Node.h"
#include "Problem.h"
#include "Branch.h"
#include "VarBoundMod.h"
#include "Modification.h"
#include "Types.h"

namespace Minotaur {
namespace MPI {

// Helpers for standard scalars (int, double, enum, etc.)
template<typename T>
void write_val(std::vector<char>& buf, const T& val) {
    const char* ptr = reinterpret_cast<const char*>(&val);
    buf.insert(buf.end(), ptr, ptr + sizeof(T));
}

template<typename T>
T read_val(const std::vector<char>& buf, size_t& offset) {
    if (offset + sizeof(T) > buf.size()) {
        throw std::runtime_error("MPINodeSerializer: Buffer overflow during read!");
    }
    T val;
    std::memcpy(&val, buf.data() + offset, sizeof(T));
    offset += sizeof(T);
    return val;
}

// Helpers for std::vector types (DoubleVector, UIntVector)
template<typename T>
void write_vec(std::vector<char>& buf, const std::vector<T>& vec) {
    size_t size = vec.size();
    write_val(buf, size);
    if (size > 0) {
        const char* ptr = reinterpret_cast<const char*>(vec.data());
        buf.insert(buf.end(), ptr, ptr + (size * sizeof(T)));
    }
}

template<typename T>
std::vector<T> read_vec(const std::vector<char>& buf, size_t& offset) {
    size_t size = read_val<size_t>(buf, offset);
    std::vector<T> vec(size);
    if (size > 0) {
        if (offset + size * sizeof(T) > buf.size()) {
            throw std::runtime_error("MPINodeSerializer: Vector buffer overflow!");
        }
        std::memcpy(vec.data(), buf.data() + offset, size * sizeof(T));
        offset += size * sizeof(T);
    }
    return vec;
}

// Core Serialization Logic
std::vector<char> MPINodeSerializer::serialize(Node* node) {
    std::vector<char> buf;
    buf.reserve(1024); 

    // 1. Pack Base Scalars
    write_val(buf, node->getId());
    write_val(buf, node->getDepth());
    write_val(buf, node->getLb());
    write_val(buf, node->getStatus());       
    write_val(buf, node->getTbScore());
    write_val(buf, node->getVioVal());

    // 1.5 Pack Vectors 
    write_vec(buf, node->getPCDown());
    write_vec(buf, node->getPCUp());
    write_vec(buf, node->getTimesDown());
    write_vec(buf, node->getTimesUp()); 

    // 2. Pack Branch Flag and Activity
    bool has_branch = (node->getBranch() != nullptr);
    write_val<bool>(buf, has_branch);

    if (has_branch) {
        write_val<double>(buf, node->getBranch()->getActivity());
    }

    // 3. Pack pmods (Modifications)
    auto pmods_begin = node->modsBegin();
    auto pmods_end   = node->modsEnd();

    size_t numPMods = std::distance(pmods_begin, pmods_end);
    write_val(buf, numPMods);

    for (auto it = pmods_begin; it != pmods_end; ++it) {
        ModificationPtr mod = *it;

        if (auto *vbm = dynamic_cast<VarBoundMod*>(mod)) {
            write_val(buf, static_cast<int>(1)); // type 1
            write_val(buf, vbm->getVar()->getIndex());
            write_val(buf, static_cast<int>(vbm->getLU()));
            write_val(buf, vbm->getNewVal());

        } else if (auto *vbm2 = dynamic_cast<VarBoundMod2*>(mod)) {
            write_val(buf, static_cast<int>(2)); // type 2
            write_val(buf, vbm2->getVar()->getIndex());
            write_val(buf, vbm2->getNewLb());
            write_val(buf, vbm2->getNewUb());
        } else {
            throw std::runtime_error("MPINodeSerializer: unsupported pmod type");
        }
    }

    // 4. Pack rmods
    auto rmods_begin = node->modsrBegin();
    auto rmods_end   = node->modsrEnd();

    size_t numRMods = std::distance(rmods_begin, rmods_end);
    write_val(buf, numRMods);

    for (auto it = rmods_begin; it != rmods_end; ++it) {
        ModificationPtr mod = *it;

        if (auto *vbm = dynamic_cast<VarBoundMod*>(mod)) {
            write_val(buf, static_cast<int>(1));
            write_val(buf, vbm->getVar()->getIndex());
            write_val(buf, static_cast<int>(vbm->getLU()));
            write_val(buf, vbm->getNewVal());

        } else if (auto *vbm2 = dynamic_cast<VarBoundMod2*>(mod)) {
            write_val(buf, static_cast<int>(2));
            write_val(buf, vbm2->getVar()->getIndex());
            write_val(buf, vbm2->getNewLb());
            write_val(buf, vbm2->getNewUb());
        } else {
            throw std::runtime_error("MPINodeSerializer: unsupported rmod type");
        }
    }

    // 5. Pack Branching Candidates
    write_vec(buf, node->getBrCands());

    return buf;
}

Node* MPINodeSerializer::deserialize(const std::vector<char>& buf, Problem* problem) {
    size_t offset = 0;

    // 1. Unpack base scalars
    int id = read_val<int>(buf, offset);
    int depth = read_val<int>(buf, offset);
    double lb = read_val<double>(buf, offset);
    NodeStatus status = read_val<NodeStatus>(buf, offset);
    double tbScore = read_val<double>(buf, offset);
    double vioVal = read_val<double>(buf, offset);

    // 1.5 Unpack Vectors safely
    DoubleVector pcDown = read_vec<double>(buf, offset);
    DoubleVector pcUp = read_vec<double>(buf, offset);
    UIntVector timesDown = read_vec<UInt>(buf, offset);
    UIntVector timesUp = read_vec<UInt>(buf, offset);

    // 2. Unpack Branch Flag & Activity
    bool has_branch = read_val<bool>(buf, offset);
    BranchPtr reconstructedBranch = nullptr;

    if (has_branch) {
        double branchActivity = read_val<double>(buf, offset);
        reconstructedBranch = new Branch();
        reconstructedBranch->setActivity(branchActivity);
    }

    // 3. Instantiate the Node
    Node* node = nullptr;
    if (has_branch) {
        Node* dummy_parent = new Node();
        node = new Node(dummy_parent, reconstructedBranch);
    } else {
        node = new Node();
    }

    // 4. Apply standard scalars and vectors
    node->setId(id);
    node->setDepth(depth);
    node->setLb(lb);
    node->setStatus(status);
    node->setTbScore(tbScore);
    node->setVioVal(vioVal);
    
    node->setPCDown(pcDown);
    node->setPCUp(pcUp);
    node->setTimesDown(timesDown);
    node->setTimesUp(timesUp);

    // 5. Unpack pmods
    size_t num_pmods = read_val<size_t>(buf, offset);
    for (size_t i = 0; i < num_pmods; ++i) {
        int type_tag = read_val<int>(buf, offset);
        int var_index = read_val<int>(buf, offset);
        
        VariablePtr var = nullptr;
        if (problem != nullptr) {
            var = problem->getVariable(var_index); 
        }

        if (type_tag == 1) {
            int lu_int = read_val<int>(buf, offset);
            double newVal = read_val<double>(buf, offset);
            node->addPMod(new VarBoundMod(var, static_cast<BoundType>(lu_int), newVal));
        } else if (type_tag == 2) {
            double newLb = read_val<double>(buf, offset);
            double newUb = read_val<double>(buf, offset);
            node->addPMod(new VarBoundMod2(var, newLb, newUb));
        }
    }

    // 6. Unpack rmods
    size_t num_rmods = read_val<size_t>(buf, offset);
    for (size_t i = 0; i < num_rmods; ++i) {
        int type_tag = read_val<int>(buf, offset);
        int var_index = read_val<int>(buf, offset);
        
        VariablePtr var = nullptr;
        if (problem != nullptr) {
            var = problem->getVariable(var_index);
        }

        if (type_tag == 1) {
            int lu_int = read_val<int>(buf, offset);
            double newVal = read_val<double>(buf, offset);
            node->addRMod(new VarBoundMod(var, static_cast<BoundType>(lu_int), newVal));
        } else if (type_tag == 2) {
            double newLb = read_val<double>(buf, offset);
            double newUb = read_val<double>(buf, offset);
            node->addRMod(new VarBoundMod2(var, newLb, newUb));
        }
    }

    // 7. Unpack Branching Candidates using our vector helper
    node->setBrCands(read_vec<UInt>(buf, offset));

    return node;
}

} // namespace MPI
} // namespace Minotaur