#pragma once

#include <vector>
#include <cstddef>
#include "Types.h"

namespace Minotaur {
namespace MPI {

class MPINodeSerializer {
public:
    /**
     * @brief Serializes a Minotaur Node into a flat byte buffer.
     * Extracts all scalars, loops through pmods/rmods, and converts
     * Variable pointers to integer indices.
     */
    /**  The Node* pointer should be const to imply that serialize only reads the Node object
     * dosen't modify it, this is an API incovinience can be corrected later.
     * Many getter functions in Node class aren't declared as const, this seems like an 
     * inconsistency, can be audited and resolved later.
     */
    static std::vector<char> serialize(Node* node); 

    /**
     * @brief Deserializes a byte buffer back into a Minotaur Node.
     * Uses the local Problem instance to resolve variable indices back to pointers.
     */
    static Node* deserialize(const std::vector<char>& buffer, Problem* problem);
};

} // namespace MPI
} // namespace Minotaur