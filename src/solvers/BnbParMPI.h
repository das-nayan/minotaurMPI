//
// Minotaur -- It's only half bull!
//
// (C)opyright 2009 - 2026 The Minotaur Team.
//

/**
 * \file BnbParMPI.h
 * \brief Define the BnbParMPI class for distributed-memory branch-and-bound.
 * \author Nayan Das, IIT Delhi
 */

#ifndef MINOTAUR_BNBPARMPI_H
#define MINOTAUR_BNBPARMPI_H

#include "Types.h"
#include "AMPLInterface.h"
#include "Brancher.h"
#include "LPEngine.h"
#include "Presolver.h"
#include "Problem.h"
#include "Solver.h"

// MPI specific dependencies
#include <mpi.h>
#include "MPILoadCoordinator.h"
#include "MPIWorker.h"

namespace Minotaur {
  
  /**
   * The BnbParMPI class sets up methods for solving a convex MINLP instance using
   * a distributed-memory MPI implementation of Branch-and-Bound.
   * 
   * It overrides the standard Minotaur Solver interface to diverge execution 
   * based on the MPI rank, delegating search space management to the Master 
   * and node relaxation to the Workers.
   */
  class BnbParMPI : public Solver {
    public:
      /// Default constructor.
      BnbParMPI(EnvPtr env);

      /// Destroy.
      ~BnbParMPI();

      /// Setup environment, read MPI rank/size, and parse initial options.
      void doSetup();

      /// Show help messages.
      void showHelp() const;

      /// Display run information.
      int showInfo();

      /// Solve the problem. 
      /// This method will diverge: Rank 0 acts as the LoadCoordinator, 
      /// while Ranks 1..N act as MPIWorkers.
      virtual int solve(ProblemPtr p);

      /// Get status of the last solve.
      virtual SolveStatus getStatus() { return status_; }

      /// Get solution of the last solve.
      virtual SolutionPtr getSol() { return sol_; }

      /// Return the upper bound for the optimal value.
      double getUb() { return ub_; }

      /// Return the lower bound for the optimal value.
      double getLb() { return lb_; }

    private:
      const static std::string me_;
      double objSense_;
      SolutionPtr sol_;
      double lb_, ub_;
      ProblemPtr oinst_;
      SolveStatus status_;
      
      // MPI execution state
      int rank_;
      int size_;

      /// Master-specific execution loop
      void runMaster_(ProblemPtr p);
      
      /// Worker-specific execution loop
      // void runWorker_(ProblemPtr p, HandlerVector &handlers);

      void runWorker_(ProblemPtr p);   // was (ProblemPtr, HandlerVector&)

      /// Instantiate the math engines (e.g., IPOPT, FilterSQP) for the worker ranks
      int getEngines_(Engine **nlp_e, LPEngine **lp_e);
      
      /// Apply global presolving before distributing the problem
      PresolverPtr presolve_(HandlerVector &handlers);
      
      /// Load configurations from the Minotaur environment
      void setInitialOptions_();

      /// Factory to instantiate the correct brancher based on user options
      BrancherPtr getBrancher_(HandlerVector handlers, EnginePtr e);

      /// Gather global statistics and print the final solver status
      void writeBnbMPIStatus_(double wallTimeStart, clock_t clockTimeStart);
  };

} // namespace Minotaur

#endif // MINOTAUR_BNBPARMPI_H