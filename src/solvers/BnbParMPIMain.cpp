//
// Minotaur -- It's only half bull!
//
// (C)opyright 2009 - 2026 The Minotaur Team.
//

/**
 * \file BnbParMPIMain.cpp
 * \brief The main function for solving instances by Distributed Branch-and-Bound (MPI).
 * \author Nayan Das, IIT Delhi
 */

#include <mpi.h>
#include <iostream>
#include <cstdlib>
#include <unistd.h>
#include "MinotaurConfig.h"
#include "BnbParMPI.h"
#include "Problem.h"
#include "Types.h"
#include "Environment.h"
#include "Option.h"

using namespace Minotaur;

int main(int argc, char** argv)
{
  // 1. Initialize MPI Environment
  MPI_Init(&argc, &argv);
  
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  std::cout << "[DEBUG] MPI Rank = " << rank
          << "/" << size
          << ", PID = " << getpid()
          << std::endl;

  // Every MPI process waits for GDB attachment
  // std::cout << "[DEBUG] Rank " << rank
  //         << " (PID " << getpid()
  //         << ") waiting for GDB attachment. Press ENTER to continue..."
  //         << std::endl;

  // std::cin.get();

  if (size < 2) {
    if (rank == 0) {
      std::cerr << "[Error] This framework requires at least 2 MPI processes (1 Master, 1+ Workers).\n";
      std::cerr << "Usage: mpirun -np <cores> ./mbnbparmpi [options] <instance.nl>\n";
    }
    MPI_Finalize();
    return 1;
  }

  EnvPtr env = (EnvPtr) new Environment();
  BnbParMPI bnbmpi(env);
  int err = 0;
  std::string dname, fname;
  ProblemPtr p = nullptr;
 
  bnbmpi.doSetup();

  // Parse command line for options set by the user.
  env->readOptions(argc, argv);
  
  // showInfo() inherently checks rank_ == 0 inside BnbParMPI to prevent duplicate printing
  if (0 != bnbmpi.showInfo()) {
    goto CLEANUP;
  }

  dname = env->getOptions()->findString("debug_sol")->getValue();
  fname = env->getOptions()->findString("problem_file")->getValue();
  
  if ("" == fname) {
    bnbmpi.showHelp();
    err = 1;
    goto CLEANUP;
  }

  // 2. Read the Problem
  // All MPI ranks must read the problem file to guarantee identical memory 
  // layouts, variables, and constraints before serialized nodes are dispatched.
  p = bnbmpi.readProblem(fname, dname, "mbnbparmpi", err);
  if (err) {
    if (rank == 0) std::cerr << "Error reading problem file: " << fname << "\n";
    goto CLEANUP;
  }

  // 3. Solve using the distributed solver
  err = bnbmpi.solve(p);
  if (err) {
    goto CLEANUP;
  }

CLEANUP:
  if (p) {
    delete p;
  }
  delete env;

  // 4. Finalize MPI
  MPI_Finalize();

  return err;
}