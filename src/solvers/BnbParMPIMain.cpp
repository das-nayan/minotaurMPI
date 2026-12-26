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
#include <fstream>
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

  EnvPtr env = (EnvPtr) new Environment();
  BnbParMPI bnbmpi(env);
  int err = 0;
  std::string dname, fname;
  ProblemPtr p = nullptr;
  // How the run ended, for the RESULT line. NotStarted: nothing to report (help).
  SolveStatus status = NotStarted;
  MPI_Request bar = MPI_REQUEST_NULL;
  int state = 0, worst = 0;    // reading: 0 = ok, 1 = time limit, 2 = error
 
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

  if (size < 2) {
    std::cerr << "[Error] This framework requires at least 2 MPI processes (1 Master, 1+ Workers).\n";
    std::cerr << "Usage: mpirun -np <cores> ./mbnbparmpi [options] <instance.nl>\n";
    status = SolveError;
    err = 1;
    goto CLEANUP;
  }

  // The AMPL reader calls exit() on a missing file, so check first.
  // As in AMPL, the .nl extension may be left out.
  state = (std::ifstream(fname).good() || std::ifstream(fname + ".nl").good()) ? 0 : 2;
  MPI_Allreduce(&state, &worst, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (worst != 0) {
    if (rank == 0) std::cerr << "Error reading problem file: " << fname << "\n";
    status = SolveError;
    err = 1;
    goto CLEANUP;
  }

  // 2. Read the Problem
  // All MPI ranks must read the problem file to guarantee identical memory 
  // layouts, variables, and constraints before serialized nodes are dispatched.
  p = bnbmpi.readProblem(fname, dname, "mbnbparmpi", err);
  // readProblem() returns no problem and no error if time_limit has passed.
  // All ranks must agree on whether to go on, or the others would wait forever.
  state = err ? 2 : (p ? 0 : 1);
  MPI_Allreduce(&state, &worst, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (worst != 0) {
    if (rank == 0 && worst == 2)
      std::cerr << "Error reading problem file: " << fname << "\n";
    status = (worst == 1) ? TimeLimitReached : SolveError;
    err = (worst == 1) ? 0 : 1;
    goto CLEANUP;
  }

  // 3. Solve using the distributed solver
  err = bnbmpi.solve(p);
  status = err ? SolveError : bnbmpi.getStatus();

CLEANUP:
  // Last line of the run: let the workers flush their output first.
  // Rank 0 does not wait forever, in case a worker hangs while shutting down.
  std::cout << std::flush;
  if (!bnbmpi.hung()) {
    MPI_Ibarrier(MPI_COMM_WORLD, &bar);
    if (rank == 0) {
      const double giveUp = MPI_Wtime() + bnbmpi.hangTimeLeft();
      int done = 0;
      while (!done) {
        MPI_Test(&bar, &done, MPI_STATUS_IGNORE);
        if (!done && MPI_Wtime() >= giveUp) {
          std::cerr << "[Master] HANG: a worker did not shut down" << std::endl;
          bnbmpi.setHung();
          break;
        }
      }
    } else {
      MPI_Wait(&bar, MPI_STATUS_IGNORE);
    }
  }
  if (rank == 0 && status != NotStarted) {
    bnbmpi.printResult(fname, status);
  }
  if (bnbmpi.hung()) {
    sleep(1);                               // let mpirun forward the output first
    MPI_Abort(MPI_COMM_WORLD, 3);
  }

  if (p) {
    delete p;
  }
  delete env;

  // 4. Finalize MPI
  MPI_Finalize();

  return err;
}