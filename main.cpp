#include "trees.h"
#include <iostream>
#include <mpi.h>

using namespace std;


void run_simulation(int N, double p, int M, int procId, int numProcs, const string& single_file, const string& avg_file, bool random = true){
    //construct forest as trees_grid object
    trees_grid forest(N,p,M);

    for(int curr_run = 0; curr_run < M; curr_run++){
        //reset the forest for each run
        forest.reset();
        if(random){
            //generate grid as required
            forest.gen_grid(numProcs, procId, curr_run);
        }else{
            string filename = "input.txt";
            forest.read_grid_txt(filename);
        }
        
        //ensure all processes arrive before starting time calculation
        MPI_Barrier(MPI_COMM_WORLD);
        double start_time = MPI_Wtime();

        //start fire simulation and check if fire reached bottom grid
        forest.start_fire(procId);
        forest.fire_sim(procId, numProcs);
        forest.bottom_fire(procId);

        //ensure all processes arrive before ending time calculation
        MPI_Barrier(MPI_COMM_WORLD);
        double end_time = MPI_Wtime();
        
        if(procId == 0){
            //record all the statistics in vector
            forest.time_calc(start_time, end_time);
            forest.record_updates();
        }
    }

    if (procId == 0) {
        //output results for current run into csv
        forest.save_results(single_file, avg_file);
    }

}

int main(int argc, char** argv){
    MPI_Init(&argc, &argv);

    //extract arguments
    int N = atoi(argv[1]);
    double p = atof(argv[2]);
    int M = atoi(argv[3]);
    std::string single_file = argv[4];
    std::string avg_file = argv[5];

    int numProcs, procId;
    MPI_Comm_size(MPI_COMM_WORLD, &numProcs);
    MPI_Comm_rank(MPI_COMM_WORLD, &procId);

    run_simulation(N, p, M, procId, numProcs, single_file, avg_file);

    MPI_Finalize();

    return 0;
}