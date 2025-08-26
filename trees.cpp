#include "trees.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono> 
#include <cstdlib> 
#include <cassert>
#include <numeric>
#include <mpi.h>

using namespace std;

//Initialises the trees object with constructor
trees_grid::trees_grid(int N, double p, int M)
    :N(N), p(p), M(M), steps(0), fire_reached_bottom(false), grid(N*N, 0), steps_taken(), time_taken(), fires(){}

void trees_grid::read_grid_txt(const string& filename){
    // reading txt file
    ifstream file(filename);
    string line;

    //extract N from the input file
    getline(file,line);
    stringstream ss(line);
    int v, col_count = 0;
    while(ss >> v){
        col_count++;
    }
    N = col_count;
    //resize grid with new N
    grid.resize(N*N, 0);

    //read the file again from the beginning
    file.clear();
    file.seekg(0);

    for(int row = 0; row<N && getline(file,line); row++){
        stringstream ss(line);
        for(int col = 0; col<N; col++){
            int v;
            ss >> v;
            grid[col*N + row] = v; //store by column major
        }
    }

    file.close();
}

void trees_grid::grid_dist(int N, int procId, int numProcs, int& s_col, int& e_col){
    s_col = 0;
    e_col = N;
    if(numProcs > 1){
        int n_cols = N / numProcs; 
        int remainder = N % numProcs;
        //where remainder exist, first N = remainder processes evenly distribute the remainder columns
        s_col = procId * n_cols + min(procId, remainder);
        e_col = s_col + n_cols + (procId < remainder ? 1:0);
    }
}

void trees_grid::gen_grid(int numProcs, int procId, int run_counter){
    unsigned int seed;  

    if(procId == 0){
        //using time to ensure seed is different for each run
        auto now = chrono::high_resolution_clock::now();
        //nanoseconds is used as a single run terminates within one second
        auto ns = chrono::duration_cast<chrono::nanoseconds>(
                    now.time_since_epoch()).count();
        seed = static_cast<unsigned int>(ns) + (run_counter++ * 1000);
    }

    //broadcast seed with all processes
    MPI_Bcast(&seed, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    //ensure seed is different for each process to prevent repeating columns
    srand(seed + procId);

    //distribute the grids
    int s_col, e_col;
    grid_dist(N, procId, numProcs, s_col, e_col);
    int local_cols = e_col - s_col;
    
    for(int col = s_col; col < e_col; col++){
        for(int row = 0; row < N; row++){
            //obtain a random number between 0 and 1
            double rand_num = static_cast<double>(rand()) / RAND_MAX;
            grid[col*N + row] =  (rand_num < p) ? 1 : 0;
        }
    }

    //initiate vector to store the number of data to receive for each process
    vector<int> recvcounts(numProcs);

    //initiate vector to store starting point to store data from each process
    vector<int> s_pos(numProcs);

    //calculate the recvcounts and start position for each process in root
    if (procId == 0) {
        int ndata = 0;
        for(int i = 0; i < numProcs; i++){
            int curr_s_col, curr_e_col;
            grid_dist(N, i, numProcs, curr_s_col, curr_e_col);
            recvcounts[i] = N * (curr_e_col - curr_s_col);
            s_pos[i] = ndata;
            ndata += recvcounts[i];
        }
    }

    //gather data onto root process
    MPI_Gatherv(
        (procId == 0) ? MPI_IN_PLACE : &grid[s_col*N],  N * local_cols, MPI_INT, &grid[0], recvcounts.data(), s_pos.data(), MPI_INT, 0, MPI_COMM_WORLD
    );
}

void trees_grid::start_fire(int procId){
    if(procId == 0){
        for(int col = 0; col < N; col++){
            //set all trees on top row on fire
            if(grid[col*N + 0] == 1){
                grid[col*N + 0] = 2;
            }
        }
    }
    //broadcast to share updated grid with all processes
    MPI_Bcast(grid.data(), N * N, MPI_INT, 0, MPI_COMM_WORLD);
}


void trees_grid::fire_sim(int procId, int numProcs){
    int s_col, e_col;
    grid_dist(N, procId, numProcs, s_col, e_col);

    //store updated grids
    vector<int> new_grid(N*N);
    bool burning_trees = true;
    steps = 0;

    //obtain the neighbour process ID
    int l_neighbour = (procId > 0) ? procId - 1 : MPI_PROC_NULL;
    int r_neighbour = (procId == numProcs - 1) ? MPI_PROC_NULL : procId + 1;

    //initiate ghost vectors
    vector<int> l_ghost(N), r_ghost(N);

    //initialise for allgather at the end
    vector<int> recvcounts(numProcs);
    vector<int> s_pos(numProcs);
    int ndata = 0;

    for (int i = 0; i < numProcs; i++) {
        int curr_s_col, curr_e_col;
        grid_dist(N, i, numProcs, curr_s_col, curr_e_col);
        recvcounts[i] = N * (curr_e_col - curr_s_col);
        s_pos[i] = ndata;
        ndata += recvcounts[i];
    }

    //start simulation
    while(burning_trees){
        //send and receive ghost columns with neighbours
        //send left column, receive right column
        MPI_Sendrecv(&grid[s_col * N], N, MPI_INT, l_neighbour, 0,
                    r_ghost.data(), N, MPI_INT, r_neighbour, 0, 
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        //send right column, receive left column
        MPI_Sendrecv(&grid[(e_col - 1) * N], N, MPI_INT, r_neighbour, 0,
                    l_ghost.data(), N, MPI_INT, l_neighbour, 0, 
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        
        //store local burning to check if there are burning trees after updates
        int local_burning = 0;

        //update new grids
        for(int col = s_col; col < e_col; col++){
            for(int row = 0; row < N; row++){
                int cell = col * N + row;
                //copy into new grid
                new_grid[cell] = grid[cell];

                //check neighbours for tree cells
                if(grid[cell] == 1){
                    //initiate boolean for fire on neighbour cells
                    bool left_cell = false, right_cell = false, top_cell = false, bottom_cell = false;
                    
                    //checking the left cell
                    if(col > s_col){
                        left_cell = (grid[cell - N] == 2);
                    }else if(l_neighbour != MPI_PROC_NULL){
                        left_cell = (l_ghost[row] == 2);
                    }

                    //checking the right cell
                    if(col < e_col - 1){
                        right_cell = (grid[cell + N] == 2);
                    }else if(r_neighbour != MPI_PROC_NULL){
                        right_cell = (r_ghost[row] == 2);
                    }

                    //checking the top cell
                    if(row != 0){
                        top_cell = (grid[cell - 1] == 2);
                    }

                    //checking bottom cell
                    if(row != N-1){
                        bottom_cell = (grid[cell + 1] == 2);
                    }

                    if(left_cell || right_cell || top_cell || bottom_cell){
                        new_grid[cell] = 2;
                        local_burning = 1;
                    }
                }
                //update burning tree to die
                else if(grid[cell] == 2){
                    new_grid[cell] = 3;
                }
            }
        }

        MPI_Allgatherv(&new_grid[s_col*N], recvcounts[procId], MPI_INT, 
                        grid.data(), recvcounts.data(), s_pos.data(), MPI_INT, MPI_COMM_WORLD);

        //check if burning trees exists
        int global_burning;
        MPI_Allreduce(&local_burning, &global_burning, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        burning_trees = (global_burning == 1);

        //update grid in each step (only for grids used in current process)
        steps++;
    }
}

void trees_grid::bottom_fire(int procId){
    //check if there are any dead cells in bottom row
    if(procId == 0){
        for(int col = 0; col < N; col++){
            int cell = grid[col*N + (N-1)];
            if(cell == 3){
                fire_reached_bottom = true;
                break;
            }
        }
    }
}

void trees_grid::vis_grid(int procId){
    if(procId == 0){
        cout << "Visualising" << endl;
        for(int i = 0; i < N; i++){
            for(int j = 0; j < N; j++){
                //convert data to row major for visualisation
                cout << grid[j*N + i] << " ";
            }
            cout << endl;
        }
        cout << endl;
    }
}

void trees_grid::time_calc(double s_time, double e_time){
    //save data for time taken
    time_taken.push_back(e_time - s_time);
}

void trees_grid::record_updates(){
    //save data for steps taken and fires
    steps_taken.push_back(steps);
    fires.push_back((fire_reached_bottom) ? 1 : 0);
}

void trees_grid::reset(){
    steps = 0;
    fire_reached_bottom = false;
}

void trees_grid::save_results(const string& single_file, const string& avg_file){
    ofstream single_output(single_file);
    
    for(int i = 0; i < M; i++){
        single_output << (time_taken[i] * 1000) << "," << steps_taken[i] << "," << fires[i] << "\n";
    }

    single_output.close();

    ofstream avg_output(avg_file);

    //calculate and save averages
    double avg_time = (accumulate(time_taken.begin(), time_taken.end(), 0.0) / M) * 1000;
    double avg_steps = accumulate(steps_taken.begin(), steps_taken.end(), 0.0) / M;
    //save in percentage for easier visualisation
    double percentage_bottom_reached = (accumulate(fires.begin(), fires.end(), 0.0) / M) * 100;
                                     
    avg_output << avg_time << "," << avg_steps << "," << percentage_bottom_reached << "\n";
    avg_output.close();
}