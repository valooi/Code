#ifndef TREES_H
#define TREES_H

#include <vector>
#include <string>

using std::vector, std::string;

/** 
 * @class trees_grid
 * @brief Implement parallel programming on forest fire simulation using MPI
 * 
 * Simulation of fire in grid is represented by:
 * - 0: Empty
 * - 1: Tree
 * - 2: Burning
 * - 3: Dead
 * 
 * Grid is stored in column major and distributed evenly across MPI processes by columns for parallel processing
 * 
 */

class trees_grid{
    private:
        vector<int> grid;           //Status of cell: 0 = Empty, 1 = Tree, 2 = Burning, 3 = Dead
        int N;                      //Size of starting grid (NxN)
        double p;                   //Probability of cell containing trees
        int M;                      //Number of independent runs 
        bool fire_reached_bottom;   //Check if fire reached bottom row
        int steps;                  //Steps taken for fire to stop burning
        vector<int> fires;          //Records if fire reached bottom row for each simulation
        vector<int> steps_taken;    //Records number of steps taken for each simulation
        vector<double> time_taken;  //Records number of time taken for each simulation

    public:
        /**
         * @brief Construct tree grid object
         * @param N Grid size (NxN)
         * @param p Probability of tree in a cell
         * @param M Number of simulation runs
         */
        trees_grid(int N, double p, int M);

        /**
         * @brief Distributes grid across MPI process by column
         * @param N Grid size (NxN)
         * @param procId Current process Id
         * @param numProcs Total number of process available
         * @param s_col Starting column for current process
         * @param e_col Ending column for current process
         */
        void grid_dist(int N, int procId, int numProcs, int& s_col, int& e_col);

        /**
         * @brief Read initial grid from text file
         * @param filename Input file name
         */
        void read_grid_txt(const string& filename);

        /**
         * @brief Generates random initial grid according to probability given
         * @param numProcs Total number of process available
         * @param procId Current process ID
         * @param curr_run Number of current simulation run
         */
        void gen_grid(int numProcs, int procId, int curr_run);

        /**
         * @brief Starts fire on the top row
         * @param procId Current process ID
         */
        void start_fire(int procId);
        
        /**
         * @brief Runs fire spreading simulation
         * @param procId Current process ID
         * @param numProcs Total number of process available
         */
        void fire_sim(int procId, int numProcs);

        /**
         * @brief Checks if fire reached bottom row
         * @param procId Current process ID
         */
        void bottom_fire(int procId);

        /**
         * @brief Visualize current grid state
         * @param procId Current process ID
         */
        void vis_grid(int procId);

        /**
         * @brief Record time taken for current simulation run
         * @param s_time Start time
         * @param e_time End time
         */
        void time_calc(double s_time, double e_time);

        /**
         * @brief Record fires and steps taken for current simulation run
         */
        void record_updates();

        /**
         * @brief Resets simulation state for new run
         */
        void reset();

        /**
         * @brief Output simulation results to files
         * @param single_file File for single results
         * @param avg_file File for aggregated results
         */
        void save_results(const string& single_file, const string& avg_file);
};


#endif //TREES_H