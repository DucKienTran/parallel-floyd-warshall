#include "common.hpp"
#include "fw_serial.hpp"
#include "fw_tbb_dag.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <tbb/global_control.h>
#include <vector>

using namespace std;

int main(int argc, char** argv) {
    const string data_dir = get_charts_data_dir();
    const int num_threads = 8;
    const int b = 16;
    const int G = 4;
    tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

    int only_n = 0;
    if (argc >= 3 && string(argv[1]) == "--append-n") {
        only_n = stoi(argv[2]);
    }

    // Correctness check at N = 512
    {
        vector<WeightType> base512(512 * 512);
        init_graph(base512, 512);
        auto d_ser = base512; floyd_serial(d_ser, 512);
        auto d_dag = base512; floyd_dag_coarsened_tbb(d_dag, 512, b, G);
        if (d_ser != d_dag) {
            cerr << "ERROR: Correctness mismatch at N=512!" << endl;
            return 1;
        }
        cout << "Correctness check PASSED at N=512." << endl;
    }

    // Warm-up
    {
        vector<WeightType> warm(256 * 256);
        init_graph(warm, 256);
        floyd_dag_coarsened_tbb(warm, 256, b, G);
    }

    ofstream csv(data_dir + "/dag_coarsened_b16.csv", only_n > 0 ? ios::app : ios::trunc);
    if (only_n == 0) {
        csv << "N,DAG_Coarse_G4_s\n";
    }

    vector<int> sizes = (only_n > 0) ? vector<int>{only_n} : vector<int>{256, 512, 1024, 2048, 4096, 8192};
    cout << "\n=== COARSENED DAG (threads=" << num_threads << ", b=" << b << ", G=" << G << ") ===" << endl;
    cout << left << setw(8) << "N" << setw(16) << "DAG_Coarse(s)" << endl;
    cout << string(24, '-') << endl;
    for (int n : sizes) {
        int reps = (n <= 512) ? 10 : (n == 1024 ? 5 : (n == 2048 ? 3 : (n == 4096 ? 2 : 1)));
        vector<WeightType> base(n * n);
        init_graph(base, n);
        double t = measure_avg_time(base, reps, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, G); });
        cout << left << setw(8) << n << fixed << setprecision(5) << setw(16) << t << endl;
        csv << n << "," << fixed << setprecision(5) << t << "\n";
    }

    cout << "\nSaved CSV results to " << data_dir << "/dag_coarsened_b16.csv" << endl;
    return 0;
}
