#include "common.hpp"
#include "fw_serial.hpp"
#include "fw_openmp.hpp"
#include "fw_tbb.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <tbb/global_control.h>
#include <vector>

using namespace std;

int main(int argc, char** argv) {
    const string data_dir = get_charts_data_dir();
    vector<int> sizes = {256, 512, 1024, 2048, 4096, 8192};
    int num_threads = 8;
    int b = 16;

    int only_n = 0;
    if (argc >= 3 && string(argv[1]) == "--append-n") {
        only_n = stoi(argv[2]);
    }

    double t_cpu_2048 = 0.0, t_cpu_4096 = 0.0;

    // Warm-up TBB & OpenMP thread pools
    {
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);
        vector<WeightType> warm(128 * 128);
        init_graph(warm, 128);
        auto d1 = warm; floyd_blocked_tbb(d1, 128, b);
        auto d2 = warm; floyd_blocked_omp(d2, 128, b, num_threads);
    }

    // 1. Table II & Figure 3
    {
        ofstream csv(data_dir + "/table2_exec_time.csv", only_n > 0 ? ios::app : ios::trunc);
        if (only_n == 0) {
            csv << "N,t_cpu,TBB_reg,TBB_blk,OMP_reg,OMP_blk\n";
        }
        vector<int> run_sizes = (only_n > 0) ? vector<int>{only_n} : sizes;

        cout << "=== TABLE II & FIGURE 3: Execution Time vs N (threads=" << num_threads << ", b=" << b << ") ===" << endl;
        cout << left << setw(8) << "N"
             << setw(12) << "t_cpu(s)"
             << setw(14) << "TBB_reg(s)"
             << setw(14) << "TBB_blk(s)"
             << setw(14) << "OMP_reg(s)"
             << setw(14) << "OMP_blk(s)" << endl;
        cout << string(76, '-') << endl;

        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);
        for (int n : run_sizes) {
            int reps = (n <= 512) ? 10 : (n == 1024 ? 5 : (n == 2048 ? 3 : 1));
            vector<WeightType> base_dist(n * n);
            init_graph(base_dist, n);

            double t_cpu = measure_avg_time(base_dist, reps, [&](vector<WeightType>& d) { floyd_serial(d, n); });
            if (n == 2048) t_cpu_2048 = t_cpu;
            if (n == 4096) t_cpu_4096 = t_cpu;

            double t_tbb_reg = measure_avg_time(base_dist, reps, [&](vector<WeightType>& d) { floyd_regular_tbb(d, n); });
            double t_tbb_blk = measure_avg_time(base_dist, reps, [&](vector<WeightType>& d) { floyd_blocked_tbb(d, n, b); });
            double t_omp_reg = measure_avg_time(base_dist, reps, [&](vector<WeightType>& d) { floyd_regular_omp(d, n, num_threads); });
            double t_omp_blk = measure_avg_time(base_dist, reps, [&](vector<WeightType>& d) { floyd_blocked_omp(d, n, b, num_threads); });

            cout << left << setw(8) << n
                 << fixed << setprecision(5)
                 << setw(12) << t_cpu
                 << setw(14) << t_tbb_reg
                 << setw(14) << t_tbb_blk
                 << setw(14) << t_omp_reg
                 << setw(14) << t_omp_blk << endl;

            csv << n << "," << fixed << setprecision(5)
                << t_cpu << "," << t_tbb_reg << "," << t_tbb_blk << ","
                << t_omp_reg << "," << t_omp_blk << "\n";
        }
    }
    if (only_n > 0) return 0;

    // 2. Thread scaling (1..16)
    {
        ofstream csv(data_dir + "/thread_scaling.csv");
        csv << "Threads,TBB_reg_s,Spd_reg,TBB_blk_s,Spd_blk\n";

        int n_fig4 = 2048;
        vector<WeightType> base_dist(n_fig4 * n_fig4);
        init_graph(base_dist, n_fig4);

        cout << "\n=== FIGURE 4: Thread Scaling (N=" << n_fig4 << ", b=" << b << ") ===" << endl;
        cout << left << setw(10) << "Threads"
             << setw(14) << "TBB_reg(s)"
             << setw(14) << "Spd_reg"
             << setw(14) << "TBB_blk(s)"
             << setw(14) << "Spd_blk" << endl;
        cout << string(66, '-') << endl;

        double t1_reg = 0.0, t1_blk = 0.0;
        for (int th : {1, 2, 4, 6, 8, 10, 12, 14, 16}) {
            tbb::global_control gc(tbb::global_control::max_allowed_parallelism, th);
            int reps = (th == 1) ? 1 : 2;
            double t_reg = measure_avg_time(base_dist, reps, [&](vector<WeightType>& d) { floyd_regular_tbb(d, n_fig4); });
            double t_blk = measure_avg_time(base_dist, reps, [&](vector<WeightType>& d) { floyd_blocked_tbb(d, n_fig4, b); });

            if (th == 1) {
                t1_reg = t_reg;
                t1_blk = t_blk;
            }
            double spd_reg = t1_reg / t_reg;
            double spd_blk = t1_blk / t_blk;

            cout << left << setw(10) << th
                 << fixed << setprecision(5)
                 << setw(14) << t_reg
                 << setw(14) << spd_reg
                 << setw(14) << t_blk
                 << setw(14) << spd_blk << endl;

            csv << th << "," << fixed << setprecision(5)
                << t_reg << "," << spd_reg << "," << t_blk << "," << spd_blk << "\n";
        }
    }

    // 3. Optimal block size (8 threads and 16 threads, b = 16..1024)
    {
        vector<int> block_sizes = {16, 32, 64, 128, 256, 512, 1024};
        vector<WeightType> base_2048(2048 * 2048), base_4096(4096 * 4096);
        init_graph(base_2048, 2048);
        init_graph(base_4096, 4096);

        for (int th : {8, 16}) {
            ofstream csv(data_dir + (th == 8 ? "/block_size_8t.csv" : "/block_size_16t.csv"));
            csv << "BlockSize,T2048_s,Spd2048,T4096_s,Spd4096\n";

            tbb::global_control gc(tbb::global_control::max_allowed_parallelism, th);
            cout << "\n=== BLOCK SIZE SWEEP (threads=" << th << ") ===" << endl;
            cout << left << setw(10) << "BlockSize"
                 << setw(14) << "T2048(s)"
                 << setw(14) << "Spd2048"
                 << setw(14) << "T4096(s)"
                 << setw(14) << "Spd4096" << endl;
            cout << string(66, '-') << endl;

            for (int bs : block_sizes) {
                double t2048 = measure_avg_time(base_2048, 3, [&](vector<WeightType>& d) { floyd_blocked_tbb(d, 2048, bs); });
                double t4096 = measure_avg_time(base_4096, 2, [&](vector<WeightType>& d) { floyd_blocked_tbb(d, 4096, bs); });
                double s2048 = t_cpu_2048 / t2048;
                double s4096 = t_cpu_4096 / t4096;

                cout << left << setw(10) << bs
                     << fixed << setprecision(5)
                     << setw(14) << t2048
                     << setw(14) << s2048
                     << setw(14) << t4096
                     << setw(14) << s4096 << endl;

                csv << bs << "," << fixed << setprecision(5)
                    << t2048 << "," << s2048 << "," << t4096 << "," << s4096 << "\n";
            }
        }
    }

    cout << "\nSaved CSV results to " << data_dir << endl;
    return 0;
}
