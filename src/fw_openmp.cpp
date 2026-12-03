#include "fw_openmp.hpp"
#include <atomic>
#include <omp.h>

namespace {

inline void update_block_omp(WeightType* __restrict__ C,
                             const WeightType* __restrict__ A,
                             const WeightType* __restrict__ B,
                             int b, int n) {
    for (int k = 0; k < b; ++k) {
        for (int i = 0; i < b; ++i) {
            WeightType aik = A[i * n + k];
            for (int j = 0; j < b; ++j) {
                WeightType sum = static_cast<WeightType>(aik + B[k * n + j]);
                if (sum < C[i * n + j]) {
                    C[i * n + j] = sum;
                }
            }
        }
    }
}

inline void run_phase3_tile_omp(WeightType* W_ptr, int n, int b, int k,
                                 int r_start, int r_end, int c_start, int c_end) {
    #pragma omp task firstprivate(W_ptr, n, b, k, r_start, r_end, c_start, c_end)
    {
        for (int i = r_start; i < r_end; ++i) {
            if (i == k) continue;
            const WeightType* Wik = &W_ptr[(i * b) * n + (k * b)];
            for (int j = c_start; j < c_end; ++j) {
                if (j == k) continue;
                WeightType* Wij = &W_ptr[(i * b) * n + (j * b)];
                const WeightType* Wkj = &W_ptr[(k * b) * n + (j * b)];
                update_block_omp(Wij, Wik, Wkj, b, n);
            }
        }
    }
}

} // namespace

void floyd_regular_omp(std::vector<WeightType>& dist, int n, int num_threads) {
    omp_set_num_threads(num_threads);
    for (int k = 0; k < n; ++k) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            WeightType dik = dist[i * n + k];
            for (int j = 0; j < n; ++j) {
                WeightType sum = static_cast<WeightType>(dik + dist[k * n + j]);
                if (sum < dist[i * n + j]) {
                    dist[i * n + j] = sum;
                }
            }
        }
    }
}

void floyd_blocked_omp(std::vector<WeightType>& W, int n, int b, int num_threads) {
    int B = n / b;
    omp_set_num_threads(num_threads);

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_omp(Wkk, Wkk, Wkk, b, n);

        #pragma omp parallel for schedule(static)
        for (int j = 0; j < B; ++j) {
            if (j != k) {
                WeightType* Wkj = &W[(k * b) * n + (j * b)];
                update_block_omp(Wkj, Wkk, Wkj, b, n);
            }
        }

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < B; ++i) {
            if (i != k) {
                WeightType* Wik = &W[(i * b) * n + (k * b)];
                update_block_omp(Wik, Wik, Wkk, b, n);
            }
        }

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < B; ++j) {
                if (i != k && j != k) {
                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                    WeightType* Wik = &W[(i * b) * n + (k * b)];
                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_omp(Wij, Wik, Wkj, b, n);
                }
            }
        }
    }
}

void floyd_dag_coarsened_omp(std::vector<WeightType>& W, int n, int b, int group_size, int num_threads) {
    int B = n / b;
    int G = group_size;
    int NG = (B + G - 1) / G;
    std::vector<std::atomic<int>> dep_count(NG * NG);
    WeightType* W_ptr = W.data();
    std::atomic<int>* dep_ptr = dep_count.data();
    omp_set_num_threads(num_threads);

    #pragma omp parallel
    {
        for (int k = 0; k < B; ++k) {
            #pragma omp single
            {
                WeightType* Wkk = &W_ptr[(k * b) * n + (k * b)];
                update_block_omp(Wkk, Wkk, Wkk, b, n);

                for (int idx = 0; idx < NG * NG; ++idx) {
                    dep_ptr[idx].store(2, std::memory_order_relaxed);
                }

                for (int g = 0; g < NG; ++g) {
                    int start = g * G;
                    int end = (start + G < B) ? (start + G) : B;

                    #pragma omp task firstprivate(g, start, end, W_ptr, Wkk, dep_ptr, n, b, B, G, NG, k)
                    {
                        for (int j = start; j < end; ++j) {
                            if (j == k) continue;
                            WeightType* Wkj = &W_ptr[(k * b) * n + (j * b)];
                            update_block_omp(Wkj, Wkk, Wkj, b, n);
                        }
                        for (int gr = 0; gr < NG; ++gr) {
                            if (dep_ptr[gr * NG + g].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                int r_start = gr * G;
                                int r_end = (r_start + G < B) ? (r_start + G) : B;
                                run_phase3_tile_omp(W_ptr, n, b, k, r_start, r_end, start, end);
                            }
                        }
                    }

                    #pragma omp task firstprivate(g, start, end, W_ptr, Wkk, dep_ptr, n, b, B, G, NG, k)
                    {
                        for (int i = start; i < end; ++i) {
                            if (i == k) continue;
                            WeightType* Wik = &W_ptr[(i * b) * n + (k * b)];
                            update_block_omp(Wik, Wik, Wkk, b, n);
                        }
                        for (int gc = 0; gc < NG; ++gc) {
                            if (dep_ptr[g * NG + gc].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                int c_start = gc * G;
                                int c_end = (c_start + G < B) ? (c_start + G) : B;
                                run_phase3_tile_omp(W_ptr, n, b, k, start, end, c_start, c_end);
                            }
                        }
                    }
                }
                #pragma omp taskwait
            }
        }
    }
}
