#include "fw_openmp.hpp"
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
