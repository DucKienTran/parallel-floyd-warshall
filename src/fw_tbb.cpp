#include "fw_tbb.hpp"
#include <tbb/parallel_for.h>

namespace {

inline void update_block_tbb(WeightType* __restrict__ C,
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

void floyd_regular_tbb(std::vector<WeightType>& dist, int n) {
    for (int k = 0; k < n; ++k) {
        tbb::parallel_for(size_t(0), size_t(n), size_t(1), [&](size_t i) {
            WeightType dik = dist[i * n + k];
            for (int j = 0; j < n; ++j) {
                WeightType sum = static_cast<WeightType>(dik + dist[k * n + j]);
                if (sum < dist[i * n + j]) {
                    dist[i * n + j] = sum;
                }
            }
        });
    }
}

void floyd_blocked_tbb(std::vector<WeightType>& W, int n, int b) {
    int B = n / b;
    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_tbb(Wkk, Wkk, Wkk, b, n);

        tbb::parallel_for(0, B, [&](int j) {
            if (j != k) {
                WeightType* Wkj = &W[(k * b) * n + (j * b)];
                update_block_tbb(Wkj, Wkk, Wkj, b, n);
            }
        });

        tbb::parallel_for(0, B, [&](int i) {
            if (i != k) {
                WeightType* Wik = &W[(i * b) * n + (k * b)];
                update_block_tbb(Wik, Wik, Wkk, b, n);
            }
        });

        tbb::parallel_for(0, B, [&](int i) {
            for (int j = 0; j < B; ++j) {
                if (i != k && j != k) {
                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                    WeightType* Wik = &W[(i * b) * n + (k * b)];
                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_tbb(Wij, Wik, Wkj, b, n);
                }
            }
        });
    }
}
