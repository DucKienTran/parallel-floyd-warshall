#include "common.hpp"
#include "fw_serial.hpp"
#include "fw_openmp.hpp"
#include "fw_tbb.hpp"
#include "fw_tbb_dag.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>
#include <vector>

using namespace std;

// Sequential Floyd-Warshall with a time cap (in seconds).
// Returns elapsed seconds if completed, or -1.0 if capped out.
static double floyd_serial_capped(vector<WeightType>& dist, int n, double cap_sec) {
    auto t0 = chrono::high_resolution_clock::now();
    for (int k = 0; k < n; ++k) {
        const WeightType* __restrict row_k = &dist[k * n];
        for (int i = 0; i < n; ++i) {
            const WeightType d_ik = dist[i * n + k];
            if (d_ik == INF) continue;
            WeightType* __restrict row_i = &dist[i * n];
            for (int j = 0; j < n; ++j) {
                const WeightType d_kj = row_k[j];
                if (d_kj != INF) {
                    const WeightType sum = d_ik + d_kj;
                    if (sum < row_i[j]) row_i[j] = sum;
                }
            }
        }
        if ((k & 31) == 31) {
            double elapsed = chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
            if (elapsed >= cap_sec) {
                return -1.0;
            }
        }
    }
    return chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
}

inline void update_block_inline(WeightType* __restrict__ C,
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

// 1. Merged 2-Phase TBB: W_kk -> parallel_for(row k + col k) -> parallel_for(Phase 3 row-sweep)
static void floyd_merged_2phase_tbb(vector<WeightType>& W, int n, int b) {
    int B = n / b;
    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_inline(Wkk, Wkk, Wkk, b, n);

        tbb::parallel_for(0, 2 * B, [&](int idx) {
            if (idx < B) {
                int j = idx;
                if (j != k) {
                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_inline(Wkj, Wkk, Wkj, b, n);
                }
            } else {
                int i = idx - B;
                if (i != k) {
                    WeightType* Wik = &W[(i * b) * n + (k * b)];
                    update_block_inline(Wik, Wik, Wkk, b, n);
                }
            }
        });

        tbb::parallel_for(0, B, [&](int i) {
            if (i == k) return;
            WeightType* Wik = &W[(i * b) * n + (k * b)];
            for (int j = 0; j < B; ++j) {
                if (j != k) {
                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_inline(Wij, Wik, Wkj, b, n);
                }
            }
        });
    }
}

// 2. Row-Pipelined 2-Phase TBB:
//    - Run row k (W_kj) and col k (W_ik) concurrently via parallel_invoke.
//    - As soon as row k finishes (rem_row_k == 0), any thread finishing W_ik
//      immediately sweeps its entire row W_{i,*} without waiting for other cols.
//    - Remaining rows whose W_ik finished before row k are swept in parallel_for.
static void floyd_row_pipelined_2phase_tbb(vector<WeightType>& W, int n, int b) {
    int B = n / b;
    vector<uint8_t> row_swept(B, 0);

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_inline(Wkk, Wkk, Wkk, b, n);

        std::atomic<int> rem_row_k(B - 1);
        std::fill(row_swept.begin(), row_swept.end(), 0);
        row_swept[k] = 1;

        auto sweep_row = [&](int i) {
            WeightType* Wik = &W[(i * b) * n + (k * b)];
            for (int j = 0; j < B; ++j) {
                if (j != k) {
                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_inline(Wij, Wik, Wkj, b, n);
                }
            }
        };

        tbb::parallel_invoke(
            [&]() {
                tbb::parallel_for(0, B, [&](int j) {
                    if (j != k) {
                        WeightType* Wkj = &W[(k * b) * n + (j * b)];
                        update_block_inline(Wkj, Wkk, Wkj, b, n);
                        rem_row_k.fetch_sub(1, std::memory_order_release);
                    }
                });
            },
            [&]() {
                tbb::parallel_for(0, B, [&](int i) {
                    if (i != k) {
                        WeightType* Wik = &W[(i * b) * n + (k * b)];
                        update_block_inline(Wik, Wik, Wkk, b, n);
                        if (rem_row_k.load(std::memory_order_acquire) == 0) {
                            row_swept[i] = 1;
                            sweep_row(i);
                        }
                    }
                });
            }
        );

        tbb::parallel_for(0, B, [&](int i) {
            if (!row_swept[i]) {
                sweep_row(i);
            }
        });
    }
}

// Convert Row-Major (n x n) -> Block-Major (B x B blocks of b x b) in parallel
static void to_block_major(const vector<WeightType>& src, vector<WeightType>& dst, int n, int b) {
    int B = n / b;
    int b2 = b * b;
    tbb::parallel_for(0, B, [&](int bi) {
        for (int bj = 0; bj < B; ++bj) {
            WeightType* block_dst = &dst[(static_cast<size_t>(bi) * B + bj) * b2];
            for (int li = 0; li < b; ++li) {
                const WeightType* row_src = &src[(static_cast<size_t>(bi) * b + li) * n + (bj * b)];
                for (int lj = 0; lj < b; ++lj) {
                    block_dst[li * b + lj] = row_src[lj];
                }
            }
        }
    });
}

// Convert Block-Major -> Row-Major in parallel
static void from_block_major(const vector<WeightType>& src, vector<WeightType>& dst, int n, int b) {
    int B = n / b;
    int b2 = b * b;
    tbb::parallel_for(0, B, [&](int bi) {
        for (int bj = 0; bj < B; ++bj) {
            const WeightType* block_src = &src[(static_cast<size_t>(bi) * B + bj) * b2];
            for (int li = 0; li < b; ++li) {
                WeightType* row_dst = &dst[(static_cast<size_t>(bi) * b + li) * n + (bj * b)];
                for (int lj = 0; lj < b; ++lj) {
                    row_dst[lj] = block_src[li * b + lj];
                }
            }
        }
    });
}

// Kernel A: i -> j -> k with transposed B_T + register accumulation + INF skip (stride = b)
static inline void update_block_bm_transpose(WeightType* __restrict__ C,
                                             const WeightType* __restrict__ A,
                                             const WeightType* __restrict__ B,
                                             int b) {
    WeightType B_T[32 * 32];
    for (int k = 0; k < b; ++k) {
        for (int j = 0; j < b; ++j) {
            B_T[j * b + k] = B[k * b + j];
        }
    }
    for (int i = 0; i < b; ++i) {
        const WeightType* __restrict__ a_row = &A[i * b];
        WeightType* __restrict__ c_row = &C[i * b];
        for (int j = 0; j < b; ++j) {
            const WeightType* __restrict__ bt_row = &B_T[j * b];
            WeightType best = c_row[j];
            for (int k = 0; k < b; ++k) {
                WeightType aik = a_row[k];
                if (aik >= INF) continue;
                WeightType bkj = bt_row[k];
                if (bkj >= INF) continue;
                WeightType sum = static_cast<WeightType>(aik + bkj);
                if (sum < best) best = sum;
            }
            c_row[j] = best;
        }
    }
}

// Kernel B: k -> i -> j with INF skip outside j-loop (contiguous j for SIMD auto-vectorization)
static inline void update_block_bm_vec(WeightType* __restrict__ C,
                                       const WeightType* __restrict__ A,
                                       const WeightType* __restrict__ B,
                                       int b) {
    for (int k = 0; k < b; ++k) {
        const WeightType* __restrict__ b_row = &B[k * b];
        for (int i = 0; i < b; ++i) {
            WeightType aik = A[i * b + k];
            if (aik >= INF) continue;
            WeightType* __restrict__ c_row = &C[i * b];
            for (int j = 0; j < b; ++j) {
                WeightType sum = static_cast<WeightType>(aik + b_row[j]);
                if (sum < c_row[j]) c_row[j] = sum;
            }
        }
    }
}

template <bool UseTranspose>
static double floyd_block_major_2phase_capped(vector<WeightType>& W_row, int n, int b, double cap_sec) {
    auto t0 = chrono::high_resolution_clock::now();
    int B = n / b;
    int b2 = b * b;
    vector<WeightType> W(static_cast<size_t>(B) * B * b2);
    to_block_major(W_row, W, n, b);

    vector<uint8_t> row_swept(B, 0);

    auto run_kernel = [&](WeightType* C, const WeightType* A, const WeightType* Bptr) {
        if constexpr (UseTranspose) {
            update_block_bm_transpose(C, A, Bptr, b);
        } else {
            update_block_bm_vec(C, A, Bptr, b);
        }
    };

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(static_cast<size_t>(k) * B + k) * b2];
        // Diagonal block must run k -> i -> j (in-place dependency on Wkk)
        update_block_bm_vec(Wkk, Wkk, Wkk, b);

        std::atomic<int> rem_row_k(B - 1);
        std::fill(row_swept.begin(), row_swept.end(), 0);
        row_swept[k] = 1;

        auto sweep_row = [&](int i) {
            const WeightType* Wik = &W[(static_cast<size_t>(i) * B + k) * b2];
            for (int j = 0; j < B; ++j) {
                if (j != k) {
                    WeightType* Wij = &W[(static_cast<size_t>(i) * B + j) * b2];
                    const WeightType* Wkj = &W[(static_cast<size_t>(k) * B + j) * b2];
                    run_kernel(Wij, Wik, Wkj);
                }
            }
        };

        tbb::parallel_invoke(
            [&]() {
                tbb::parallel_for(0, B, [&](int j) {
                    if (j != k) {
                        WeightType* Wkj = &W[(static_cast<size_t>(k) * B + j) * b2];
                        update_block_bm_vec(Wkj, Wkk, Wkj, b);
                        rem_row_k.fetch_sub(1, std::memory_order_release);
                    }
                });
            },
            [&]() {
                tbb::parallel_for(0, B, [&](int i) {
                    if (i != k) {
                        WeightType* Wik = &W[(static_cast<size_t>(i) * B + k) * b2];
                        update_block_bm_vec(Wik, Wik, Wkk, b);
                        if (rem_row_k.load(std::memory_order_acquire) == 0) {
                            row_swept[i] = 1;
                            sweep_row(i);
                        }
                    }
                });
            }
        );

        tbb::parallel_for(0, B, [&](int i) {
            if (!row_swept[i]) {
                sweep_row(i);
            }
        });

        if ((k & 7) == 7) {
            double elapsed = chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
            if (elapsed >= cap_sec) return -1.0;
        }
    }

    from_block_major(W, W_row, n, b);
    return chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
}

// Pure C++ 4-row Register Blocking (no intrinsics) on Block-Major Layout (stride = b)
static inline void update_block_bm_reg4(WeightType* __restrict__ C,
                                        const WeightType* __restrict__ A,
                                        const WeightType* __restrict__ B,
                                        int b) {
    for (int k = 0; k < b; ++k) {
        const WeightType* __restrict__ b_row = &B[k * b];
        for (int i = 0; i < b; i += 4) {
            const WeightType a0 = A[(i + 0) * b + k];
            const WeightType a1 = A[(i + 1) * b + k];
            const WeightType a2 = A[(i + 2) * b + k];
            const WeightType a3 = A[(i + 3) * b + k];
            WeightType* __restrict__ c0 = &C[(i + 0) * b];
            WeightType* __restrict__ c1 = &C[(i + 1) * b];
            WeightType* __restrict__ c2 = &C[(i + 2) * b];
            WeightType* __restrict__ c3 = &C[(i + 3) * b];
            for (int j = 0; j < b; ++j) {
                const WeightType bkj = b_row[j];
                const WeightType s0 = static_cast<WeightType>(a0 + bkj);
                const WeightType s1 = static_cast<WeightType>(a1 + bkj);
                const WeightType s2 = static_cast<WeightType>(a2 + bkj);
                const WeightType s3 = static_cast<WeightType>(a3 + bkj);
                if (s0 < c0[j]) c0[j] = s0;
                if (s1 < c1[j]) c1[j] = s1;
                if (s2 < c2[j]) c2[j] = s2;
                if (s3 < c3[j]) c3[j] = s3;
            }
        }
    }
}

// Pure C++ 4-row Register Blocking on standard Row-Major Layout (stride = n)
static inline void update_block_rm_reg4(WeightType* __restrict__ C,
                                        const WeightType* __restrict__ A,
                                        const WeightType* __restrict__ B,
                                        int b, int n) {
    for (int k = 0; k < b; ++k) {
        const WeightType* __restrict__ b_row = &B[k * n];
        for (int i = 0; i < b; i += 4) {
            const WeightType a0 = A[(i + 0) * n + k];
            const WeightType a1 = A[(i + 1) * n + k];
            const WeightType a2 = A[(i + 2) * n + k];
            const WeightType a3 = A[(i + 3) * n + k];
            WeightType* __restrict__ c0 = &C[(i + 0) * n];
            WeightType* __restrict__ c1 = &C[(i + 1) * n];
            WeightType* __restrict__ c2 = &C[(i + 2) * n];
            WeightType* __restrict__ c3 = &C[(i + 3) * n];
            for (int j = 0; j < b; ++j) {
                const WeightType bkj = b_row[j];
                const WeightType s0 = static_cast<WeightType>(a0 + bkj);
                const WeightType s1 = static_cast<WeightType>(a1 + bkj);
                const WeightType s2 = static_cast<WeightType>(a2 + bkj);
                const WeightType s3 = static_cast<WeightType>(a3 + bkj);
                if (s0 < c0[j]) c0[j] = s0;
                if (s1 < c1[j]) c1[j] = s1;
                if (s2 < c2[j]) c2[j] = s2;
                if (s3 < c3[j]) c3[j] = s3;
            }
        }
    }
}

static double floyd_bm_reg4_2phase_capped(vector<WeightType>& W_row, int n, int b, double cap_sec) {
    auto t0 = chrono::high_resolution_clock::now();
    int B = n / b;
    int b2 = b * b;
    vector<WeightType> W(static_cast<size_t>(B) * B * b2);
    to_block_major(W_row, W, n, b);
    vector<uint8_t> row_swept(B, 0);

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(static_cast<size_t>(k) * B + k) * b2];
        update_block_bm_vec(Wkk, Wkk, Wkk, b);

        std::atomic<int> rem_row_k(B - 1);
        std::fill(row_swept.begin(), row_swept.end(), 0);
        row_swept[k] = 1;

        auto sweep_row = [&](int i) {
            const WeightType* Wik = &W[(static_cast<size_t>(i) * B + k) * b2];
            for (int j = 0; j < B; ++j) {
                if (j != k) {
                    WeightType* Wij = &W[(static_cast<size_t>(i) * B + j) * b2];
                    const WeightType* Wkj = &W[(static_cast<size_t>(k) * B + j) * b2];
                    update_block_bm_reg4(Wij, Wik, Wkj, b);
                }
            }
        };

        tbb::parallel_invoke(
            [&]() {
                tbb::parallel_for(0, B, [&](int j) {
                    if (j != k) {
                        WeightType* Wkj = &W[(static_cast<size_t>(k) * B + j) * b2];
                        update_block_bm_reg4(Wkj, Wkk, Wkj, b);
                        rem_row_k.fetch_sub(1, std::memory_order_release);
                    }
                });
            },
            [&]() {
                tbb::parallel_for(0, B, [&](int i) {
                    if (i != k) {
                        WeightType* Wik = &W[(static_cast<size_t>(i) * B + k) * b2];
                        update_block_bm_reg4(Wik, Wik, Wkk, b);
                        if (rem_row_k.load(std::memory_order_acquire) == 0) {
                            row_swept[i] = 1;
                            sweep_row(i);
                        }
                    }
                });
            }
        );

        tbb::parallel_for(0, B, [&](int i) {
            if (!row_swept[i]) sweep_row(i);
        });

        if ((k & 7) == 7) {
            double elapsed = chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
            if (elapsed >= cap_sec) return -1.0;
        }
    }
    from_block_major(W, W_row, n, b);
    return chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
}

static double floyd_rm_reg4_2phase_capped(vector<WeightType>& W, int n, int b, double cap_sec) {
    auto t0 = chrono::high_resolution_clock::now();
    int B = n / b;
    vector<uint8_t> row_swept(B, 0);

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_inline(Wkk, Wkk, Wkk, b, n);

        std::atomic<int> rem_row_k(B - 1);
        std::fill(row_swept.begin(), row_swept.end(), 0);
        row_swept[k] = 1;

        auto sweep_row = [&](int i) {
            const WeightType* Wik = &W[(i * b) * n + (k * b)];
            for (int j = 0; j < B; ++j) {
                if (j != k) {
                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                    const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_rm_reg4(Wij, Wik, Wkj, b, n);
                }
            }
        };

        tbb::parallel_invoke(
            [&]() {
                tbb::parallel_for(0, B, [&](int j) {
                    if (j != k) {
                        WeightType* Wkj = &W[(k * b) * n + (j * b)];
                        update_block_rm_reg4(Wkj, Wkk, Wkj, b, n);
                        rem_row_k.fetch_sub(1, std::memory_order_release);
                    }
                });
            },
            [&]() {
                tbb::parallel_for(0, B, [&](int i) {
                    if (i != k) {
                        WeightType* Wik = &W[(i * b) * n + (k * b)];
                        update_block_rm_reg4(Wik, Wik, Wkk, b, n);
                        if (rem_row_k.load(std::memory_order_acquire) == 0) {
                            row_swept[i] = 1;
                            sweep_row(i);
                        }
                    }
                });
            }
        );

        tbb::parallel_for(0, B, [&](int i) {
            if (!row_swept[i]) sweep_row(i);
        });

        if ((k & 7) == 7) {
            double elapsed = chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
            if (elapsed >= cap_sec) return -1.0;
        }
    }
    return chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
}

// Idea 1 (& Idea 2 with b=64, 128): True 2-Phase Blocked FW (only 2 parallel_for per step)
static void floyd_true_2phase_tbb(vector<WeightType>& W, int n, int b) {
    int B = n / b;
    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_inline(Wkk, Wkk, Wkk, b, n);

        // Phase 2a: Row k (W_kj)
        tbb::parallel_for(0, B, [&](int j) {
            if (j != k) {
                WeightType* Wkj = &W[(k * b) * n + (j * b)];
                update_block_inline(Wkj, Wkk, Wkj, b, n);
            }
        });

        // Phase 2b + Phase 3 merged: compute W_ik then immediately sweep row W_{i,*}
        tbb::parallel_for(0, B, [&](int i) {
            if (i == k) return;
            WeightType* Wik = &W[(i * b) * n + (k * b)];
            update_block_inline(Wik, Wik, Wkk, b, n);
            for (int j = 0; j < B; ++j) {
                if (j != k) {
                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                    const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_inline(Wij, Wik, Wkj, b, n);
                }
            }
        });
    }
}

// Idea 3: True 2-Phase with cyclic row order (k+1 first -> keeps next pivot row warm in cache)
static void floyd_lookahead_2phase_tbb(vector<WeightType>& W, int n, int b) {
    int B = n / b;
    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_inline(Wkk, Wkk, Wkk, b, n);

        tbb::parallel_for(0, B, [&](int j) {
            if (j != k) {
                WeightType* Wkj = &W[(k * b) * n + (j * b)];
                update_block_inline(Wkj, Wkk, Wkj, b, n);
            }
        });

        tbb::parallel_for(0, B - 1, [&](int offset) {
            int i = (k + 1 + offset) % B;
            WeightType* Wik = &W[(i * b) * n + (k * b)];
            update_block_inline(Wik, Wik, Wkk, b, n);
            for (int j = 0; j < B; ++j) {
                if (j != k) {
                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                    const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_inline(Wij, Wik, Wkj, b, n);
                }
            }
        });
    }
}

// Idea 4: True 2-Phase + Block-Level Sparsity Skip (skip entire b x b block if all INF)
static inline bool block_has_finite(const WeightType* blk, int b, int n) {
    for (int i = 0; i < b; ++i) {
        const WeightType* row = &blk[i * n];
        for (int j = 0; j < b; ++j) {
            if (row[j] < INF) return true;
        }
    }
    return false;
}

static void floyd_sparsity_2phase_tbb(vector<WeightType>& W, int n, int b) {
    int B = n / b;
    vector<uint8_t> col_active(B, 0);
    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_inline(Wkk, Wkk, Wkk, b, n);

        tbb::parallel_for(0, B, [&](int j) {
            if (j != k) {
                WeightType* Wkj = &W[(k * b) * n + (j * b)];
                update_block_inline(Wkj, Wkk, Wkj, b, n);
                col_active[j] = block_has_finite(Wkj, b, n) ? 1 : 0;
            }
        });

        tbb::parallel_for(0, B, [&](int i) {
            if (i == k) return;
            WeightType* Wik = &W[(i * b) * n + (k * b)];
            update_block_inline(Wik, Wik, Wkk, b, n);
            if (!block_has_finite(Wik, b, n)) return;
            for (int j = 0; j < B; ++j) {
                if (j != k && col_active[j]) {
                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                    const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_inline(Wij, Wik, Wkj, b, n);
                }
            }
        });
    }
}

// Block-Major 3-Phase Blocked FW (fair comparison at b=64, 128)
static void floyd_bm_3phase_tbb(vector<WeightType>& W_row, int n, int b) {
    int B = n / b;
    int b2 = b * b;
    vector<WeightType> W(static_cast<size_t>(B) * B * b2);
    to_block_major(W_row, W, n, b);

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(static_cast<size_t>(k) * B + k) * b2];
        update_block_bm_vec(Wkk, Wkk, Wkk, b);

        tbb::parallel_for(0, B, [&](int j) {
            if (j != k) {
                WeightType* Wkj = &W[(static_cast<size_t>(k) * B + j) * b2];
                update_block_bm_vec(Wkj, Wkk, Wkj, b);
            }
        });

        tbb::parallel_for(0, B, [&](int i) {
            if (i != k) {
                WeightType* Wik = &W[(static_cast<size_t>(i) * B + k) * b2];
                update_block_bm_vec(Wik, Wik, Wkk, b);
            }
        });

        tbb::parallel_for(0, B, [&](int i) {
            if (i == k) return;
            const WeightType* Wik = &W[(static_cast<size_t>(i) * B + k) * b2];
            for (int j = 0; j < B; ++j) {
                if (j != k) {
                    WeightType* Wij = &W[(static_cast<size_t>(i) * B + j) * b2];
                    const WeightType* Wkj = &W[(static_cast<size_t>(k) * B + j) * b2];
                    update_block_bm_vec(Wij, Wik, Wkj, b);
                }
            }
        });
    }
    from_block_major(W, W_row, n, b);
}

// Block-Major True 2-Phase Blocked FW (only 2 parallel_for per step)
static void floyd_bm_true_2phase_tbb(vector<WeightType>& W_row, int n, int b) {
    int B = n / b;
    int b2 = b * b;
    vector<WeightType> W(static_cast<size_t>(B) * B * b2);
    to_block_major(W_row, W, n, b);

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(static_cast<size_t>(k) * B + k) * b2];
        update_block_bm_vec(Wkk, Wkk, Wkk, b);

        tbb::parallel_for(0, B, [&](int j) {
            if (j != k) {
                WeightType* Wkj = &W[(static_cast<size_t>(k) * B + j) * b2];
                update_block_bm_vec(Wkj, Wkk, Wkj, b);
            }
        });

        tbb::parallel_for(0, B, [&](int i) {
            if (i == k) return;
            WeightType* Wik = &W[(static_cast<size_t>(i) * B + k) * b2];
            update_block_bm_vec(Wik, Wik, Wkk, b);
            for (int j = 0; j < B; ++j) {
                if (j != k) {
                    WeightType* Wij = &W[(static_cast<size_t>(i) * B + j) * b2];
                    const WeightType* Wkj = &W[(static_cast<size_t>(k) * B + j) * b2];
                    update_block_bm_vec(Wij, Wik, Wkj, b);
                }
            }
        });
    }
    from_block_major(W, W_row, n, b);
}

// Idea 1: Morton / Z-order (2x2 hierarchical contiguous blocks) + 2x2 Cluster 2-Phase
static inline uint32_t morton2D(uint32_t x, uint32_t y) {
    auto part1by1 = [](uint32_t n) -> uint32_t {
        n &= 0x0000ffffu;
        n = (n ^ (n << 8)) & 0x00ff00ffu;
        n = (n ^ (n << 4)) & 0x0f0f0f0fu;
        n = (n ^ (n << 2)) & 0x33333333u;
        n = (n ^ (n << 1)) & 0x55555555u;
        return n;
    };
    return (part1by1(y) << 1) | part1by1(x);
}

static void floyd_zorder_2x2_tbb(vector<WeightType>& W_row, int n, int b) {
    int B = n / b;
    int B_pad = 1;
    while (B_pad < B) B_pad <<= 1;
    int b2 = b * b;

    vector<WeightType> W(static_cast<size_t>(B_pad) * B_pad * b2, INF);
    tbb::parallel_for(0, B, [&](int bi) {
        for (int bj = 0; bj < B; ++bj) {
            WeightType* dst = &W[static_cast<size_t>(morton2D(bi, bj)) * b2];
            for (int li = 0; li < b; ++li) {
                const WeightType* src = &W_row[(static_cast<size_t>(bi) * b + li) * n + (bj * b)];
                for (int lj = 0; lj < b; ++lj) dst[li * b + lj] = src[lj];
            }
        }
    });

    const int G = 2;
    int NG = (B + G - 1) / G;
    vector<std::atomic<int>> dep_count(NG * NG);

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[static_cast<size_t>(morton2D(k, k)) * b2];
        update_block_bm_vec(Wkk, Wkk, Wkk, b);

        for (int idx = 0; idx < NG * NG; ++idx) dep_count[idx].store(2, std::memory_order_relaxed);

        tbb::task_group tg;
        for (int g = 0; g < NG; ++g) {
            int start = g * G;
            int end = (start + G < B) ? (start + G) : B;

            tg.run([&, g, start, end]() {
                for (int j = start; j < end; ++j) {
                    if (j == k) continue;
                    WeightType* Wkj = &W[static_cast<size_t>(morton2D(k, j)) * b2];
                    update_block_bm_vec(Wkj, Wkk, Wkj, b);
                }
                for (int gr = 0; gr < NG; ++gr) {
                    if (dep_count[gr * NG + g].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        int r_start = gr * G;
                        int r_end = (r_start + G < B) ? (r_start + G) : B;
                        tg.run([&, r_start, r_end, start, end]() {
                            for (int i = r_start; i < r_end; ++i) {
                                if (i == k) continue;
                                const WeightType* Wik = &W[static_cast<size_t>(morton2D(i, k)) * b2];
                                for (int j = start; j < end; ++j) {
                                    if (j == k) continue;
                                    WeightType* Wij = &W[static_cast<size_t>(morton2D(i, j)) * b2];
                                    const WeightType* Wkj = &W[static_cast<size_t>(morton2D(k, j)) * b2];
                                    update_block_bm_vec(Wij, Wik, Wkj, b);
                                }
                            }
                        });
                    }
                }
            });

            tg.run([&, g, start, end]() {
                for (int i = start; i < end; ++i) {
                    if (i == k) continue;
                    WeightType* Wik = &W[static_cast<size_t>(morton2D(i, k)) * b2];
                    update_block_bm_vec(Wik, Wik, Wkk, b);
                }
                for (int gc = 0; gc < NG; ++gc) {
                    if (dep_count[g * NG + gc].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        int c_start = gc * G;
                        int c_end = (c_start + G < B) ? (c_start + G) : B;
                        tg.run([&, start, end, c_start, c_end]() {
                            for (int i = start; i < end; ++i) {
                                if (i == k) continue;
                                const WeightType* Wik = &W[static_cast<size_t>(morton2D(i, k)) * b2];
                                for (int j = c_start; j < c_end; ++j) {
                                    if (j == k) continue;
                                    WeightType* Wij = &W[static_cast<size_t>(morton2D(i, j)) * b2];
                                    const WeightType* Wkj = &W[static_cast<size_t>(morton2D(k, j)) * b2];
                                    update_block_bm_vec(Wij, Wik, Wkj, b);
                                }
                            }
                        });
                    }
                }
            });
        }
        tg.wait();
    }

    tbb::parallel_for(0, B, [&](int bi) {
        for (int bj = 0; bj < B; ++bj) {
            const WeightType* src = &W[static_cast<size_t>(morton2D(bi, bj)) * b2];
            for (int li = 0; li < b; ++li) {
                WeightType* dst = &W_row[(static_cast<size_t>(bi) * b + li) * n + (bj * b)];
                for (int lj = 0; lj < b; ++lj) dst[lj] = src[li * b + lj];
            }
        }
    });
}

// Idea 2: Dynamic Group Size G(k) across steps k (G=2 at edges, G=4 in middle)
static void floyd_dynamic_g_2phase_tbb(vector<WeightType>& W, int n, int b) {
    int B = n / b;
    int max_NG = (B + 1) / 2;
    vector<std::atomic<int>> dep_count(max_NG * max_NG);

    for (int k = 0; k < B; ++k) {
        int G = (k < B / 8 || k >= B - B / 8) ? 2 : 4;
        int NG = (B + G - 1) / G;

        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_inline(Wkk, Wkk, Wkk, b, n);

        for (int idx = 0; idx < NG * NG; ++idx) dep_count[idx].store(2, std::memory_order_relaxed);

        tbb::task_group tg;
        for (int g = 0; g < NG; ++g) {
            int start = g * G;
            int end = (start + G < B) ? (start + G) : B;

            tg.run([&, g, start, end, NG]() {
                for (int j = start; j < end; ++j) {
                    if (j == k) continue;
                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_inline(Wkj, Wkk, Wkj, b, n);
                }
                for (int gr = 0; gr < NG; ++gr) {
                    if (dep_count[gr * NG + g].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        int r_start = gr * G;
                        int r_end = (r_start + G < B) ? (r_start + G) : B;
                        tg.run([&, r_start, r_end, start, end]() {
                            for (int i = r_start; i < r_end; ++i) {
                                if (i == k) continue;
                                const WeightType* Wik = &W[(i * b) * n + (k * b)];
                                for (int j = start; j < end; ++j) {
                                    if (j == k) continue;
                                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                                    const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                                    update_block_inline(Wij, Wik, Wkj, b, n);
                                }
                            }
                        });
                    }
                }
            });

            tg.run([&, g, start, end, NG]() {
                for (int i = start; i < end; ++i) {
                    if (i == k) continue;
                    WeightType* Wik = &W[(i * b) * n + (k * b)];
                    update_block_inline(Wik, Wik, Wkk, b, n);
                }
                for (int gc = 0; gc < NG; ++gc) {
                    if (dep_count[g * NG + gc].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        int c_start = gc * G;
                        int c_end = (c_start + G < B) ? (c_start + G) : B;
                        tg.run([&, start, end, c_start, c_end]() {
                            for (int i = start; i < end; ++i) {
                                if (i == k) continue;
                                const WeightType* Wik = &W[(i * b) * n + (k * b)];
                                for (int j = c_start; j < c_end; ++j) {
                                    if (j == k) continue;
                                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                                    const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                                    update_block_inline(Wij, Wik, Wkj, b, n);
                                }
                            }
                        });
                    }
                }
            });
        }
        tg.wait();
    }
}

// Wavefront-ordered Coarsened 2-Phase (expand outward from pivot group gk = k / G)
static void floyd_wavefront_2phase_tbb(vector<WeightType>& W, int n, int b, int group_size) {
    int B = n / b;
    int G = group_size;
    int NG = (B + G - 1) / G;
    vector<std::atomic<int>> dep_count(NG * NG);
    vector<int> wave_order(NG);

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_inline(Wkk, Wkk, Wkk, b, n);

        for (int idx = 0; idx < NG * NG; ++idx) dep_count[idx].store(2, std::memory_order_relaxed);

        // Build outward wavefront order from pivot group gk
        int gk = k / G;
        int pos = 0;
        wave_order[pos++] = gk;
        for (int d = 1; d < NG; ++d) {
            if (gk - d >= 0) wave_order[pos++] = gk - d;
            if (gk + d < NG) wave_order[pos++] = gk + d;
        }

        tbb::task_group tg;
        for (int wi = 0; wi < NG; ++wi) {
            int g = wave_order[wi];
            int start = g * G;
            int end = (start + G < B) ? (start + G) : B;

            tg.run([&, g, start, end]() {
                for (int j = start; j < end; ++j) {
                    if (j == k) continue;
                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_inline(Wkj, Wkk, Wkj, b, n);
                }
                for (int wj = 0; wj < NG; ++wj) {
                    int gr = wave_order[wj];
                    if (dep_count[gr * NG + g].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        int r_start = gr * G;
                        int r_end = (r_start + G < B) ? (r_start + G) : B;
                        tg.run([&, r_start, r_end, start, end]() {
                            for (int i = r_start; i < r_end; ++i) {
                                if (i == k) continue;
                                const WeightType* Wik = &W[(i * b) * n + (k * b)];
                                for (int j = start; j < end; ++j) {
                                    if (j == k) continue;
                                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                                    const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                                    update_block_inline(Wij, Wik, Wkj, b, n);
                                }
                            }
                        });
                    }
                }
            });

            tg.run([&, g, start, end]() {
                for (int i = start; i < end; ++i) {
                    if (i == k) continue;
                    WeightType* Wik = &W[(i * b) * n + (k * b)];
                    update_block_inline(Wik, Wik, Wkk, b, n);
                }
                for (int wj = 0; wj < NG; ++wj) {
                    int gc = wave_order[wj];
                    if (dep_count[g * NG + gc].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        int c_start = gc * G;
                        int c_end = (c_start + G < B) ? (c_start + G) : B;
                        tg.run([&, start, end, c_start, c_end]() {
                            for (int i = start; i < end; ++i) {
                                if (i == k) continue;
                                const WeightType* Wik = &W[(i * b) * n + (k * b)];
                                for (int j = c_start; j < c_end; ++j) {
                                    if (j == k) continue;
                                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                                    const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                                    update_block_inline(Wij, Wik, Wkj, b, n);
                                }
                            }
                        });
                    }
                }
            });
        }
        tg.wait();
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "Usage: bench_extra [--threads-dag | --scale-extra]\n";
        return 1;
    }
    const string mode = argv[1];
    const string data_dir = get_charts_data_dir();
    const int b = 16;
    const int G = 4;

    if (mode == "--threads-dag") {
        const int n = 2048;
        vector<WeightType> base(n * n);
        init_graph(base, n);

        // Warm-up
        {
            tbb::global_control gc(tbb::global_control::max_allowed_parallelism, 8);
            auto d = base;
            floyd_dag_coarsened_tbb(d, n, b, G);
        }

        ofstream csv(data_dir + "/thread_scaling_dag.csv");
        csv << "Threads,TBB_2pha_s,Spd_2pha\n";

        cout << "=== THREAD SCALING: TBB chia khoi 2 pha (N=" << n << ", b=" << b << ", G=" << G << ") ===" << endl;
        cout << left << setw(10) << "Threads" << setw(14) << "TBB_2pha(s)" << setw(12) << "SelfSpd" << endl;
        cout << string(36, '-') << endl;

        double t1 = 0.0;
        for (int th : {1, 2, 4, 6, 8, 10, 12, 14, 16}) {
            tbb::global_control gc(tbb::global_control::max_allowed_parallelism, th);
            int reps = (th == 1) ? 1 : 2;
            double t = measure_avg_time(base, reps, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, G); });
            if (th == 1) t1 = t;
            double spd = t1 / t;
            cout << left << setw(10) << th << fixed << setprecision(5) << setw(14) << t << setw(12) << spd << endl;
            csv << th << "," << fixed << setprecision(5) << t << "," << spd << "\n";
        }
        return 0;
    }

    if (mode == "--scale-extra") {
        const int num_threads = 8;
        const double cap_sec = 300.0;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        // Warm-up
        {
            vector<WeightType> warm(256 * 256);
            init_graph(warm, 256);
            floyd_dag_coarsened_tbb(warm, 256, b, G);
        }

        ofstream csv(data_dir + "/extra_large_n.csv");
        csv << "N,t_cpu,TBB_reg,TBB_blk,TBB_2pha\n";

        cout << "=== EXTRA LARGE N (threads=" << num_threads << ", b=" << b << ", G=" << G << ", cpu_cap=" << cap_sec << "s) ===" << endl;
        cout << left << setw(8) << "N" << setw(14) << "t_cpu(s)" << setw(14) << "TBB_reg(s)"
             << setw(14) << "TBB_blk(s)" << setw(14) << "TBB_2pha(s)" << endl;
        cout << string(64, '-') << endl;

        for (int n : {6400, 8000}) {
            vector<WeightType> base(static_cast<size_t>(n) * n);
            init_graph(base, n);

            auto d_ser = base;
            double t_cpu = floyd_serial_capped(d_ser, n, cap_sec);
            double t_reg = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_regular_tbb(d, n); });
            double t_blk = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_blocked_tbb(d, n, b); });
            double t_2ph = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, G); });

            cout << left << setw(8) << n << fixed << setprecision(5);
            if (t_cpu < 0.0) cout << setw(14) << ">300.0";
            else cout << setw(14) << t_cpu;
            cout << setw(14) << t_reg << setw(14) << t_blk << setw(14) << t_2ph << endl;

            csv << n << ",";
            if (t_cpu < 0.0) csv << "NaN";
            else csv << fixed << setprecision(5) << t_cpu;
            csv << "," << fixed << setprecision(5) << t_reg << "," << t_blk << "," << t_2ph << "\n";
            csv.flush();
        }
        return 0;
    }

    if (mode == "--check-omp-4096") {
        const int num_threads = 8;
        const int n = 4096;
        // Warm-up
        {
            vector<WeightType> warm(256 * 256);
            init_graph(warm, 256);
            floyd_blocked_omp(warm, 256, b, num_threads);
            floyd_dag_coarsened_omp(warm, 256, b, 4, num_threads);
        }
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);
        double t_3p = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_blocked_omp(d, n, b, num_threads); });
        double t_2p = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dag_coarsened_omp(d, n, b, 4, num_threads); });
        cout << "N=4096 | OMP 3-Phase=" << fixed << setprecision(5) << t_3p
             << "s | OMP 2-Phase(G=4)=" << t_2p << "s" << endl;
        return 0;
    }

    if (mode == "--check-omp-small") {
        const int num_threads = 8;
        // Warm-up
        {
            vector<WeightType> warm(256 * 256);
            init_graph(warm, 256);
            floyd_blocked_omp(warm, 256, b, num_threads);
            floyd_dag_coarsened_omp(warm, 256, b, 4, num_threads);
        }
        cout << "=== OMP 3-PHASE vs 2-PHASE (threads=8, b=16) ===" << endl;
        for (int n : {256, 512, 1024, 2048}) {
            int reps = (n <= 512) ? 10 : (n == 1024 ? 5 : 3);
            vector<WeightType> base(static_cast<size_t>(n) * n);
            init_graph(base, n);
            double t_3p   = measure_avg_time(base, reps, [&](vector<WeightType>& d) { floyd_blocked_omp(d, n, b, num_threads); });
            double t_2p_4 = measure_avg_time(base, reps, [&](vector<WeightType>& d) { floyd_dag_coarsened_omp(d, n, b, 4, num_threads); });
            double t_2p_16 = measure_avg_time(base, reps, [&](vector<WeightType>& d) { floyd_dag_coarsened_omp(d, n, b, 16, num_threads); });
            cout << "N=" << setw(5) << n << " | 3-Phase=" << fixed << setprecision(5) << t_3p
                 << "s | 2-Phase(G=4)=" << t_2p_4 << "s | 2-Phase(G=16)=" << t_2p_16 << "s" << endl;
        }
        return 0;
    }

    if (mode == "--omp-2phase") {
        const int num_threads = 8;
        const int G = 4;

        // Correctness check at N = 512
        {
            vector<WeightType> base512(512 * 512);
            init_graph(base512, 512);
            auto d_ser = base512; floyd_serial(d_ser, 512);
            auto d_omp = base512; floyd_dag_coarsened_omp(d_omp, 512, b, G, num_threads);
            if (d_ser != d_omp) {
                cerr << "ERROR: OpenMP 2-phase correctness mismatch at N=512!" << endl;
                return 1;
            }
            cout << "Correctness check PASSED at N=512 (OpenMP 2-Phase)." << endl;
        }

        // Warm-up
        {
            vector<WeightType> warm(256 * 256);
            init_graph(warm, 256);
            floyd_dag_coarsened_omp(warm, 256, b, G, num_threads);
        }

        ofstream csv(data_dir + "/dag_coarsened_omp_b16.csv");
        csv << "N,OMP_2pha_G4_s\n";

        cout << "=== OPENMP 2-PHASE (threads=" << num_threads << ", b=" << b << ", G=" << G << ") ===" << endl;
        for (int n : {256, 512, 1024, 2048, 4096}) {
            int reps = (n <= 512) ? 10 : (n == 1024 ? 5 : (n == 2048 ? 3 : 2));
            vector<WeightType> base(static_cast<size_t>(n) * n);
            init_graph(base, n);
            double t = measure_avg_time(base, reps, [&](vector<WeightType>& d) { floyd_dag_coarsened_omp(d, n, b, G, num_threads); });
            cout << left << setw(8) << n << fixed << setprecision(5) << t << "s" << endl;
            csv << n << "," << fixed << setprecision(5) << t << "\n";
        }
        return 0;
    }

    if (mode == "--test-8016-8g") {
        const int num_threads = 8;
        const int n = 8016; // B = 8016 / 16 = 501; G = 63 -> NG = ceil(501/63) = 8
        const int G = 63;
        const double cap_sec = 60.0;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        vector<WeightType> W(static_cast<size_t>(n) * n);
        init_graph(W, n);

        int B = n / b;
        int NG = (B + G - 1) / G;
        vector<std::atomic<int>> dep_count(NG * NG);

        auto t0 = chrono::high_resolution_clock::now();
        bool capped = false;
        for (int k = 0; k < B; ++k) {
            WeightType* Wkk = &W[(k * b) * n + (k * b)];
            update_block_inline(Wkk, Wkk, Wkk, b, n);

            for (int idx = 0; idx < NG * NG; ++idx) dep_count[idx].store(2, std::memory_order_relaxed);
            tbb::task_group tg;
            for (int g = 0; g < NG; ++g) {
                int start = g * G;
                int end = (start + G < B) ? (start + G) : B;
                tg.run([&, g, start, end]() {
                    for (int j = start; j < end; ++j) {
                        if (j == k) continue;
                        WeightType* Wkj = &W[(k * b) * n + (j * b)];
                        update_block_inline(Wkj, Wkk, Wkj, b, n);
                    }
                    for (int gr = 0; gr < NG; ++gr) {
                        if (dep_count[gr * NG + g].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            int r_start = gr * G;
                            int r_end = (r_start + G < B) ? (r_start + G) : B;
                            tg.run([&, r_start, r_end, start, end]() {
                                for (int i = r_start; i < r_end; ++i) {
                                    if (i == k) continue;
                                    const WeightType* Wik = &W[(i * b) * n + (k * b)];
                                    for (int j = start; j < end; ++j) {
                                        if (j == k) continue;
                                        WeightType* Wij = &W[(i * b) * n + (j * b)];
                                        const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                                        update_block_inline(Wij, Wik, Wkj, b, n);
                                    }
                                }
                            });
                        }
                    }
                });
                tg.run([&, g, start, end]() {
                    for (int i = start; i < end; ++i) {
                        if (i == k) continue;
                        WeightType* Wik = &W[(i * b) * n + (k * b)];
                        update_block_inline(Wik, Wik, Wkk, b, n);
                    }
                    for (int gc_idx = 0; gc_idx < NG; ++gc_idx) {
                        if (dep_count[g * NG + gc_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            int c_start = gc_idx * G;
                            int c_end = (c_start + G < B) ? (c_start + G) : B;
                            tg.run([&, start, end, c_start, c_end]() {
                                for (int i = start; i < end; ++i) {
                                    if (i == k) continue;
                                    const WeightType* Wik = &W[(i * b) * n + (k * b)];
                                    for (int j = c_start; j < c_end; ++j) {
                                        if (j == k) continue;
                                        WeightType* Wij = &W[(i * b) * n + (j * b)];
                                        const WeightType* Wkj = &W[(k * b) * n + (j * b)];
                                        update_block_inline(Wij, Wik, Wkj, b, n);
                                    }
                                }
                            });
                        }
                    }
                });
            }
            tg.wait();
            if ((k & 15) == 15) {
                double el = chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
                if (el >= cap_sec) {
                    capped = true;
                    cout << "N=8016 (G=63, NG=8): >60.0s (CAPPED at k=" << k << "/" << B << ")" << endl;
                    break;
                }
            }
        }
        if (!capped) {
            double el = chrono::duration<double>(chrono::high_resolution_clock::now() - t0).count();
            cout << "N=8016 (G=63, NG=8): " << fixed << setprecision(5) << el << "s" << endl;
        }
        return 0;
    }

    if (mode == "--sweep-g") {
        const int num_threads = 8;
        const int n = 2048;
        const double t_cpu_2048 = 9.58818;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);

        // Warm-up
        {
            auto d = base;
            floyd_dag_coarsened_tbb(d, n, b, 4);
        }

        ofstream csv(data_dir + "/group_size_8t.csv");
        csv << "G,Time_s,Speedup\n";
        cout << "=== GROUP SIZE SWEEP (N=" << n << ", b=" << b << ", threads=" << num_threads << ") ===" << endl;
        for (int g : {1, 2, 4, 8, 16, 32}) {
            double t = measure_avg_time(base, 2, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, g); });
            double spd = t_cpu_2048 / t;
            cout << "G=" << setw(2) << g << " -> " << fixed << setprecision(5) << t << "s (Speedup=" << setprecision(2) << spd << "x)" << endl;
            csv << g << "," << fixed << setprecision(5) << t << "," << spd << "\n";
        }
        return 0;
    }

    if (mode == "--test-wavefront") {
        const int num_threads = 8;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        // Correctness check at N = 512
        {
            vector<WeightType> base512(512 * 512);
            init_graph(base512, 512);
            auto d_ser = base512; floyd_serial(d_ser, 512);
            auto d_wf  = base512; floyd_wavefront_2phase_tbb(d_wf, 512, 16, 4);
            if (d_ser != d_wf) {
                cerr << "ERROR: Correctness mismatch at N=512!" << endl;
                return 1;
            }
            cout << "Correctness check PASSED at N=512 (Wavefront 2-Phase)." << endl;
        }

        const int n = 6400;
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);

        double t_wf = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_wavefront_2phase_tbb(d, n, 16, 4); });
        cout << "N=6400 (b=16, G=4): Wavefront 2-Phase=" << fixed << setprecision(5) << t_wf << "s" << endl;
        return 0;
    }

    if (mode == "--test-zorder-dyng") {
        const int num_threads = 8;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        // Correctness check at N = 512
        {
            vector<WeightType> base512(512 * 512);
            init_graph(base512, 512);
            auto d_ser = base512; floyd_serial(d_ser, 512);
            auto d_z   = base512; floyd_zorder_2x2_tbb(d_z, 512, 16);
            auto d_dg  = base512; floyd_dynamic_g_2phase_tbb(d_dg, 512, 16);
            if (d_ser != d_z || d_ser != d_dg) {
                cerr << "ERROR: Correctness mismatch at N=512!" << endl;
                return 1;
            }
            cout << "Correctness check PASSED at N=512 (Z-order 2x2 + Dynamic G)." << endl;
        }

        const int n = 6400;
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);

        double t_z  = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_zorder_2x2_tbb(d, n, 16); });
        double t_dg = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dynamic_g_2phase_tbb(d, n, 16); });
        cout << "N=6400 (b=16): Z-order 2x2=" << fixed << setprecision(5) << t_z
             << "s, Dynamic G(k)=" << t_dg << "s" << endl;
        return 0;
    }

    if (mode == "--test-bm-true2p") {
        const int num_threads = 8;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        // Correctness check at N = 512
        {
            vector<WeightType> base512(512 * 512);
            init_graph(base512, 512);
            auto d_ser = base512; floyd_serial(d_ser, 512);
            auto d_3p  = base512; floyd_bm_3phase_tbb(d_3p, 512, 64);
            auto d_2p  = base512; floyd_bm_true_2phase_tbb(d_2p, 512, 64);
            if (d_ser != d_3p || d_ser != d_2p) {
                cerr << "ERROR: Correctness mismatch at N=512!" << endl;
                return 1;
            }
            cout << "Correctness check PASSED at N=512 (Block-Major 3-Phase & True 2-Phase)." << endl;
        }

        const int n = 6400;
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);

        double t_64_3p  = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_bm_3phase_tbb(d, n, 64); });
        double t_64_2p  = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_bm_true_2phase_tbb(d, n, 64); });
        cout << "Block-Major (N=6400, b=64):  3-Phase=" << fixed << setprecision(5) << t_64_3p
             << "s, True 2-Phase=" << t_64_2p << "s" << endl;

        double t_128_3p = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_bm_3phase_tbb(d, n, 128); });
        double t_128_2p = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_bm_true_2phase_tbb(d, n, 128); });
        cout << "Block-Major (N=6400, b=128): 3-Phase=" << t_128_3p
             << "s, True 2-Phase=" << t_128_2p << "s" << endl;
        return 0;
    }

    if (mode == "--test-4-ideas") {
        const int num_threads = 8;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        // Correctness check at N = 512
        {
            vector<WeightType> base512(512 * 512);
            init_graph(base512, 512);
            auto d_ser = base512; floyd_serial(d_ser, 512);
            auto d1 = base512; floyd_true_2phase_tbb(d1, 512, 64);
            auto d2 = base512; floyd_lookahead_2phase_tbb(d2, 512, 64);
            auto d3 = base512; floyd_sparsity_2phase_tbb(d3, 512, 64);
            if (d_ser != d1 || d_ser != d2 || d_ser != d3) {
                cerr << "ERROR: Correctness mismatch at N=512!" << endl;
                return 1;
            }
            cout << "Correctness check PASSED at N=512 (True 2-Phase, Lookahead, Sparsity)." << endl;
        }

        const int n = 6400;
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);

        cout << "=== TESTING 4 PURE ALGORITHMIC IDEAS AT N=6400 (8 threads) ===" << endl;
        double t_16_2p  = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_true_2phase_tbb(d, n, 16); });
        cout << "Idea 1 (True 2-Phase, b=16):      " << fixed << setprecision(5) << t_16_2p << "s" << endl;

        double t_64_3p  = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_blocked_tbb(d, n, 64); });
        double t_64_2p  = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_true_2phase_tbb(d, n, 64); });
        cout << "Idea 2 (b=64):  3-Phase=" << t_64_3p << "s, True 2-Phase=" << t_64_2p << "s" << endl;

        double t_128_3p = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_blocked_tbb(d, n, 128); });
        double t_128_2p = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_true_2phase_tbb(d, n, 128); });
        cout << "Idea 2 (b=128): 3-Phase=" << t_128_3p << "s, True 2-Phase=" << t_128_2p << "s" << endl;

        double t_look   = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_lookahead_2phase_tbb(d, n, 64); });
        cout << "Idea 3 (Lookahead 2-Phase, b=64): " << t_look << "s" << endl;

        double t_sparse = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_sparsity_2phase_tbb(d, n, 64); });
        cout << "Idea 4 (Sparsity  2-Phase, b=64): " << t_sparse << "s" << endl;
        return 0;
    }

    if (mode == "--test-regblock") {
        const int num_threads = 8;
        const double cap_sec = 40.0;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        // Correctness check at N = 512
        {
            vector<WeightType> base512(512 * 512);
            init_graph(base512, 512);
            auto d_ser = base512; floyd_serial(d_ser, 512);
            auto d_bm  = base512; floyd_bm_reg4_2phase_capped(d_bm, 512, 32, 60.0);
            auto d_rm  = base512; floyd_rm_reg4_2phase_capped(d_rm, 512, 16, 60.0);
            if (d_ser != d_bm || d_ser != d_rm) {
                cerr << "ERROR: Correctness mismatch at N=512!" << endl;
                return 1;
            }
            cout << "Correctness check PASSED at N=512 (Register Blocking 4-row)." << endl;
        }

        const int n = 6400;
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);

        auto d1 = base;
        double t_bm = floyd_bm_reg4_2phase_capped(d1, n, 32, cap_sec);
        cout << "N=6400 Block-Major (b=32, RegBlock-4): "
             << (t_bm < 0.0 ? ">40.0s (CAPPED)" : to_string(t_bm) + "s") << endl;

        auto d2 = base;
        double t_rm = floyd_rm_reg4_2phase_capped(d2, n, 16, cap_sec);
        cout << "N=6400 Row-Major   (b=16, RegBlock-4): "
             << (t_rm < 0.0 ? ">40.0s (CAPPED)" : to_string(t_rm) + "s") << endl;
        return 0;
    }

    if (mode == "--test-block-major") {
        const int num_threads = 8;
        const int bm_b = 32;
        const double cap_sec = 40.0;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        // Correctness check at N = 512
        {
            vector<WeightType> base512(512 * 512);
            init_graph(base512, 512);
            auto d_ser = base512; floyd_serial(d_ser, 512);
            auto d_tr  = base512; floyd_block_major_2phase_capped<true>(d_tr, 512, bm_b, 60.0);
            auto d_vec = base512; floyd_block_major_2phase_capped<false>(d_vec, 512, bm_b, 60.0);
            if (d_ser != d_tr || d_ser != d_vec) {
                cerr << "ERROR: Correctness mismatch at N=512!" << endl;
                return 1;
            }
            cout << "Correctness check PASSED at N=512 (Block-Major b=32 transpose + vec)." << endl;
        }

        const int n = 6400;
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);

        auto d1 = base;
        double t_tr = floyd_block_major_2phase_capped<true>(d1, n, bm_b, cap_sec);
        cout << "N=6400 Block-Major (b=32, Transpose+INF): "
             << (t_tr < 0.0 ? ">40.0s (CAPPED)" : to_string(t_tr) + "s") << endl;

        auto d2 = base;
        double t_vec = floyd_block_major_2phase_capped<false>(d2, n, bm_b, cap_sec);
        cout << "N=6400 Block-Major (b=32, Vec+INF):       "
             << (t_vec < 0.0 ? ">40.0s (CAPPED)" : to_string(t_vec) + "s") << endl;
        return 0;
    }

    if (mode == "--test-row-pipeline") {
        const int num_threads = 8;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        // Correctness check at N = 512
        {
            vector<WeightType> base512(512 * 512);
            init_graph(base512, 512);
            auto d_ser = base512; floyd_serial(d_ser, 512);
            auto d_m   = base512; floyd_merged_2phase_tbb(d_m, 512, b);
            auto d_rp  = base512; floyd_row_pipelined_2phase_tbb(d_rp, 512, b);
            if (d_ser != d_m || d_ser != d_rp) {
                cerr << "ERROR: Correctness mismatch at N=512!" << endl;
                return 1;
            }
            cout << "Correctness check PASSED at N=512 (merged + row_pipelined)." << endl;
        }

        const int n = 6400;
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);
        double t_merged = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_merged_2phase_tbb(d, n, b); });
        double t_pipe   = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_row_pipelined_2phase_tbb(d, n, b); });
        cout << "N=6400: Merged_2Phase=" << fixed << setprecision(5) << t_merged
             << "s, RowPipelined_2Phase=" << t_pipe << "s" << endl;
        return 0;
    }

    if (mode == "--test-6400-opt") {
        const int num_threads = 8;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);
        const int n = 6400;
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);
        double t_g2 = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, 2); });
        double t_g4 = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, 4); });
        cout << "N=6400: TBB_2pha(G=2)=" << fixed << setprecision(5) << t_g2
             << "s, TBB_2pha(G=4)=" << t_g4 << "s" << endl;
        return 0;
    }

    if (mode == "--only-8192-reg-blk") {
        const int num_threads = 8;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);
        const int n = 8192;
        vector<WeightType> base(static_cast<size_t>(n) * n);
        init_graph(base, n);
        double t_reg = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_regular_tbb(d, n); });
        double t_blk = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_blocked_tbb(d, n, b); });
        cout << "N=8192: TBB_reg=" << fixed << setprecision(5) << t_reg
             << "s, TBB_blk=" << t_blk << "s" << endl;
        ofstream csv(data_dir + "/extra_8192.csv");
        csv << "N,TBB_reg,TBB_blk\n";
        csv << n << "," << fixed << setprecision(5) << t_reg << "," << t_blk << "\n";
        return 0;
    }

    if (mode == "--test-8192") {
        const int num_threads = 8;
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, num_threads);

        // Warm-up
        {
            vector<WeightType> warm(256 * 256);
            init_graph(warm, 256);
            floyd_dag_coarsened_tbb(warm, 256, b, 8);
        }

        // 1. Test G=8 and G=16 at N=6400
        {
            const int n = 6400;
            vector<WeightType> base(static_cast<size_t>(n) * n);
            init_graph(base, n);
            double t_g8 = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, 8); });
            double t_g16 = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, 16); });
            cout << "N=6400: TBB_2pha(G=8)=" << fixed << setprecision(5) << t_g8
                 << "s, TBB_2pha(G=16)=" << t_g16 << "s" << endl;
        }

        // 2. Run N=8192 for TBB_reg, TBB_blk, and TBB_2pha (G=4, G=8, G=16)
        {
            const int n = 8192;
            vector<WeightType> base(static_cast<size_t>(n) * n);
            init_graph(base, n);
            double t_reg = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_regular_tbb(d, n); });
            double t_blk = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_blocked_tbb(d, n, b); });
            double t_g4  = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, 4); });
            double t_g8  = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, 8); });
            double t_g16 = measure_avg_time(base, 1, [&](vector<WeightType>& d) { floyd_dag_coarsened_tbb(d, n, b, 16); });
            cout << "N=8192: TBB_reg=" << fixed << setprecision(5) << t_reg
                 << "s, TBB_blk=" << t_blk
                 << "s, TBB_2pha(G=4)=" << t_g4
                 << "s, TBB_2pha(G=8)=" << t_g8
                 << "s, TBB_2pha(G=16)=" << t_g16 << "s" << endl;

            ofstream csv(data_dir + "/extra_8192.csv");
            csv << "N,TBB_reg,TBB_blk,TBB_2pha_G4,TBB_2pha_G8,TBB_2pha_G16\n";
            csv << n << "," << fixed << setprecision(5)
                << t_reg << "," << t_blk << "," << t_g4 << "," << t_g8 << "," << t_g16 << "\n";
        }
        return 0;
    }

    cerr << "Unknown mode: " << mode << "\n";
    return 1;
}
