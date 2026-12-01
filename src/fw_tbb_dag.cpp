#include "fw_tbb_dag.hpp"
#include <atomic>
#include <tbb/task_group.h>
#include <vector>

namespace {

inline void update_block_dag(WeightType* __restrict__ C,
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

void floyd_dag_tbb(std::vector<WeightType>& W, int n, int b) {
    int B = n / b;
    std::vector<std::atomic<int>> dep_count(B * B);

    for (int k = 0; k < B; ++k) {
        // 1. Khối đường chéo W_kk
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_dag(Wkk, Wkk, Wkk, b, n);

        // Khởi tạo bộ đếm phụ thuộc (= 2: chờ W_ik và W_kj) cho các khối trong ở bước k
        for (int idx = 0; idx < B * B; ++idx) {
            dep_count[idx].store(2, std::memory_order_relaxed);
        }

        tbb::task_group tg;

        // 2. Sinh tác vụ hàng W_kj và cột W_ik; ngay khi cả W_ik và W_kj xong thì chạy ngay W_ij
        for (int idx = 0; idx < B; ++idx) {
            if (idx == k) continue;

            // Tác vụ hàng k: W_kj
            tg.run([&, idx]() {
                int j = idx;
                WeightType* Wkj = &W[(k * b) * n + (j * b)];
                update_block_dag(Wkj, Wkk, Wkj, b, n);

                for (int i = 0; i < B; ++i) {
                    if (i == k) continue;
                    if (dep_count[i * B + j].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        tg.run([&, i, j, Wkj]() {
                            WeightType* Wij = &W[(i * b) * n + (j * b)];
                            WeightType* Wik = &W[(i * b) * n + (k * b)];
                            update_block_dag(Wij, Wik, Wkj, b, n);
                        });
                    }
                }
            });

            // Tác vụ cột k: W_ik
            tg.run([&, idx]() {
                int i = idx;
                WeightType* Wik = &W[(i * b) * n + (k * b)];
                update_block_dag(Wik, Wik, Wkk, b, n);

                for (int j = 0; j < B; ++j) {
                    if (j == k) continue;
                    if (dep_count[i * B + j].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        tg.run([&, i, j, Wik]() {
                            WeightType* Wij = &W[(i * b) * n + (j * b)];
                            WeightType* Wkj = &W[(k * b) * n + (j * b)];
                            update_block_dag(Wij, Wik, Wkj, b, n);
                        });
                    }
                }
            });
        }

        // Đồng bộ 1 lần duy nhất ở cuối bước k
        tg.wait();
    }
}

void floyd_dag_coarsened_tbb(std::vector<WeightType>& W, int n, int b, int group_size) {
    int B = n / b;
    int G = group_size;
    int NG = (B + G - 1) / G;
    std::vector<std::atomic<int>> dep_count(NG * NG);

    for (int k = 0; k < B; ++k) {
        WeightType* Wkk = &W[(k * b) * n + (k * b)];
        update_block_dag(Wkk, Wkk, Wkk, b, n);

        for (int idx = 0; idx < NG * NG; ++idx) {
            dep_count[idx].store(2, std::memory_order_relaxed);
        }

        tbb::task_group tg;

        // Sinh NG task nhóm cột và NG task nhóm hàng
        for (int g = 0; g < NG; ++g) {
            int start = g * G;
            int end = (start + G < B) ? (start + G) : B;

            // Nhóm hàng k: các khối W_kj với j in [start, end)
            tg.run([&, g, start, end]() {
                for (int j = start; j < end; ++j) {
                    if (j == k) continue;
                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                    update_block_dag(Wkj, Wkk, Wkj, b, n);
                }
                for (int gr = 0; gr < NG; ++gr) {
                    if (dep_count[gr * NG + g].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        int r_start = gr * G;
                        int r_end = (r_start + G < B) ? (r_start + G) : B;
                        tg.run([&, r_start, r_end, start, end]() {
                            for (int i = r_start; i < r_end; ++i) {
                                if (i == k) continue;
                                WeightType* Wik = &W[(i * b) * n + (k * b)];
                                for (int j = start; j < end; ++j) {
                                    if (j == k) continue;
                                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                                    update_block_dag(Wij, Wik, Wkj, b, n);
                                }
                            }
                        });
                    }
                }
            });

            // Nhóm cột k: các khối W_ik với i in [start, end)
            tg.run([&, g, start, end]() {
                for (int i = start; i < end; ++i) {
                    if (i == k) continue;
                    WeightType* Wik = &W[(i * b) * n + (k * b)];
                    update_block_dag(Wik, Wik, Wkk, b, n);
                }
                for (int gc = 0; gc < NG; ++gc) {
                    if (dep_count[g * NG + gc].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        int c_start = gc * G;
                        int c_end = (c_start + G < B) ? (c_start + G) : B;
                        tg.run([&, start, end, c_start, c_end]() {
                            for (int i = start; i < end; ++i) {
                                if (i == k) continue;
                                WeightType* Wik = &W[(i * b) * n + (k * b)];
                                for (int j = c_start; j < c_end; ++j) {
                                    if (j == k) continue;
                                    WeightType* Wij = &W[(i * b) * n + (j * b)];
                                    WeightType* Wkj = &W[(k * b) * n + (j * b)];
                                    update_block_dag(Wij, Wik, Wkj, b, n);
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
