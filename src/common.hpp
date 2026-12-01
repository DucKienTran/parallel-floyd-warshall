#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#ifdef _MSC_VER
#define __restrict__ __restrict
#endif

using WeightType = uint16_t;
constexpr WeightType INF = 30000;

void init_graph(std::vector<WeightType>& dist, int n, unsigned int seed = 42);
std::string get_charts_data_dir();

template <typename Func>
double measure_avg_time(const std::vector<WeightType>& base, int repeats, Func func) {
    double total = 0.0;
    for (int r = 0; r < repeats; ++r) {
        auto d = base;
        auto start = std::chrono::high_resolution_clock::now();
        func(d);
        auto end = std::chrono::high_resolution_clock::now();
        total += std::chrono::duration<double>(end - start).count();
    }
    return total / repeats;
}
