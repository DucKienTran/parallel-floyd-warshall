#include "common.hpp"
#include <filesystem>
#include <random>

void init_graph(std::vector<WeightType>& dist, int n, unsigned int seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<WeightType> dis(0, 19);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            dist[i * n + j] = (i == j) ? 0 : dis(gen);
        }
    }
}

std::string get_charts_data_dir() {
    namespace fs = std::filesystem;
    for (const auto& candidate : {"charts/data", "../charts/data", "../../charts/data"}) {
        fs::path p(candidate);
        if (fs::exists(p) || fs::exists(p.parent_path())) {
            fs::create_directories(p);
            return p.string();
        }
    }
    fs::create_directories("charts/data");
    return "charts/data";
}
