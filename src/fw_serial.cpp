#include "fw_serial.hpp"

void floyd_serial(std::vector<WeightType>& dist, int n) {
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            WeightType dik = dist[i * n + k];
            for (int j = 0; j < n; ++j) {
                WeightType sum = static_cast<WeightType>(dik + dist[k * n + j]);
                if (dist[i * n + j] > sum) {
                    dist[i * n + j] = sum;
                }
            }
        }
    }
}
