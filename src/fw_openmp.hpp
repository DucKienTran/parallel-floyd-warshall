#pragma once

#include "common.hpp"
#include <vector>

void floyd_regular_omp(std::vector<WeightType>& dist, int n, int num_threads);
void floyd_blocked_omp(std::vector<WeightType>& W, int n, int b, int num_threads);
void floyd_dag_coarsened_omp(std::vector<WeightType>& W, int n, int b, int group_size, int num_threads);
