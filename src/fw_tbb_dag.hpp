#pragma once

#include "common.hpp"
#include <vector>

void floyd_dag_tbb(std::vector<WeightType>& W, int n, int b);
void floyd_dag_coarsened_tbb(std::vector<WeightType>& W, int n, int b, int group_size);
