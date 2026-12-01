#pragma once

#include "common.hpp"
#include <vector>

void floyd_regular_tbb(std::vector<WeightType>& dist, int n);
void floyd_blocked_tbb(std::vector<WeightType>& W, int n, int b);
