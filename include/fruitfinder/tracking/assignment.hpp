#pragma once

#include <vector>

namespace fruitfinder {

/// Cost value that marks a pair as not allowed.
inline constexpr double kForbiddenCost = 1e9;

/// Minimum-cost assignment (Hungarian algorithm, O(n²·m)) of rows to columns.
/// @param cost  rows x cols matrix (row-major, cost[r][c]); entries >= kForbiddenCost are
///              never chosen. Rows and columns may differ in number.
/// @return for each row, the assigned column index or -1.
[[nodiscard]] std::vector<int> solveAssignment(const std::vector<std::vector<double>>& cost);

}  // namespace fruitfinder
