#include "fruitfinder/tracking/assignment.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace fruitfinder {

std::vector<int> solveAssignment(const std::vector<std::vector<double>>& cost) {
    const size_t rows = cost.size();
    const size_t cols = rows == 0 ? 0 : cost[0].size();
    std::vector<int> result(rows, -1);
    if (rows == 0 || cols == 0) {
        return result;
    }

    // The algorithm needs n <= m; transpose if there are more rows than columns.
    const bool transposed = rows > cols;
    const size_t n = transposed ? cols : rows;
    const size_t m = transposed ? rows : cols;

    // Forbidden pairs get a large finite cost (so the algorithm still terminates) and are
    // filtered out afterwards.
    double max_finite = 0.0;
    for (const auto& row : cost) {
        for (double v : row) {
            if (v < kForbiddenCost) {
                max_finite = std::max(max_finite, std::abs(v));
            }
        }
    }
    const double big = (max_finite + 1.0) * static_cast<double>(n + m + 1);
    const auto at = [&](size_t i, size_t j) {  // 1-based, in the (n x m) orientation
        const double v = transposed ? cost[j - 1][i - 1] : cost[i - 1][j - 1];
        return v >= kForbiddenCost ? big : v;
    };

    constexpr double inf = std::numeric_limits<double>::infinity();
    std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0), minv(m + 1);
    std::vector<size_t> p(m + 1, 0), way(m + 1, 0);
    std::vector<char> used(m + 1);
    for (size_t i = 1; i <= n; ++i) {
        p[0] = i;
        size_t j0 = 0;
        std::fill(minv.begin(), minv.end(), inf);
        std::fill(used.begin(), used.end(), 0);
        do {
            used[j0] = 1;
            const size_t i0 = p[j0];
            double delta = inf;
            size_t j1 = 0;
            for (size_t j = 1; j <= m; ++j) {
                if (used[j]) {
                    continue;
                }
                const double cur = at(i0, j) - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (size_t j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const size_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    for (size_t j = 1; j <= m; ++j) {
        if (p[j] == 0) {
            continue;
        }
        const size_t r = transposed ? j - 1 : p[j] - 1;
        const size_t c = transposed ? p[j] - 1 : j - 1;
        if (cost[r][c] < kForbiddenCost) {
            result[r] = static_cast<int>(c);
        }
    }
    return result;
}

}  // namespace fruitfinder
