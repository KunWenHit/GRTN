#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>

extern "C" void role(int64_t n, int64_t m, const int64_t* receivers,
                    const int64_t* ptr, const int64_t* sources, const int64_t* degree,
                    const double* attrs, const int64_t* degree_bin, int64_t bins,
                    const double* bin_log, float* out, int threads) {
    #pragma omp parallel num_threads(threads)
    {
        std::vector<uint32_t> visited(n);
        std::vector<uint32_t> histogram(bins);
        std::vector<int64_t> used;
        uint32_t stamp = 0;
        #pragma omp for schedule(dynamic, 64)
        for (int64_t i = 0; i < m; ++i) {
            const auto v = receivers[i];
            ++stamp;
            visited[v] = stamp;
            for (auto e = ptr[v]; e < ptr[v+1]; ++e) visited[sources[e]] = stamp;
            double sums[6]{}, squares[4]{};
            int64_t count = 0, walks = 0;
            used.clear();
            for (auto e = ptr[v]; e < ptr[v+1]; ++e) {
                const auto u = sources[e];
                walks += degree[u];
                for (auto k = ptr[u]; k < ptr[u+1]; ++k) {
                    const auto w = sources[k];
                    if (visited[w] == stamp) continue;
                    visited[w] = stamp;
                    const auto g = degree_bin[w];
                    if (histogram[g]++ == 0) used.push_back(g);
                    ++count;
                    for (int c = 0; c < 6; ++c) sums[c] += attrs[w*6+c];
                    for (int c = 0; c < 4; ++c) squares[c] += attrs[w*6+c]*attrs[w*6+c];
                }
            }
            auto* row = out + i*16;
            row[0] = std::log1p(count);
            row[14] = std::log1p(walks);
            row[15] = static_cast<double>(count) / std::max<int64_t>(walks, 1);
            if (!count) continue;
            for (int c = 0; c < 6; ++c) sums[c] /= count;
            row[1] = sums[0];
            row[2] = std::sqrt(std::max(0., squares[0]/count-sums[0]*sums[0]));
            for (int c = 1; c <= 3; ++c) {
                row[5+c] = sums[c];
                row[8+c] = std::sqrt(std::max(0., squares[c]/count-sums[c]*sums[c]));
            }
            row[12] = sums[4];
            row[13] = sums[5];
            std::sort(used.begin(), used.end());
            for (int j = 0; j < 3; ++j) {
                const double at = (count-1)*(j+1)*.25;
                const auto lo = static_cast<int64_t>(at);
                const auto hi = static_cast<int64_t>(std::ceil(at));
                int64_t cumulative = 0;
                double left = 0;
                for (const auto g : used) {
                    const auto next = cumulative + histogram[g];
                    if (cumulative <= lo && lo < next) left = bin_log[g];
                    if (hi < next) {
                        row[3+j] = left + (at-lo)*(bin_log[g]-left);
                        break;
                    }
                    cumulative = next;
                }
            }
            for (const auto g : used) histogram[g] = 0;
        }
    }
}
