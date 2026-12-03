// Directional interpolation matching depth_completion._interpolate_lines.
// No ROS or GPU dependency; compiled for the current target architecture.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void sunray_depth_lines(const float* values, const uint8_t* valid,
                                  int rows, int cols, int axis, int wrap,
                                  float* output, float* distance) {
    const int lines = axis == 0 ? cols : rows;
    const int length = axis == 0 ? rows : cols;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<int> left(length), right(length);
    for (int line = 0; line < lines; ++line) {
        auto index = [&](int pos) { return axis == 0 ? pos * cols + line : line * cols + pos; };
        int last = -1;
        for (int i = 0; i < length; ++i) {
            if (valid[index(i)]) last = i;
            left[i] = last;
        }
        int first = length;
        for (int i = length - 1; i >= 0; --i) {
            if (valid[index(i)]) first = i;
            right[i] = first;
        }
        for (int i = 0; i < length; ++i) {
            const int k = index(i);
            if (last < 0) { output[k] = nan; distance[k] = inf; continue; }
            int l = left[i], r = right[i];
            if (wrap) {
                if (l < 0) l = last - length;
                if (r >= length) r = first + length;
            }
            const int li = wrap ? (l + length) % length : std::max(l, 0);
            const int ri = wrap ? r % length : std::min(r, length - 1);
            const float a = values[index(li)], b = values[index(ri)];
            if (wrap && valid[k]) output[k] = values[k];
            else if (wrap || (l >= 0 && r < length)) {
                // NumPy subtracts float32 first, then promotes with integer indices.
                const float delta = b - a;
                output[k] = static_cast<float>(a + static_cast<double>(delta) * (i-l) / std::max(r-l, 1));
            } else output[k] = l >= 0 ? a : b;
            distance[k] = std::min((wrap || l >= 0) ? float(i-l) : inf,
                                   (wrap || r < length) ? float(r-i) : inf);
        }
    }
}
