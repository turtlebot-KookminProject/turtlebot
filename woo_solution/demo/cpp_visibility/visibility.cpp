#include <cstddef>
#include <cstdint>
#include <cstring>

// One pose per call. Nothing is kept between calls and only `hits` is written,
// so calls may overlap freely and there is no earlier result to go stale.

extern "C" std::uint32_t tb4_visibility_abi_version() noexcept {
    return 2;
}

namespace {

// `dcol` and `drow` are row-major [rays][samples] cell offsets from (col, row).
// A ray ends at its first sample that leaves the grid, is unknown (< 0) or is
// occupied (>= 65). Only the last kind is a hit, stored as ray * samples + sample.
// Returns the number of hits, written in ray order.
template <class Cell>
std::uint32_t first_hits(
    const unsigned char* grid, std::ptrdiff_t row_stride, std::ptrdiff_t col_stride,
    std::size_t height, std::size_t width,
    const double* dcol, const double* drow, std::size_t rays, std::size_t samples,
    double col, double row, std::uint32_t* hits) noexcept {
    const double h = static_cast<double>(height), w = static_cast<double>(width);
    std::uint32_t count = 0;
    for (std::size_t ray = 0; ray < rays; ++ray, dcol += samples, drow += samples) {
        for (std::size_t k = 0; k < samples; ++k) {
            const double x = col + dcol[k], y = row + drow[k];
            // Compare before converting, which also keeps NaN outside. For the
            // nonnegative coordinates that remain, truncation is exactly floor.
            if (!(x >= 0 && x < w && y >= 0 && y < h)) break;
            Cell value;  // the caller's array may be a strided or unaligned view
            std::memcpy(&value, grid + static_cast<std::ptrdiff_t>(y) * row_stride
                                     + static_cast<std::ptrdiff_t>(x) * col_stride, sizeof value);
            if (value < 0) break;
            if (value >= 65) {
                hits[count++] = static_cast<std::uint32_t>(ray * samples + k);
                break;
            }
        }
    }
    return count;
}

}  // namespace

#define TB4_FIRST_HITS(name, cell)                                                          \
    extern "C" std::uint32_t name(                                                          \
        const void* grid, std::ptrdiff_t row_stride, std::ptrdiff_t col_stride,             \
        std::size_t height, std::size_t width,                                              \
        const double* dcol, const double* drow, std::size_t rays, std::size_t samples,      \
        double col, double row, std::uint32_t* hits) noexcept {                             \
        return first_hits<cell>(static_cast<const unsigned char*>(grid), row_stride,        \
                                col_stride, height, width, dcol, drow, rays, samples,       \
                                col, row, hits);                                            \
    }

TB4_FIRST_HITS(tb4_first_hits_i8_v2, std::int8_t)
TB4_FIRST_HITS(tb4_first_hits_i16_v2, std::int16_t)
