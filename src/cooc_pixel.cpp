#include "cooc_pixel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace cooc_init {

namespace {
constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
// Largest tile-local bin grid indexed by a dense lookup array (4 bytes per cell).
constexpr uint64_t kMaxDenseCells = uint64_t(1) << 26;

struct Edge {
    uint32_t a, b;
    double kernel;
};
} // namespace

void PixelStats::merge(const PixelStats& other) {
    pixels += other.pixels;
    multiCoordinatePixels += other.multiCoordinatePixels;
    molecules += other.molecules;
    sparseMolecules += other.sparseMolecules;
    isolatedMolecules += other.isolatedMolecules;
    approximatedPixels += other.approximatedPixels;
    neighborEdges += other.neighborEdges;
    pairAdditions += other.pairAdditions;
    sortedTiles += other.sortedTiles;
    unbalancedMolecules += other.unbalancedMolecules;
    withinWeight += other.withinWeight;
    neighborWeight += other.neighborWeight;
    balanceDeviation += other.balanceDeviation;
    balancedMolecules += other.balancedMolecules;
    balanceIterations = std::max(balanceIterations, other.balanceIterations);
    balanceResidual = std::max(balanceResidual, other.balanceResidual);
    for (size_t i = 0; i < histogram.size(); ++i) histogram[i] += other.histogram[i];
}

double PixelStats::quantile(double fraction) const {
    const uint64_t total = std::accumulate(histogram.begin(), histogram.end(), uint64_t(0));
    if (total == 0) return 0;
    const uint64_t target = std::max<uint64_t>(1, static_cast<uint64_t>(std::ceil(fraction * total)));
    uint64_t seen = 0;
    for (size_t i = 0; i < histogram.size(); ++i) {
        seen += histogram[i];
        if (seen >= target) return static_cast<double>(i);
    }
    return static_cast<double>(histogram.size() - 1);
}

uint32_t coordinate_hash(double x, double y) {
    uint64_t a, b;
    std::memcpy(&a, &x, sizeof(a));
    std::memcpy(&b, &y, sizeof(b));
    const uint64_t h = ::splitmix64(a ^ ::splitmix64(b));
    return static_cast<uint32_t>(h ^ (h >> 32));
}

PixelStats accumulate_pixel_pairs(std::vector<PixelRecord>& records, const PixelOptions& options,
    std::mt19937_64& rng, PairReducer::Worker& pairs) {
    PixelStats stats;
    if (records.empty()) return stats;
    if (records.size() >= kNone) error("Too many retained records in a single tile");

    // Group records by pixel: counting sort over the tile's bin grid when it is
    // small enough for a dense lookup array, otherwise a comparison sort.
    int32_t minX = std::numeric_limits<int32_t>::max(), maxX = std::numeric_limits<int32_t>::lowest();
    int32_t minY = minX, maxY = maxX;
    for (const auto& r : records) {
        minX = std::min(minX, r.bx);
        maxX = std::max(maxX, r.bx);
        minY = std::min(minY, r.by);
        maxY = std::max(maxY, r.by);
    }
    const uint64_t spanX = static_cast<uint64_t>(static_cast<int64_t>(maxX) - minX) + 1;
    const uint64_t spanY = static_cast<uint64_t>(static_cast<int64_t>(maxY) - minY) + 1;
    const auto key = [&](int64_t bx, int64_t by) {
        return static_cast<uint64_t>(by - minY) * spanX + static_cast<uint64_t>(bx - minX);
    };
    const bool dense = spanX <= kMaxDenseCells / spanY;

    std::vector<PixelRecord> sorted;
    std::vector<uint32_t> cellPixel;   // dense: cell -> pixel id
    std::vector<uint64_t> pixelKeys;   // pixel id -> cell key (ascending)
    std::vector<uint32_t> pixelStart;  // pixel id -> first record
    if (dense) {
        const size_t cells = spanX * spanY;
        cellPixel.assign(cells + 1, 0);
        for (const auto& r : records) ++cellPixel[key(r.bx, r.by) + 1];
        std::partial_sum(cellPixel.begin(), cellPixel.end(), cellPixel.begin());
        sorted.resize(records.size());
        for (const auto& r : records) sorted[cellPixel[key(r.bx, r.by)]++] = r;
        // cellPixel[k] now holds the end of cell k; reuse it as the cell -> pixel map.
        uint32_t begin = 0;
        for (size_t k = 0; k < cells; ++k) {
            const uint32_t end = cellPixel[k];
            if (end > begin) {
                cellPixel[k] = static_cast<uint32_t>(pixelKeys.size());
                pixelKeys.push_back(k);
                pixelStart.push_back(begin);
            } else {
                cellPixel[k] = kNone;
            }
            begin = end;
        }
        cellPixel.pop_back();
    } else {
        ++stats.sortedTiles;
        std::sort(records.begin(), records.end(), [&](const PixelRecord& a, const PixelRecord& b) {
            return key(a.bx, a.by) < key(b.bx, b.by);
        });
        sorted.swap(records);
        for (uint32_t i = 0; i < sorted.size(); ++i) {
            const uint64_t k = key(sorted[i].bx, sorted[i].by);
            if (pixelKeys.empty() || pixelKeys.back() != k) {
                pixelKeys.push_back(k);
                pixelStart.push_back(i);
            }
        }
    }
    std::vector<PixelRecord>().swap(records);
    const uint32_t pixels = static_cast<uint32_t>(pixelKeys.size());
    pixelStart.push_back(static_cast<uint32_t>(sorted.size()));
    const auto find = [&](int64_t bx, int64_t by) -> uint32_t {
        if (bx < minX || bx > maxX || by < minY || by > maxY) return kNone;
        const uint64_t k = key(bx, by);
        if (dense) return cellPixel[k];
        const auto it = std::lower_bound(pixelKeys.begin(), pixelKeys.end(), k);
        return it != pixelKeys.end() && *it == k ? static_cast<uint32_t>(it - pixelKeys.begin()) : kNone;
    };

    // Merge records of the same gene within each pixel.
    std::vector<uint32_t> itemStart(pixels + 1, 0), itemGene;
    std::vector<uint64_t> itemCount;
    std::vector<double> n(pixels);
    itemGene.reserve(sorted.size());
    itemCount.reserve(sorted.size());
    for (uint32_t p = 0; p < pixels; ++p) {
        const auto first = sorted.begin() + pixelStart[p], last = sorted.begin() + pixelStart[p + 1];
        std::sort(first, last, [](const PixelRecord& a, const PixelRecord& b) { return a.gene < b.gene; });
        uint64_t total = 0;
        bool multiple = false;
        for (auto it = first; it != last; ++it) {
            if (it->coordinate != first->coordinate) multiple = true;
            if (itemGene.size() > itemStart[p] && itemGene.back() == it->gene) itemCount.back() += it->count;
            else {
                itemGene.push_back(it->gene);
                itemCount.push_back(it->count);
            }
            total += it->count;
        }
        itemStart[p + 1] = static_cast<uint32_t>(itemGene.size());
        n[p] = static_cast<double>(total);
        stats.molecules += total;
        stats.multiCoordinatePixels += multiple;
        ++stats.histogram[std::min<uint64_t>(total, PixelStats::kHistogram - 1)];
    }
    stats.pixels = pixels;

    // Sparse pixels also pair with their 8 adjacent pixels (kernel 1 / distance in pixels).
    std::vector<Edge> edges;
    if (options.minMolecules > 0) {
        std::vector<char> sparse(pixels);
        bool any = false;
        for (uint32_t p = 0; p < pixels; ++p) {
            sparse[p] = n[p] < options.minMolecules;
            if (sparse[p]) {
                any = true;
                stats.sparseMolecules += static_cast<uint64_t>(n[p]);
            }
        }
        if (any) {
            static const int dx[4] = {1, 0, 1, -1}, dy[4] = {0, 1, 1, 1};
            const double kernel[4] = {1, 1, 1 / std::sqrt(2.0), 1 / std::sqrt(2.0)};
            for (uint32_t p = 0; p < pixels; ++p) {
                const int64_t bx = minX + static_cast<int64_t>(pixelKeys[p] % spanX);
                const int64_t by = minY + static_cast<int64_t>(pixelKeys[p] / spanX);
                for (int d = 0; d < 4; ++d) {
                    const uint32_t q = find(bx + dx[d], by + dy[d]);
                    if (q != kNone && (sparse[p] || sparse[q])) edges.push_back({p, q, kernel[d]});
                }
            }
        }
    }
    stats.neighborEdges = edges.size();

    // Balance pixel scales s so that s_i [(n_i - 1) s_i + sum_j k_ij n_j s_j] = 1:
    // closed form without neighbor edges, symmetric Sinkhorn-Knopp otherwise
    // (Knight 2008), started from the symmetric normalization 1 / sqrt(degree).
    std::vector<double> s(pixels, 0.0);
    std::vector<uint32_t> adjStart(pixels + 1, 0), adjPixel(2 * edges.size());
    std::vector<double> adjWeight(2 * edges.size());
    for (const auto& e : edges) {
        ++adjStart[e.a + 1];
        ++adjStart[e.b + 1];
    }
    std::partial_sum(adjStart.begin(), adjStart.end(), adjStart.begin());
    {
        auto cursor = adjStart;
        for (const auto& e : edges) {
            adjPixel[cursor[e.a]] = e.b;
            adjWeight[cursor[e.a]++] = e.kernel * n[e.b];
            adjPixel[cursor[e.b]] = e.a;
            adjWeight[cursor[e.b]++] = e.kernel * n[e.a];
        }
    }
    std::vector<uint32_t> active;
    for (uint32_t p = 0; p < pixels; ++p) {
        if (adjStart[p + 1] > adjStart[p]) {
            double mass = n[p] - 1;
            for (uint32_t j = adjStart[p]; j < adjStart[p + 1]; ++j) mass += adjWeight[j];
            s[p] = 1 / std::sqrt(mass);
            active.push_back(p);
        } else if (n[p] >= 2) {
            s[p] = 1 / std::sqrt(n[p] - 1);
        } else {
            stats.isolatedMolecules += static_cast<uint64_t>(n[p]);
        }
    }
    if (!active.empty()) {
        std::vector<double> row(pixels, 0.0);
        int iteration = 0;
        double residual = 0;
        for (;; ++iteration) {
            residual = 0;
            for (uint32_t p : active) {
                double value = (n[p] - 1) * s[p];
                for (uint32_t j = adjStart[p]; j < adjStart[p + 1]; ++j) value += adjWeight[j] * s[adjPixel[j]];
                row[p] = value;
                residual = std::max(residual, std::abs(s[p] * value - 1));
            }
            if (residual <= options.balanceTolerance || iteration == options.balanceIterations) break;
            for (uint32_t p : active) s[p] = std::sqrt(s[p] / row[p]);
        }
        stats.balanceIterations = iteration;
        stats.balanceResidual = residual;
        for (uint32_t p : active) {
            const double deviation = std::abs(s[p] * row[p] - 1);
            stats.balanceDeviation += n[p] * deviation;
            stats.balancedMolecules += static_cast<uint64_t>(n[p]);
            if (deviation > options.unbalancedThreshold) stats.unbalancedMolecules += static_cast<uint64_t>(n[p]);
        }
    }

    // Emit pairs. Within a pixel each pair weighs s_i^2. With a partner cap H,
    // the cyclic window only serves to pick random partners: a pixel with more
    // than 2w + 1 molecules, w = ceil(H/2), is shuffled into one random cyclic
    // order and each molecule pairs with the next w, so each molecule has 2w
    // partners (H rounded up to even). Scaling by (n_i - 1) / 2w keeps
    // per-molecule totals exact and the expected matrix equal to the exact one.
    const int window = (options.maxPartners + 1) / 2;
    std::vector<uint32_t> molecules;
    for (uint32_t p = 0; p < pixels; ++p) {
        if (s[p] == 0 || n[p] < 2) continue;
        const double weight = s[p] * s[p];
        stats.withinWeight += static_cast<long double>(n[p]) * (n[p] - 1) * weight;
        const uint32_t begin = itemStart[p], end = itemStart[p + 1];
        if (window > 0 && n[p] - 1 > 2 * window) {
            ++stats.approximatedPixels;
            molecules.clear();
            for (uint32_t a = begin; a < end; ++a) molecules.insert(molecules.end(), itemCount[a], itemGene[a]);
            std::shuffle(molecules.begin(), molecules.end(), rng);
            const double raw = weight * (n[p] - 1) / (2 * window);
            const size_t count = molecules.size();
            for (size_t t = 0; t < count; ++t) {
                for (int o = 1; o <= window; ++o) pairs.add(molecules[t], molecules[(t + o) % count], raw);
            }
            stats.pairAdditions += count * window;
            continue;
        }
        for (uint32_t a = begin; a < end; ++a) {
            const double ca = static_cast<double>(itemCount[a]);
            if (itemCount[a] > 1) {
                pairs.add(itemGene[a], itemGene[a], ca * (ca - 1) / 2 * weight);
                ++stats.pairAdditions;
            }
            for (uint32_t b = a + 1; b < end; ++b) pairs.add(itemGene[a], itemGene[b], ca * itemCount[b] * weight);
            stats.pairAdditions += end - a - 1;
        }
    }
    for (const auto& e : edges) {
        const double weight = e.kernel * s[e.a] * s[e.b];
        if (weight == 0) continue;
        stats.neighborWeight += 2.0L * n[e.a] * n[e.b] * weight;
        for (uint32_t a = itemStart[e.a]; a < itemStart[e.a + 1]; ++a) {
            for (uint32_t b = itemStart[e.b]; b < itemStart[e.b + 1]; ++b)
                pairs.add(itemGene[a], itemGene[b], static_cast<double>(itemCount[a]) * itemCount[b] * weight);
        }
        stats.pairAdditions += static_cast<uint64_t>(itemStart[e.a + 1] - itemStart[e.a]) *
            (itemStart[e.b + 1] - itemStart[e.b]);
    }
    return stats;
}

} // namespace cooc_init
