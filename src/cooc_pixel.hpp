#pragma once

#include "cooc_matrix.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace cooc_init {

// Pixel graph for grid platforms: molecules are binned onto square pixels and
// pair with the other molecules in their pixel. Pixels with fewer than
// minMolecules molecules also pair with their 8 adjacent pixels. Pixel scales
// are balanced so that every paired molecule carries total pair weight 1.
struct PixelOptions {
    double size = 0;          // pixel side length in coordinate units (microns)
    int minMolecules = 7;     // sparse-pixel threshold; 0 never connects neighbors
    int maxPartners = 6;      // H >= 1 caps in-pixel partners (odd H rounds up); 0 enumerates all pairs
    // Balancing needs only to be approximate: about 10 iterations bring the
    // molecule-weighted mean deviation below 0.2% on grid data. Exact balance may
    // not exist (lone-molecule pixels whose neighbors are other lone molecules,
    // e.g. a path of three) or converges sublinearly, so stop at 1% or after a
    // few iterations, and count the molecules left more than 10% off.
    double balanceTolerance = 1e-2;
    int balanceIterations = 20;
    double unbalancedThreshold = 0.1;
};

// One retained record after thinning. Bins are global: floor(x / size).
struct PixelRecord {
    int32_t bx, by;
    uint32_t gene;
    uint32_t count;
    uint32_t coordinate; // hash of the exact coordinate, for the multiple-coordinate check
};

struct PixelStats {
    static constexpr size_t kHistogram = 1024; // molecules per pixel; the last bin is open-ended

    uint64_t pixels = 0, multiCoordinatePixels = 0, molecules = 0, sparseMolecules = 0;
    uint64_t isolatedMolecules = 0, approximatedPixels = 0, neighborEdges = 0, pairAdditions = 0;
    uint64_t sortedTiles = 0, unbalancedMolecules = 0;
    long double withinWeight = 0, neighborWeight = 0;
    long double balanceDeviation = 0; // molecule-weighted |total weight - 1| over neighbor-connected pixels
    uint64_t balancedMolecules = 0;   // molecules in neighbor-connected pixels
    int balanceIterations = 0;
    double balanceResidual = 0;
    std::vector<uint64_t> histogram = std::vector<uint64_t>(kHistogram, 0);

    void merge(const PixelStats& other);
    double quantile(double fraction) const;
};

uint32_t coordinate_hash(double x, double y);

// Accumulate one tile's pixel co-occurrence into the reducer. Reorders records.
PixelStats accumulate_pixel_pairs(std::vector<PixelRecord>& records, const PixelOptions& options,
    std::mt19937_64& rng, PairReducer::Worker& pairs);

} // namespace cooc_init
