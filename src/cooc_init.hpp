#pragma once

#include "cooc_matrix.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

namespace cooc_init {

enum class VertexGraph { delaunay, knn, radius };

struct VertexOptions {
    VertexGraph graph = VertexGraph::delaunay;
    int knn = 6;
    int pairCap = 0;
    double radius = 0;
};

struct VertexRecord {
    std::array<double, 2> xy;
    uint32_t gene;
    uint64_t count;
};

struct VertexStats {
    uint64_t vertices = 0;
    uint64_t candidateEdges = 0, spatialEdges = 0, fallbacks = 0;
    long double spatialMoleculeEdges = 0, coincidentMoleculeEdges = 0;
    uint64_t cappedMolecules = 0, pairDraws = 0;

    void merge(const VertexStats& other);
};

// Accumulate one tile's vertex co-occurrences. Reorders and merges records.
VertexStats accumulate_vertex_pairs(std::vector<VertexRecord>& rows, const VertexOptions& options,
    std::mt19937_64& rng, PairReducer::Worker& pairs);

using Product = std::function<Eigen::MatrixXd(const Eigen::MatrixXd&)>;

struct Fit {
    Eigen::MatrixXd profiles;
    Eigen::VectorXd minorityMass;
    int iterations = 0;
    double residual = 0;
    double whiteningResidual = 0;
    bool whiteningHitCap = false;
    bool hitCap = false;
    // NMF only: NNLS rows (summed over all updates) that kept a clipped
    // solution because block pivoting did not converge.
    uint64_t nnlsUnconverged = 0;
};

Fit nmf(const Product& multiply, Eigen::Index genes, int topics, double maxValue,
    double sum, double squaredNorm, const Eigen::VectorXd& scale,
    double tolerance, int maxIterations, std::mt19937_64& rng);
Fit ica(const Product& multiply, Eigen::Index genes, int topics,
    double tolerance, int maxIterations, std::mt19937_64& rng);

// Topic abundances: each gene's observed total is split across topics in
// proportion to weight_k * profile_gk (profiles are columns summing to one). For
// NMF, A ~ sum_k u_k u_k^T, so weight_k = (sum_g u_gk)^2 is topic k's share of the
// co-occurrence and the split follows the factorization's decomposition of each
// gene's pairs. This is one allocation step on purpose: iterating it to the
// maximum-likelihood mixture weights of the bulk counts drives most topics to
// zero on real data, since gene totals alone barely identify the weights.
Eigen::VectorXd topic_abundance(const Eigen::MatrixXd& profiles, const Eigen::VectorXd& weights,
    const Eigen::VectorXd& counts);

} // namespace cooc_init
