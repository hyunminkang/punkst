#include "cooc_init.hpp"
#include "kdtree_utils.hpp"
#include "../ext/delaunator/delaunator.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cooc_init {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;

void add_count(uint64_t& total, uint64_t count) {
    if (UINT64_MAX - total < count) error("Co-occurrence count overflow");
    total += count;
}

using XY = std::array<double, 2>;
using Edge = std::pair<uint32_t, uint32_t>;

void unique_edges(std::vector<Edge>& edges) {
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
}

bool triangulate(const std::vector<XY>& points, std::vector<Edge>& edges) {
    std::vector<double> coords;
    coords.reserve(2 * points.size());
    // Center at the first coordinate to avoid feeding large global offsets to
    // the triangle predicates.
    for (const XY& xy : points) {
        coords.push_back(xy[0] - points.front()[0]);
        coords.push_back(xy[1] - points.front()[1]);
    }
    try {
        const delaunator::Delaunator triangulation(coords);
        const auto& triangles = triangulation.triangles;
        if (triangles.empty() || triangles.size() % 3) return false;
        std::vector<bool> seen(points.size(), false);
        for (size_t i = 0; i < triangles.size(); ++i) {
            const auto a = triangles[i], b = triangles[i % 3 == 2 ? i - 2 : i + 1];
            if (a >= points.size() || b >= points.size() || a == b) return false;
            seen[a] = true;
            if (a < b || triangulation.halfedges[i] == delaunator::INVALID_INDEX)
                edges.emplace_back(std::min(a, b), std::max(a, b));
        }
        unique_edges(edges);
        return edges.size() <= 3 * points.size() - 6 &&
            std::all_of(seen.begin(), seen.end(), [](bool value) { return value; });
    } catch (const std::runtime_error&) {
        return false;
    }
}

std::vector<Edge> make_edges(const std::vector<XY>& points, const VertexOptions& options, VertexStats& stats) {
    if (points.size() < 2) return {};
    if (options.graph == VertexGraph::radius) {
        // Every vertex pair closer than the radius; nanoflann takes the squared distance.
        KDTreeVectorOfVectorsAdaptor<std::vector<XY>, double, 2> tree(2, points);
        const double squared = options.radius * options.radius;
        std::vector<nanoflann::ResultItem<size_t, double>> matches;
        std::vector<Edge> edges;
        for (size_t i = 0; i < points.size(); ++i) {
            matches.clear();
            const size_t begin = edges.size();
            tree.index->radiusSearch(points[i].data(), squared, matches, nanoflann::SearchParameters(0, false));
            for (const auto& match : matches)
                if (match.first > i) edges.emplace_back(static_cast<uint32_t>(i), static_cast<uint32_t>(match.first));
            std::sort(edges.begin() + begin, edges.end());
        }
        return edges;
    }
    if (points.size() == 2) return {{0, 1}};
    std::vector<Edge> edges;
    if (options.graph == VertexGraph::delaunay) {
        if (triangulate(points, edges)) return edges;
        ++stats.fallbacks;
        edges.clear();
    }
    KDTreeVectorOfVectorsAdaptor<std::vector<XY>, double, 2> tree(2, points);
    const size_t count = std::min(points.size(), static_cast<size_t>(options.knn) + 1);
    std::vector<size_t> ids(count);
    std::vector<double> distances(count);
    for (size_t i = 0; i < points.size(); ++i) {
        tree.query(points[i].data(), count, ids.data(), distances.data());
        int added = 0;
        for (size_t j : ids) {
            if (j == i) continue;
            edges.emplace_back(std::min(i, j), std::max(i, j));
            if (++added == options.knn) break;
        }
    }
    unique_edges(edges);
    return edges;
}

double quantile(std::vector<double>& values, double fraction) {
    const double rank = fraction * (values.size() - 1);
    const size_t lower = static_cast<size_t>(rank);
    auto pivot = values.begin() + lower;
    std::nth_element(values.begin(), pivot, values.end());
    if (lower + 1 == values.size()) return *pivot;
    const double upper = *std::min_element(pivot + 1, values.end());
    return *pivot + (rank - lower) * (upper - *pivot);
}

// Per-molecule pair cap. A molecule's candidate partners are the other molecules at its vertex
// (weight 1) and the molecules at adjacent vertices (edge weight), without distinction; T is their
// total weight. Molecules with T <= cap keep all their pairs. The others draw `cap` partners with
// probability proportional to weight. Every molecule contributes half of each pair it takes part in
// from its own side, so a pair of uncapped molecules keeps its full weight, the matrix stays
// symmetric, and a capped molecule's own contribution is cap / 2 instead of T / 2.
void capped_pairs(const std::vector<VertexRecord>& rows, const std::vector<size_t>& offsets,
    const std::vector<Edge>& edges, const std::vector<double>& weights, int cap,
    std::mt19937_64& rng, VertexStats& stats, PairReducer::Worker& pairs) {
    const size_t vertices = offsets.size() - 1;
    std::vector<double> molecules(vertices, 0.0), candidates(vertices, 0.0);
    for (size_t i = 0; i < vertices; ++i)
        for (size_t a = offsets[i]; a < offsets[i + 1]; ++a) molecules[i] += rows[a].count;
    std::vector<size_t> start(vertices + 1, 0);
    for (size_t e = 0; e < edges.size(); ++e)
        if (weights[e] > 0) { ++start[edges[e].first + 1]; ++start[edges[e].second + 1]; }
    for (size_t i = 0; i < vertices; ++i) start[i + 1] += start[i];
    std::vector<std::pair<uint32_t, double>> adjacent(start[vertices]);
    {
        std::vector<size_t> next(start.begin(), start.end() - 1);
        for (size_t e = 0; e < edges.size(); ++e) {
            if (!(weights[e] > 0)) continue;
            const auto [i, j] = edges[e];
            adjacent[next[i]++] = {j, weights[e]};
            adjacent[next[j]++] = {i, weights[e]};
        }
    }
    for (size_t i = 0; i < vertices; ++i) {
        candidates[i] = molecules[i] - 1;
        for (size_t k = start[i]; k < start[i + 1]; ++k)
            candidates[i] += adjacent[k].second * molecules[adjacent[k].first];
    }
    const auto exact = [&](size_t i) { return candidates[i] <= cap; };
    for (size_t e = 0; e < edges.size(); ++e) {
        if (!(weights[e] > 0)) continue;
        const auto [i, j] = edges[e];
        const double side = 0.5 * (static_cast<double>(exact(i)) + static_cast<double>(exact(j)));
        if (side == 0) continue;
        for (size_t a = offsets[i]; a < offsets[i + 1]; ++a) {
            for (size_t b = offsets[j]; b < offsets[j + 1]; ++b) {
                const long double combinations = static_cast<long double>(rows[a].count) * rows[b].count;
                stats.spatialMoleculeEdges += side * combinations;
                pairs.add(rows[a].gene, rows[b].gene, weights[e] * side * combinations);
            }
        }
    }
    std::vector<uint32_t> genes;
    std::vector<double> cumulative;
    for (size_t i = 0; i < vertices; ++i) {
        if (exact(i)) {
            for (size_t a = offsets[i]; a < offsets[i + 1]; ++a) {
                for (size_t b = a; b < offsets[i + 1]; ++b) {
                    const long double combinations = static_cast<long double>(rows[a].count) *
                        (a == b ? rows[a].count - 1 : rows[b].count) / (a == b ? 2 : 1);
                    if (combinations == 0) continue;
                    stats.coincidentMoleculeEdges += combinations;
                    pairs.add(rows[a].gene, rows[b].gene, combinations);
                }
            }
            continue;
        }
        // Candidate pool: this vertex's records first (including the drawing molecule itself,
        // rejected below), then the adjacent vertices' records weighted by edge weight.
        genes.clear();
        cumulative.clear();
        double total = 0;
        for (size_t a = offsets[i]; a < offsets[i + 1]; ++a) {
            total += rows[a].count;
            genes.push_back(rows[a].gene);
            cumulative.push_back(total);
        }
        for (size_t k = start[i]; k < start[i + 1]; ++k) {
            const auto [j, weight] = adjacent[k];
            for (size_t b = offsets[j]; b < offsets[j + 1]; ++b) {
                total += weight * rows[b].count;
                genes.push_back(rows[b].gene);
                cumulative.push_back(total);
            }
        }
        std::uniform_real_distribution<double> uniform(0.0, total);
        for (size_t a = offsets[i]; a < offsets[i + 1]; ++a) {
            const size_t self = a - offsets[i];
            const double selfStart = self ? cumulative[self - 1] : 0.0;
            if (rows[a].count > UINT64_MAX / static_cast<uint64_t>(cap))
                error("Co-occurrence partner draw count overflow");
            const uint64_t draws = rows[a].count * static_cast<uint64_t>(cap);
            for (uint64_t d = 0; d < draws; ++d) {
                size_t k;
                double u;
                do {
                    u = uniform(rng);
                    k = std::min<size_t>(std::upper_bound(cumulative.begin(), cumulative.end(), u) - cumulative.begin(),
                        cumulative.size() - 1);
                } while (k == self && u < selfStart + 1.0);
                pairs.add(rows[a].gene, genes[k], 0.5);
            }
            add_count(stats.cappedMolecules, rows[a].count);
            add_count(stats.pairDraws, draws);
        }
    }
}

// Block principal pivoting (Kim & Park 2011) for every row of
// min_X ||A X^T - B^T|| with X >= 0, given gram = A^T A and rhs = B A.
// Rows that share a passive set reuse one Cholesky factorization per round.
// Rows still infeasible after 5K rounds keep their last solution clipped at
// zero; their count is added to `unconverged`. With many topics the rows of a
// round are solved in parallel. Each row's arithmetic is the same either way,
// so the result does not depend on the thread count.
constexpr int kParallelNnlsTopics = 48;

MatrixXd nnls(const MatrixXd& gram, const MatrixXd& rhs, const MatrixXd& warm, uint64_t& unconverged) {
    using Passive = std::vector<Index>;
    using Group = std::pair<const Passive, std::vector<Index>>;
    const Index genes = rhs.rows(), topics = rhs.cols();
    const bool parallel = topics >= kParallelNnlsTopics;
    // Row-major so concurrent rows do not share cache lines.
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> result =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>::Zero(genes, topics);
    std::vector<Passive> sets(genes);
    std::vector<Index> best(genes, topics + 1);
    std::vector<int> retries(genes, 3);
    std::vector<char> again(genes, 0);
    std::vector<Index> pending;
    pending.reserve(genes);
    for (Index gene = 0; gene < genes; ++gene) {
        for (Index k = 0; k < topics; ++k) {
            if (warm(gene, k) > 0) sets[gene].push_back(k);
        }
        pending.push_back(gene);
    }
    // Solve one row on its current passive set and pivot if it is infeasible.
    const auto solveRow = [&](Index gene, const Passive& passive, const Eigen::LLT<MatrixXd>& solve) {
        const Index size = static_cast<Index>(passive.size());
        auto x = result.row(gene);
        x.setZero();
        if (size) {
            VectorXd b(size);
            for (Index j = 0; j < size; ++j) b(j) = rhs(gene, passive[j]);
            const VectorXd values = solve.solve(b);
            if (!values.allFinite()) throw std::runtime_error("Nonfinite co-occurrence NNLS solution");
            for (Index j = 0; j < size; ++j) x(passive[j]) = values(j);
        }
        const VectorXd gradient = gram * x.transpose() - rhs.row(gene).transpose();
        const double xTol = 1e-10 * x.cwiseAbs().maxCoeff();
        const double gTol = 1e-10 * rhs.row(gene).cwiseAbs().maxCoeff();
        Passive violations;
        std::vector<bool> inSet(topics, false);
        for (Index k : passive) inSet[k] = true;
        for (Index k = 0; k < topics; ++k) {
            if (inSet[k] ? x(k) < -xTol : gradient(k) < -gTol) violations.push_back(k);
        }
        if (violations.empty()) {
            x = x.cwiseMax(0);
            again[gene] = 0;
            return;
        }
        const Index count = static_cast<Index>(violations.size());
        if (count < best[gene]) {
            best[gene] = count;
            retries[gene] = 3;
        } else if (retries[gene] > 0) {
            --retries[gene];
        } else {
            violations = {violations.back()};
        }
        for (Index k : violations) inSet[k] = !inSet[k];
        auto& next = sets[gene];
        next.clear();
        for (Index k = 0; k < topics; ++k) {
            if (inSet[k]) next.push_back(k);
        }
        again[gene] = 1;
    };
    const auto solveGroup = [&](const Group& group) {
        const auto& [passive, rows] = group;
        const Index size = static_cast<Index>(passive.size());
        MatrixXd system(size, size);
        for (Index i = 0; i < size; ++i) {
            for (Index j = 0; j < size; ++j) system(i, j) = gram(passive[i], passive[j]);
        }
        Eigen::LLT<MatrixXd> solve;
        if (size) {
            solve.compute(system);
            if (solve.info() != Eigen::Success) throw std::runtime_error("Singular co-occurrence NNLS system");
        }
        if (parallel && rows.size() > 64) {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, rows.size(), 64), [&](const auto& range) {
                for (size_t i = range.begin(); i != range.end(); ++i) solveRow(rows[i], passive, solve);
            });
        } else {
            for (Index gene : rows) solveRow(gene, passive, solve);
        }
    };
    for (Index round = 0; round <= 5 * topics && !pending.empty(); ++round) {
        std::map<Passive, std::vector<Index>> groups;
        for (Index gene : pending) groups[sets[gene]].push_back(gene);
        std::vector<const Group*> order;
        order.reserve(groups.size());
        for (const auto& group : groups) order.push_back(&group);
        if (parallel) {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, order.size()), [&](const auto& range) {
                for (size_t i = range.begin(); i != range.end(); ++i) solveGroup(*order[i]);
            });
        } else {
            for (const Group* group : order) solveGroup(*group);
        }
        pending.clear();
        for (const Group* group : order) {
            for (Index gene : group->second) {
                if (again[gene]) pending.push_back(gene);
            }
        }
    }
    for (Index gene : pending) result.row(gene) = result.row(gene).cwiseMax(0);
    unconverged += pending.size();
    return MatrixXd(result);
}

MatrixXd gaussian(Index rows, Index cols, std::mt19937_64& rng) {
    std::normal_distribution<double> normal;
    MatrixXd matrix(rows, cols);
    for (Index i = 0; i < matrix.size(); ++i) matrix.data()[i] = normal(rng);
    return matrix;
}

MatrixXd orthogonalize(const MatrixXd& matrix) {
    MatrixXd basis(matrix.rows(), matrix.cols());
    const double tolerance = 1e-10 * matrix.colwise().norm().maxCoeff();
    Index accepted = 0;
    for (Index i = 0; i < matrix.cols(); ++i) {
        VectorXd column = matrix.col(i);
        for (int pass = 0; pass < 2; ++pass) {
            for (Index j = 0; j < accepted; ++j) {
                const double projection = basis.col(j).dot(column);
                column.array() -= projection * basis.col(j).array();
            }
        }
        const double norm = column.norm();
        if (norm > tolerance) basis.col(accepted++) = column / norm;
    }
    return basis.leftCols(accepted);
}

MatrixXd centered_samples(const Product& multiply, const MatrixXd& basis, const VectorXd& mean) {
    MatrixXd result = multiply(basis);
    for (Index k = 0; k < basis.cols(); ++k)
        result.col(k).array() -= mean.dot(basis.col(k));
    return result;
}

// Randomized block subspace iteration. Reorthogonalize after each covariance
// product and derive the covariance in the current basis from the centered
// samples directly. This keeps the small eigenproblem positive semidefinite.
MatrixXd whitening(const Product& multiply, Index genes, int topics,
    const VectorXd& mean, std::mt19937_64& rng, Fit& fit) {
    const Index width = std::min<Index>(genes, 3 * static_cast<Index>(topics) + 24);
    constexpr int maxIterations = 80;
    MatrixXd basis = orthogonalize(gaussian(genes, width, rng));
    for (int iteration = 0; iteration <= maxIterations; ++iteration) {
        if (basis.cols() < topics)
            throw std::runtime_error("Co-occurrence covariance rank is smaller than the requested topic count");
        const MatrixXd samples = centered_samples(multiply, basis, mean);
        MatrixXd covarianceImage = multiply(samples) / static_cast<double>(genes);
        for (Index k = 0; k < basis.cols(); ++k)
            covarianceImage.col(k).array() -= mean.array() * (samples.col(k).sum() / genes);
        Eigen::SelfAdjointEigenSolver<MatrixXd> eigen(samples.transpose() * samples / genes);
        if (eigen.info() != Eigen::Success) throw std::runtime_error("Co-occurrence covariance eigensolve failed");
        const auto values = eigen.eigenvalues().tail(topics);
        const auto rotation = eigen.eigenvectors().rightCols(topics);
        const MatrixXd vectors = basis * rotation;
        const MatrixXd residual = covarianceImage * rotation - vectors * values.asDiagonal();
        const double largest = values(topics - 1);
        // Scale by the median kept eigenvalue: the largest is often an outlier
        // (tens of times the median), which would leave weak components loose.
        const double median = topics % 2 ? values(topics / 2) : 0.5 * (values(topics / 2 - 1) + values(topics / 2));
        fit.whiteningResidual = residual.colwise().norm().maxCoeff() / std::max(median, 1e-30);
        // At the iteration cap keep the current eigenpairs; the caller warns.
        fit.whiteningHitCap = iteration == maxIterations && fit.whiteningResidual > 1e-4;
        if (fit.whiteningResidual <= 1e-4 || iteration == maxIterations) {
            if (!(values(0) > largest * 1e-12 && largest > 0))
                throw std::runtime_error("Co-occurrence covariance rank is smaller than the requested topic count");
            return vectors * values.cwiseSqrt().cwiseInverse().asDiagonal();
        }
        basis = orthogonalize(covarianceImage);
    }
    return {};
}

MatrixXd decorrelate(const MatrixXd& rotation) {
    Eigen::SelfAdjointEigenSolver<MatrixXd> eigen(rotation.transpose() * rotation);
    if (eigen.info() != Eigen::Success ||
        !(eigen.eigenvalues()(0) > 1e-14 * eigen.eigenvalues().maxCoeff()))
        throw std::runtime_error("FastICA rotation lost rank");
    return rotation * eigen.eigenvectors()
        * eigen.eigenvalues().cwiseSqrt().cwiseInverse().asDiagonal()
        * eigen.eigenvectors().transpose();
}

} // namespace

void VertexStats::merge(const VertexStats& other) {
    add_count(vertices, other.vertices);
    add_count(candidateEdges, other.candidateEdges);
    add_count(spatialEdges, other.spatialEdges);
    add_count(fallbacks, other.fallbacks);
    spatialMoleculeEdges += other.spatialMoleculeEdges;
    coincidentMoleculeEdges += other.coincidentMoleculeEdges;
    add_count(cappedMolecules, other.cappedMolecules);
    add_count(pairDraws, other.pairDraws);
}

VertexStats accumulate_vertex_pairs(std::vector<VertexRecord>& rows, const VertexOptions& options,
    std::mt19937_64& rng, PairReducer::Worker& pairs) {
    VertexStats stats;
    if (rows.size() >= UINT32_MAX) error("Too many retained records in a single tile");
    std::sort(rows.begin(), rows.end(), [](const VertexRecord& a, const VertexRecord& b) {
        return std::tie(a.xy, a.gene) < std::tie(b.xy, b.gene);
    });
    size_t unique = 0;
    for (const auto row : rows) {
        if (unique && rows[unique - 1].xy == row.xy && rows[unique - 1].gene == row.gene) {
            add_count(rows[unique - 1].count, row.count);
        } else {
            rows[unique++] = row;
        }
    }
    rows.resize(unique);
    std::vector<XY> vertices;
    std::vector<size_t> offsets;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i == 0 || rows[i - 1].xy != rows[i].xy) {
            vertices.push_back(rows[i].xy);
            offsets.push_back(i);
        }
    }
    offsets.push_back(rows.size());
    stats.vertices = vertices.size();
    auto edges = make_edges(vertices, options, stats);
    stats.candidateEdges = edges.size();

    const bool prune = options.graph != VertexGraph::radius;
    std::vector<double> lengths, logs;
    lengths.reserve(edges.size());
    if (prune) logs.reserve(edges.size());
    for (auto [i, j] : edges) {
        const double length = std::hypot(vertices[i][0] - vertices[j][0], vertices[i][1] - vertices[j][1]);
        if (!(length > 0) || !std::isfinite(length)) error("Invalid molecule edge length");
        lengths.push_back(length);
        if (prune) logs.push_back(std::log10(length));
    }
    std::vector<double> weights(edges.size(), 0.0);
    if (!edges.empty()) {
        // Delaunay and kNN edges longer than the bulk are pruned; the radius already bounds edge length.
        double median = 0, cutoff = 0, mad = 0;
        if (prune) {
            median = quantile(logs, 0.5);
            for (double& value : logs) value = std::abs(value - median);
            mad = quantile(logs, 0.5);
            cutoff = median + 2 * 1.4826 * mad;
        }
        std::vector<double> kept;
        kept.reserve(edges.size());
        for (size_t i = 0; i < edges.size(); ++i) {
            const double logLength = prune ? std::log10(lengths[i]) : 0.0;
            if (!prune || (mad == 0 ? logLength <= median : logLength < cutoff)) kept.push_back(lengths[i]);
            else lengths[i] = 0;
        }
        stats.spatialEdges = kept.size();
        const double scale = quantile(kept, 0.3);
        for (size_t e = 0; e < edges.size(); ++e)
            if (lengths[e] != 0) weights[e] = scale / std::max(scale, lengths[e]);
    }
    if (options.pairCap > 0) {
        capped_pairs(rows, offsets, edges, weights, options.pairCap, rng, stats, pairs);
        return stats;
    }
    for (size_t e = 0; e < edges.size(); ++e) {
        if (lengths[e] == 0) continue;
        auto [i, j] = edges[e];
        const double weight = weights[e];
        for (size_t a = offsets[i]; a < offsets[i + 1]; ++a) {
            for (size_t b = offsets[j]; b < offsets[j + 1]; ++b) {
                const long double combinations = static_cast<long double>(rows[a].count) * rows[b].count;
                stats.spatialMoleculeEdges += combinations;
                pairs.add(rows[a].gene, rows[b].gene, weight * combinations);
            }
        }
    }
    for (size_t i = 0; i < vertices.size(); ++i) {
        for (size_t a = offsets[i]; a < offsets[i + 1]; ++a) {
            for (size_t b = a; b < offsets[i + 1]; ++b) {
                const long double combinations = static_cast<long double>(rows[a].count) *
                    (a == b ? rows[a].count - 1 : rows[b].count) / (a == b ? 2 : 1);
                if (combinations == 0) continue;
                stats.coincidentMoleculeEdges += combinations;
                pairs.add(rows[a].gene, rows[b].gene, combinations);
            }
        }
    }
    return stats;
}

Fit nmf(const Product& multiply, Index genes, int topics, double maxValue,
    double sum, double squaredNorm, const VectorXd& scale,
    double tolerance, int maxIterations, std::mt19937_64& rng) {
    Fit fit;
    MatrixXd h(genes, topics);
    std::uniform_real_distribution<double> uniform(0, 2 * std::sqrt(sum / genes / genes / topics));
    for (Index i = 0; i < h.size(); ++i) h.data()[i] = uniform(rng);
    MatrixXd w = h, ch = multiply(h);
    const MatrixXd penalty = maxValue * maxValue * MatrixXd::Identity(topics, topics);
    Eigen::VectorXd history(6);
    auto residual = [&] {
        const double error = squaredNorm - 2 * (h.array() * ch.array()).sum()
            + (h.transpose() * h).squaredNorm();
        return std::sqrt(std::max(0.0, error) / squaredNorm);
    };
    history(0) = residual();
    double best = std::numeric_limits<double>::infinity();
    MatrixXd bestH;
    bool converged = false;
    for (int step = 1; step <= maxIterations; ++step) {
        w = nnls(h.transpose() * h + penalty, ch + maxValue * maxValue * h, w, fit.nnlsUnconverged);
        h = nnls(w.transpose() * w + penalty, multiply(w) + maxValue * maxValue * w, h, fit.nnlsUnconverged);
        // Reciprocal rescaling preserves WH^T and minimizes the symmetry
        // penalty along each component's scale direction.
        for (int k = 0; k < topics; ++k) {
            const double wn = w.col(k).norm(), hn = h.col(k).norm();
            if (wn > 0 && hn > 0) {
                const double balance = std::sqrt(hn / wn);
                w.col(k) *= balance;
                h.col(k) /= balance;
            }
        }
        ch = multiply(h);
        const double current = residual();
        if (!std::isfinite(current)) throw std::runtime_error("Nonfinite symmetric NMF residual");
        if (current < best) {
            best = current;
            bestH = h;
        }
        fit.iterations = step;
        if (step >= 5) {
            const double previous = history((step - 5) % 6);
            if (std::abs(previous - current) <= tolerance * std::max(previous, 1e-15)) {
                converged = true;
                break;
            }
        }
        history(step % 6) = current;
    }
    fit.hitCap = !converged;
    fit.residual = best;
    fit.profiles = scale.asDiagonal() * bestH;
    return fit;
}

Fit ica(const Product& multiply, Index genes, int topics, double tolerance,
    int maxIterations, std::mt19937_64& rng) {
    if (topics >= genes) throw std::runtime_error("FastICA needs more active genes than topics");
    const VectorXd mean = multiply(MatrixXd::Ones(genes, 1)).col(0) / genes;
    Fit fit;
    const MatrixXd white = whitening(multiply, genes, topics, mean, rng, fit);
    const MatrixXd z = centered_samples(multiply, white, mean);
    const MatrixXd whitenedCovariance = z.transpose() * z / genes;
    if ((whitenedCovariance - MatrixXd::Identity(topics, topics)).cwiseAbs().maxCoeff() > 1e-6)
        throw std::runtime_error("FastICA whitened covariance differs from identity");
    MatrixXd rotation = orthogonalize(gaussian(topics, topics, rng));
    if (rotation.cols() != topics) throw std::runtime_error("FastICA starting rotation lost rank");
    for (int step = 1; step <= maxIterations; ++step) {
        MatrixXd response = (z * rotation).array().tanh();
        const VectorXd derivative = (1 - response.array().square()).colwise().mean();
        MatrixXd next = decorrelate(z.transpose() * response / genes - rotation * derivative.asDiagonal());
        fit.residual = (1 - (rotation.transpose() * next).diagonal().array().abs()).abs().maxCoeff();
        rotation.swap(next);
        fit.iterations = step;
        if (fit.residual < tolerance) break;
    }
    fit.hitCap = fit.residual >= tolerance;
    const MatrixXd signedProfiles = white * rotation;
    fit.profiles = signedProfiles.cwiseAbs();
    fit.minorityMass.resize(topics);
    for (int k = 0; k < topics; ++k) {
        const double mass = fit.profiles.col(k).sum();
        fit.minorityMass(k) = 0.5 * (1 - std::abs(signedProfiles.col(k).sum()) / mass);
    }
    return fit;
}

VectorXd topic_abundance(const MatrixXd& profiles, const VectorXd& weights, const VectorXd& counts) {
    const VectorXd mixture = profiles * weights;
    VectorXd ratio(counts.size());
    for (Index g = 0; g < counts.size(); ++g) ratio(g) = mixture(g) > 0 ? counts(g) / mixture(g) : 0;
    return weights.cwiseProduct(profiles.transpose() * ratio);
}

} // namespace cooc_init
