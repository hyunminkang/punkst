#include "cooc_init.hpp"
#include "cooc_pixel.hpp"
#include "punkst.h"
#include "tile_io.hpp"
#include "tile_work.hpp"

#include <json.hpp>

#include <iomanip>
#include <limits>
#include <mutex>

namespace {
using Eigen::Index;
using Eigen::MatrixXd;
using Json = nlohmann::json;
namespace fs = std::filesystem;
using cooc_init::CoOccurrence;
using cooc_init::PairReducer;

struct Options {
    std::string input, index, features, out, tempDir;
    std::string graph = "delaunay", method = "nmf";
    int x = 0, y = 1, feature = 2, count = -1, topics = 0, threads = 1;
    int seed = 1, denseGenes = 5500, nmfIterations = 100, icaIterations = 1000;
    // densityCap < 0 selects the graph's default: 5 for delaunay/knn/radius, 0 (no thinning) for pixel.
    double densityCap = -1, pseudocount = 10, nmfTolerance = 1e-3, icaTolerance = 1e-5, maxRamGb = 0;
    cooc_init::VertexOptions vertex;
    cooc_init::PixelOptions pixel;
    bool writePairs = false;

    bool pixelGraph() const { return graph == "pixel"; }
    double resolvedDensityCap() const { return densityCap >= 0 ? densityCap : (pixelGraph() ? 0 : 5); }
};

struct Features {
    std::vector<std::string> names;
    std::vector<double> counts;
    std::unordered_map<std::string, uint32_t> ids;
    double total = 0;
};

Features read_features(const std::string& path) {
    Features result;
    TextLineReader reader(path, true);
    std::vector<std::string> fields;
    for (std::string line; reader.getline(line);) {
        if (line.empty() || line.front() == '#') continue;
        split(fields, "\t", line);
        double count = 0;
        if (fields.size() < 2 || fields[0].empty() || !str2num(fields[1], count) ||
            !std::isfinite(count) || count < 0)
            error("Invalid feature name or molecule total in %s: %s", path.c_str(), line.c_str());
        if (result.names.size() >= INT32_MAX) error("Too many features");
        if (!result.ids.emplace(fields[0], result.names.size()).second)
            error("Duplicate feature in %s: %s", path.c_str(), fields[0].c_str());
        result.names.push_back(fields[0]);
        result.counts.push_back(count);
        result.total += count;
    }
    if (!(result.total > 0) || !std::isfinite(result.total)) error("Feature count total must be finite and positive");
    return result;
}

void add_count(uint64_t& total, uint64_t count) {
    if (UINT64_MAX - total < count) error("Co-occurrence count overflow");
    total += count;
}

struct Stats {
    uint64_t records = 0, eligible = 0, sampled = 0;
    cooc_init::VertexStats vertex;
    cooc_init::PixelStats pixel;

    void merge(const Stats& other) {
        vertex.merge(other.vertex);
        pixel.merge(other.pixel);
        add_count(records, other.records);
        add_count(eligible, other.eligible);
        add_count(sampled, other.sampled);
    }
};

bool is_molecule_row(const std::string& line) {
    return !line.empty() && !is_comment_line(line);
}

uint64_t tile_span(const IndexEntryF& tile) {
    return tile.ed > tile.st ? tile.ed - tile.st : 0;
}

struct TextIndexSample {
    size_t tile;
    uint64_t records;
    long double bytesPerRecord;
};

std::optional<TextIndexSample> sample_text_index(const std::string& input,
    const std::vector<IndexEntryF>& tiles) {
    const auto tile = std::max_element(tiles.begin(), tiles.end(), [](const auto& a, const auto& b) {
        return tile_span(a) < tile_span(b);
    });
    const uint64_t bytes = tile_span(*tile);
    if (bytes == 0) return std::nullopt;
    BoundedReadline reader(input, tile->st, tile->ed, true);
    uint64_t records = 0;
    for (std::string line; reader.next(line);) {
        if (is_molecule_row(line)) ++records;
    }
    if (records == 0) return std::nullopt;
    return TextIndexSample{static_cast<size_t>(tile - tiles.begin()), records,
        static_cast<long double>(bytes) / records};
}

// Read one tile's records, thin them, and pass (x, y, gene rank, retained count) to sink.
template<class Sink>
void read_tile_rows(const Options& options, const Features& features, const std::vector<uint32_t>& rank,
    const IndexHeader& header, const IndexEntryF& tile, double probability, std::mt19937_64& rng,
    Stats& stats, Sink&& sink) {
    BoundedReadline reader(options.input, tile.st, tile.ed, true);
    const size_t fieldCount = 1 + static_cast<size_t>(
        std::max({options.x, options.y, options.feature, options.count}));
    std::vector<std::string> fields;
    for (std::string line; reader.next(line);) {
        if (!is_molecule_row(line)) continue;
        ++stats.records;
        split(fields, "\t", line, fieldCount, true, false, true);
        if (fields.size() < fieldCount) error("Too few columns in indexed molecule TSV");
        const auto feature = features.ids.find(fields[options.feature]);
        if (feature == features.ids.end()) continue;
        int64_t count = 1;
        if (options.count >= 0 && (!str2int64(fields[options.count], count) || count <= 0))
            error("Expected a positive integer molecule count in indexed TSV");
        add_count(stats.eligible, count);
        const uint64_t retained = probability == 1 ? count :
            std::binomial_distribution<int64_t>(count, probability)(rng);
        if (!retained) continue;
        double x, y;
        if (!str2num(fields[options.x], x) || !str2num(fields[options.y], y))
            error("Invalid XY coordinate in indexed molecule TSV");
        std::tie(x, y) = native_indexed_xy(header.mode, header.pixelResolution, x, y);
        if (!std::isfinite(x) || !std::isfinite(y)) error("Nonfinite XY coordinate in indexed molecule TSV");
        sink(x, y, rank[feature->second], retained);
        add_count(stats.sampled, retained);
    }
}

Stats process_tile(const Options& options, const Features& features, const std::vector<uint32_t>& rank,
    const IndexHeader& header, const IndexEntryF& tile, double probability, PairReducer::Worker& pairs) {
    Stats stats;
    std::seed_seq seed{static_cast<uint32_t>(options.seed),
        static_cast<uint32_t>(tile.row), static_cast<uint32_t>(tile.col)};
    std::mt19937_64 rng(seed);
    if (options.pixelGraph()) {
        std::vector<cooc_init::PixelRecord> records;
        const double size = options.pixel.size;
        read_tile_rows(options, features, rank, header, tile, probability, rng, stats,
            [&](double x, double y, uint32_t gene, uint64_t count) {
                const double bx = std::floor(x / size), by = std::floor(y / size);
                if (!(bx >= INT32_MIN && bx <= INT32_MAX && by >= INT32_MIN && by <= INT32_MAX))
                    error("Pixel index out of range; increase --cooc-pixel-size");
                if (count > UINT32_MAX) error("Molecule count above 2^32 in one record");
                records.push_back({static_cast<int32_t>(bx), static_cast<int32_t>(by), gene,
                    static_cast<uint32_t>(count), cooc_init::coordinate_hash(x, y)});
            });
        stats.pixel = cooc_init::accumulate_pixel_pairs(records, options.pixel, rng, pairs);
        return stats;
    }
    std::vector<cooc_init::VertexRecord> rows;
    read_tile_rows(options, features, rank, header, tile, probability, rng, stats,
        [&](double x, double y, uint32_t gene, uint64_t count) { rows.push_back({{x, y}, gene, count}); });
    stats.vertex = cooc_init::accumulate_vertex_pairs(rows, options.vertex, rng, pairs);
    return stats;
}

class Phase {
public:
    Phase(Json& diagnostics, const char* name)
        : diagnostics_(diagnostics), name_(name), start_(std::chrono::steady_clock::now()),
          sampler_([this] {
              std::unique_lock<std::mutex> lock(mutex_);
              do {
                  peak_ = std::max(peak_, process_rss_bytes().value_or(0));
              } while (!finished_.wait_for(lock, std::chrono::milliseconds(100), [&] { return stop_; }));
          }) {}

    ~Phase() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        finished_.notify_one();
        sampler_.join();
        peak_ = std::max(peak_, process_rss_bytes().value_or(0));
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start_;
        diagnostics_[name_] = {{"seconds", elapsed.count()},
            {"sampled_peak_rss_bytes", peak_ ? Json(peak_) : Json(nullptr)}};
    }

private:
    Json& diagnostics_;
    const char* name_;
    std::chrono::steady_clock::time_point start_;
    std::mutex mutex_;
    std::condition_variable finished_;
    bool stop_ = false;
    uint64_t peak_ = 0;
    std::thread sampler_;
};

int run(const Options& options) {
    const fs::path modelOut = options.out + ".model.tsv", reportOut = options.out + ".json";
    const fs::path pairsOut = options.out + ".pairs.tsv";
    std::vector<fs::path> outputs{modelOut, reportOut};
    if (options.writePairs) outputs.push_back(pairsOut);
    for (const auto& output : outputs) {
        if (fs::is_directory(output)) error("Co-occurrence output is a directory: %s", output.c_str());
        for (const auto& input : {options.input, options.index, options.features}) {
            if (fs::weakly_canonical(output) == fs::weakly_canonical(input) ||
                (fs::exists(output) && fs::exists(input) && fs::equivalent(output, input)))
                error("Co-occurrence output would overwrite an input file: %s", input.c_str());
        }
    }
    const auto features = read_features(options.features);
    if (static_cast<size_t>(options.topics) > features.names.size())
        error("Requested more topics than listed features");
    const auto index = loadTileIndexData(options.index);
    const auto& h = index.header;
    if (h.tileSize <= 0 || index.entries.empty() || (h.mode & 0x9u))
        error("cooc-init requires a nonempty regular-grid TSV index");
    if ((h.mode & 2u) && (!(h.pixelResolution > 0) || !std::isfinite(h.pixelResolution)))
        error("Invalid indexed coordinate scale");
    std::vector<std::pair<int32_t, int32_t>> keys;
    keys.reserve(index.entries.size());
    for (const auto& tile : index.entries) {
        if (tile.row == INT32_MIN || tile.col == INT32_MIN)
            error("cooc-init requires indexed tile row and column IDs");
        keys.emplace_back(tile.row, tile.col);
    }
    std::sort(keys.begin(), keys.end());
    if (std::adjacent_find(keys.begin(), keys.end()) != keys.end()) error("Duplicate indexed tile");
    const double area = static_cast<double>(index.entries.size()) * h.tileSize * h.tileSize;
    const double density = features.total / area;
    const double densityCap = options.resolvedDensityCap();
    const double probability = densityCap > 0 ? std::min(1.0, densityCap / density) : 1;
    double denseCells = 0;
    if (options.pixelGraph()) {
        const double tileSize = h.tileSize * ((h.mode & 2u) ? h.pixelResolution : 1.0);
        const double ratio = tileSize / options.pixel.size;
        if (std::abs(ratio - std::round(ratio)) > 1e-6 * ratio)
            warning("Tile size %g is not a multiple of --cooc-pixel-size %g; pixels on tile edges are split between tiles",
                tileSize, options.pixel.size);
        denseCells = (std::ceil(ratio) + 2) * (std::ceil(ratio) + 2);
    }
    // Edges per vertex for the memory estimate. A radius graph has at most as many neighbors as
    // retained molecules within the radius.
    const long double neighbors = options.graph == "radius" ? std::clamp<long double>(
        3.14159265358979L * options.vertex.radius * options.vertex.radius * density * probability, 1.0L, 1024.0L) : options.vertex.knn;
    uint64_t ram = static_cast<uint64_t>(static_cast<long double>(options.maxRamGb) * 1e9L);
    std::optional<TextIndexSample> sample;
    if (ram && index.isTextIndex) {
        sample = sample_text_index(options.input, index.entries);
        if (!sample) {
            warning("RAM estimation is unavailable because the largest text-index tile has no records. Continuing with --max-ram-gb disabled");
            ram = 0;
        }
    }
    const fs::path prefix(options.out);
    const fs::path outputParent = prefix.has_parent_path() ? prefix.parent_path() : fs::path(".");
    const auto ranking = cooc_init::rank_features(features.counts);
    const uint32_t leading = static_cast<uint32_t>(
        std::min<size_t>(features.names.size(), static_cast<size_t>(options.denseGenes)));
    const long double leadingBytes = static_cast<long double>(leading) * leading * sizeof(double);
    if (ram && leadingBytes > ram)
        error("Dense co-occurrence block needs %.2Lf GB, above --max-ram-gb; lower --cooc-dense-max-genes",
            leadingBytes / 1e9L);
    PairReducer reducer(leading);
    ScopedTempDir scratch(options.tempDir.empty() ? outputParent : fs::path(options.tempDir));
    Stats stats;
    uint64_t scratchRecords = 0;
    Json phases;
    fs::path matrixPath;
    {
        Phase phase(phases, "graph_and_pair_reduction");
        const int threads = static_cast<int>(std::min<size_t>(options.threads, index.entries.size()));
        TileWorkScheduler scheduler(threads, ram);
        std::vector<PairReducer::Worker> workers;
        workers.reserve(threads);
        for (int i = 0; i < threads; ++i)
            workers.emplace_back(scratch.path / ("worker-" + std::to_string(i)), reducer);
        std::vector<Stats> partials(threads);
        scheduler.run(index.entries.size(), "Co-occurrence graph",
            [&](size_t job) {
                // Counted rows may survive thinning with probability greater than the
                // per-molecule rate, so use the full indexed row count for those.
                const double rowFraction = options.count >= 0 ? 1 : probability;
                const auto& tile = index.entries[job];
                long double records = tile.n;
                if (sample) {
                    records = job == sample->tile ? static_cast<long double>(sample->records) :
                        std::ceil(tile_span(tile) / sample->bytesPerRecord);
                }
                // Pixel records are copied once for grouping, plus merged gene items
                // and a dense cell -> pixel lookup over the tile's bin grid.
                const long double perRecord = options.pixelGraph() ? 64.0L :
                    std::max(384.0L, 256.0L + 16.0L * neighbors);
                const long double lookup = options.pixelGraph() ?
                    4.0L * std::min<long double>(denseCells, 1u << 26) : 0;
                const long double estimate = 8 * 1024 * 1024 + PairReducer::workerBufferBytes()
                    + records * rowFraction * perRecord + lookup;
                return tile_memory_bytes(estimate);
            },
            [&](size_t job, size_t slot) {
                partials[slot].merge(process_tile(options, features, ranking.rank, h, index.entries[job],
                    probability, workers[slot]));
            });
        for (const Stats& partial : partials) stats.merge(partial);
        matrixPath = reducer.finish(workers, scratch.path, scratchRecords);
    }
    if (stats.vertex.fallbacks) warning("Used kNN fallback on %" PRIu64 " tiles", stats.vertex.fallbacks);
    if (options.pixelGraph() && stats.pixel.unbalancedMolecules) {
        // A few lone molecules in unbalanceable neighborhoods are expected; flag only a visible share.
        const double share = static_cast<double>(stats.pixel.unbalancedMolecules) /
            std::max<uint64_t>(1, stats.pixel.molecules - stats.pixel.isolatedMolecules);
        const char* message =
            "Pixel weight balancing left %" PRIu64 " molecules (%.2g%%) more than %.0f%% from unit weight";
        const double tolerance = 100 * options.pixel.unbalancedThreshold;
        if (share > 1e-3) warning(message, stats.pixel.unbalancedMolecules, 100 * share, tolerance);
        else notice(message, stats.pixel.unbalancedMolecules, 100 * share, tolerance);
    }
    ScopedTempDir staged(outputParent);
    if (options.writePairs)
        reducer.write_pairs(matrixPath, ranking, features.names, staged.path / "pairs.tsv");
    CoOccurrence matrix;
    {
        Phase phase(phases, "matrix");
        const long double solverWidth = options.method == "ica" ? 3.0L * options.topics + 24 : options.topics;
        matrix = reducer.build(matrixPath, ranking, stats.sampled, options.pseudocount,
            options.topics, solverWidth, ram);
    }
    cooc_init::Fit fit;
    Eigen::RowVectorXd mass; // per-topic profile sums before normalization (NMF factor scale)
    {
        Phase phase(phases, "factorization");
        tbb::task_arena arena(options.threads);
        std::mt19937_64 rng(options.seed);
        const cooc_init::Product multiply = [&](const MatrixXd& input) { return matrix.multiply(input, arena); };
        // Run inside the arena so parallel NNLS (many topics) honors --threads.
        arena.execute([&] {
            if (options.method == "nmf") {
                fit = cooc_init::nmf(multiply, matrix.scale.size(), options.topics, matrix.maxValue,
                    matrix.sum, matrix.squaredNorm, matrix.scale, options.nmfTolerance,
                    options.nmfIterations, rng);
            } else {
                fit = cooc_init::ica(multiply, matrix.scale.size(), options.topics,
                    options.icaTolerance, options.icaIterations, rng);
            }
        });
        mass = fit.profiles.colwise().sum();
        if (!fit.profiles.allFinite() || !mass.allFinite() || (mass.array() <= 0).any())
            error("Co-occurrence factorization produced an invalid or collapsed topic");
        fit.profiles.array().rowwise() /= mass.array();
    }
    // Scale each topic by its estimated number of molecules rather than giving all
    // topics the same mass, so the prior does not overstate rare topics. NMF
    // profiles carry the factor scale; ICA profiles do not, so ICA weighs topics equally.
    Eigen::VectorXd abundance;
    {
        Eigen::VectorXd counts = Eigen::VectorXd::Zero(fit.profiles.rows());
        for (size_t i = 0; i < features.names.size(); ++i)
            if (matrix.featureToRow[i] >= 0) counts(matrix.featureToRow[i]) = features.counts[i];
        const Eigen::VectorXd weights = options.method == "nmf" ?
            Eigen::VectorXd(mass.transpose().array().square()) : Eigen::VectorXd::Ones(options.topics);
        abundance = cooc_init::topic_abundance(fit.profiles, weights, counts);
        if (!(abundance.sum() > 0) || !abundance.allFinite()) error("Could not estimate topic abundances");
        abundance *= features.total / abundance.sum();
    }
    if (fit.whiteningHitCap) warning("Co-occurrence ICA whitening reached its iteration cap (relative residual %.3g)", fit.whiteningResidual);
    if (fit.hitCap) warning("Co-occurrence %s reached its iteration cap", options.method.c_str());
    if (fit.nnlsUnconverged)
        warning("Co-occurrence NMF kept clipped solutions for %" PRIu64 " unconverged NNLS rows", fit.nnlsUnconverged);

    std::vector<double> minority;
    for (Index k = 0; k < fit.minorityMass.size(); ++k) minority.push_back(fit.minorityMass(k));
    const bool pixelMode = options.pixelGraph();
    // Vertex-graph statistics do not apply to the pixel graph, and vice versa.
    const auto vertexOnly = [&](Json value) { return pixelMode ? Json(nullptr) : value; };
    Json pixel = nullptr;
    if (pixelMode) {
        const auto& p = stats.pixel;
        const long double weight = p.withinWeight + p.neighborWeight;
        const auto fraction = [](long double part, long double whole) {
            return whole > 0 ? static_cast<double>(part / whole) : 0.0;
        };
        pixel = {{"size", options.pixel.size}, {"min_molecules", options.pixel.minMolecules},
            {"max_partners", options.pixel.maxPartners}, {"occupied_pixels", p.pixels},
            {"molecules_per_pixel", {{"mean", fraction(p.molecules, p.pixels)},
                {"p10", p.quantile(0.1)}, {"p50", p.quantile(0.5)}, {"p90", p.quantile(0.9)}}},
            {"multiple_coordinate_pixel_fraction", fraction(p.multiCoordinatePixels, p.pixels)},
            {"sparse_molecule_fraction", fraction(p.sparseMolecules, p.molecules)},
            {"neighbor_edges", p.neighborEdges},
            {"within_weight_fraction", fraction(p.withinWeight, weight)},
            {"neighbor_weight_fraction", fraction(p.neighborWeight, weight)},
            {"paired_molecule_weight", static_cast<double>(weight)},
            {"isolated_molecules", p.isolatedMolecules},
            {"approximated_pixel_fraction", fraction(p.approximatedPixels, p.pixels)},
            {"pair_additions", p.pairAdditions}, {"sorted_tiles", p.sortedTiles},
            {"balance_max_iterations", p.balanceIterations}, {"balance_max_residual", p.balanceResidual},
            {"balance_mean_deviation", fraction(p.balanceDeviation, p.balancedMolecules)},
            {"unbalanced_molecules", p.unbalancedMolecules}};
    }
    const Json diagnostics{
        {"method", options.method}, {"graph", options.graph}, {"seed", options.seed},
        {"tiles", index.entries.size()}, {"features", features.names.size()},
        {"topics", options.topics}, {"estimated_molecules", features.total},
        {"eligible_molecules", stats.eligible}, {"retained_molecules", stats.sampled},
        {"indexed_records_read", stats.records}, {"estimated_density", density},
        {"density_cap", densityCap},
        {"retention_probability", probability}, {"unique_vertices", vertexOnly(stats.vertex.vertices)},
        {"candidate_vertex_edges", vertexOnly(stats.vertex.candidateEdges)},
        {"kept_vertex_edges", vertexOnly(stats.vertex.spatialEdges)},
        {"spatial_molecule_edges", vertexOnly(static_cast<double>(stats.vertex.spatialMoleculeEdges))},
        {"coincident_molecule_edges", vertexOnly(static_cast<double>(stats.vertex.coincidentMoleculeEdges))},
        {"radius", options.graph == "radius" ? Json(options.vertex.radius) : Json(nullptr)},
        {"pair_cap", vertexOnly(options.vertex.pairCap)}, {"capped_molecules", vertexOnly(stats.vertex.cappedMolecules)},
        {"pair_draws", vertexOnly(stats.vertex.pairDraws)},
        {"fallback_tiles", vertexOnly(stats.vertex.fallbacks)}, {"pixel", pixel}, {"matrix_nnz", matrix.nnz},
        {"active_features", matrix.scale.size()}, {"dense_features", matrix.denseFeatures()}, {"s0", matrix.s0},
        {"scratch_pair_records", scratchRecords},
        {"iterations", fit.iterations}, {"residual", fit.residual}, {"hit_iteration_cap", fit.hitCap},
        {"nnls_unconverged_rows", options.method == "nmf" ? Json(fit.nnlsUnconverged) : Json(nullptr)},
        {"residual_kind", options.method == "nmf" ? "relative_symmetric_frobenius" : "rotation_change"},
        {"minority_sign_mass", minority}, {"stages", phases},
        {"whitening_residual", options.method == "ica" ? Json(fit.whiteningResidual) : Json(nullptr)},
        {"whitening_hit_iteration_cap", fit.whiteningHitCap},
        {"topic_shares", [&] {
            std::vector<double> shares(abundance.size());
            for (Eigen::Index k = 0; k < abundance.size(); ++k) shares[k] = abundance(k) / features.total;
            return shares;
        }()}
    };

    std::ofstream model(staged.path / "model.tsv");
    model << "Feature";
    for (int k = 0; k < options.topics; ++k) model << '\t' << k;
    model << '\n' << std::setprecision(17);
    for (size_t i = 0; i < features.names.size(); ++i) {
        model << features.names[i];
        const int row = matrix.featureToRow[i];
        for (int k = 0; k < options.topics; ++k) {
            const double value = row < 0 ? 0 : fit.profiles(row, k) * abundance(k);
            model << '\t' << std::max(1e-3, value);
        }
        model << '\n';
    }
    model.close();
    std::ofstream report(staged.path / "diagnostics.json");
    report << diagnostics.dump(2) << '\n';
    report.close();
    if (!model || !report) error("Could not write co-occurrence model or diagnostics");
    fs::rename(staged.path / "diagnostics.json", reportOut);
    if (options.writePairs) fs::rename(staged.path / "pairs.tsv", pairsOut);
    fs::rename(staged.path / "model.tsv", modelOut);
    return 0;
}
} // namespace

int32_t cmdCoocInit(int32_t argc, char** argv) {
    Options o;
    ParamList args;
    args.add_option("in-tsv", "Molecule-level tiled TSV", o.input, true)
        .add_option("in-index", "Regular-grid tiles index", o.index, true)
        .add_option("features", "Ordered feature names and raw molecule totals in columns 1 and 2", o.features, true)
        .add_option("n-topics", "Number of initial topic profiles", o.topics, true)
        .add_option("out-prefix", "Output prefix for .model.tsv and .json", o.out, true)
        .add_option("icol-x", "X column (0-based)", o.x)
        .add_option("icol-y", "Y column (0-based)", o.y)
        .add_option("icol-feature", "Feature column (0-based)", o.feature)
        .add_option("icol-int", "Positive integer count column (0-based, -1 for one molecule per row)", o.count)
        .add_option("cooc-method", "Factorization: nmf or ica", o.method)
        .add_option("cooc-graph", "Tile graph: delaunay, knn, radius, or pixel (grid platforms)", o.graph)
        .add_option("cooc-knn", "Neighbors per vertex for kNN and Delaunay fallback", o.vertex.knn)
        .add_option("cooc-radius", "Neighbor radius for --cooc-graph radius (coordinate units)", o.vertex.radius)
        .add_option("cooc-pair-cap", "Partners per molecule for delaunay, knn and radius graphs: molecules with more candidates (same and adjacent locations) pair with this many random ones (default 0: all pairs)", o.vertex.pairCap)
        .add_option("cooc-density-cap", "Estimated molecules per square micron (0 disables thinning; default 5, or 0 for pixel)", o.densityCap)
        .add_option("cooc-pixel-size", "Pixel side length for --cooc-graph pixel (coordinate units)", o.pixel.size)
        .add_option("cooc-pixel-min-molecules", "Pixels with fewer molecules also pair with their 8 neighbors (0 disables)", o.pixel.minMolecules)
        .add_option("cooc-pixel-max-partners", "Cap on in-pixel partners per molecule via one random order; odd values round up to even (default 6; 0 enumerates all pairs)", o.pixel.maxPartners)
        .add_option("cooc-write-pairs", "Also write the unnormalized pair matrix to <out-prefix>.pairs.tsv", o.writePairs)
        .add_option("cooc-dense-max-genes", "Maximum genes in the dense block (0 uses sparse storage)", o.denseGenes)
        .add_option("cooc-pseudocount", "Degree regularization in molecule units", o.pseudocount)
        .add_option("cooc-nmf-tol", "Symmetric NMF relative improvement tolerance", o.nmfTolerance)
        .add_option("cooc-nmf-max-iter", "Symmetric NMF iteration cap", o.nmfIterations)
        .add_option("cooc-ica-tol", "FastICA rotation tolerance", o.icaTolerance)
        .add_option("cooc-ica-max-iter", "FastICA rotation iteration cap", o.icaIterations)
        .add_option("seed", "Sampling and factorization seed", o.seed)
        .add_option("threads", "Tile and matrix worker count", o.threads)
        .add_option("temp-dir", "Scratch base directory (default: output parent)", o.tempDir)
        .add_option("max-ram-gb", "Best-effort RAM target in decimal GB (0 disables)", o.maxRamGb);
    try {
        args.readArgs(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        args.print_help_noexit();
        return 1;
    }
    if (o.method != "nmf" && o.method != "ica") error("--cooc-method must be nmf or ica");
    if (o.graph != "delaunay" && o.graph != "knn" && o.graph != "radius" && o.graph != "pixel")
        error("--cooc-graph must be delaunay, knn, radius, or pixel");
    if (o.graph == "knn") o.vertex.graph = cooc_init::VertexGraph::knn;
    if (o.graph == "radius") o.vertex.graph = cooc_init::VertexGraph::radius;
    if (o.graph == "radius" && !(o.vertex.radius > 0 && std::isfinite(o.vertex.radius)))
        error("--cooc-graph radius requires a positive --cooc-radius");
    if (o.vertex.pairCap < 0) error("--cooc-pair-cap must be nonnegative");
    if (o.vertex.pairCap > 0 && o.pixelGraph())
        error("--cooc-pair-cap applies to delaunay, knn and radius graphs; use --cooc-pixel-max-partners with pixel");
    if (o.pixelGraph() && !(o.pixel.size > 0 && std::isfinite(o.pixel.size)))
        error("--cooc-graph pixel requires a positive --cooc-pixel-size");
    if (o.pixel.minMolecules < 0) error("--cooc-pixel-min-molecules must be nonnegative");
    constexpr int maxPixelPartners = std::numeric_limits<int>::max() - 1;
    if (o.pixel.maxPartners < 0 || o.pixel.maxPartners > maxPixelPartners)
        error("--cooc-pixel-max-partners must be between 0 and %d", maxPixelPartners);
    if (o.x < 0 || o.y < 0 || o.feature < 0 || o.count < -1)
        error("Invalid molecule TSV column index");
    if (o.topics <= 0 || o.threads <= 0 || o.vertex.knn <= 0 || o.denseGenes < 0 ||
        o.nmfIterations <= 0 || o.icaIterations <= 0)
        error("Invalid cooc-init topic, thread, neighbor, storage, or iteration count");
    if (!std::isfinite(o.densityCap) ||
        !std::isfinite(o.pseudocount) || o.pseudocount < 0 ||
        !std::isfinite(o.nmfTolerance) || o.nmfTolerance <= 0 ||
        !std::isfinite(o.icaTolerance) || o.icaTolerance <= 0 ||
        !std::isfinite(o.maxRamGb) || o.maxRamGb < 0 ||
        static_cast<long double>(o.maxRamGb) * 1e9L >= 0x1p64L)
        error("Invalid cooc-init density, pseudocount, tolerance, or RAM target");
    return run(o);
}
