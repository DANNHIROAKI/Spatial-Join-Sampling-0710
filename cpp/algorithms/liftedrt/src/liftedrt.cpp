#include "liftedrt.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace liftedrt {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::invalid_argument("LiftedRT: " + msg);
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char* what) {
    if (std::numeric_limits<std::uint64_t>::max() - a < b) {
        throw std::overflow_error(std::string("LiftedRT: uint64 overflow while summing ") + what);
    }
    return a + b;
}

void validate_boxes(const std::vector<Box>& r_boxes,
                    const std::vector<Box>& s_boxes,
                    bool do_validate,
                    std::size_t& dimension_out) {
    if (r_boxes.empty() && s_boxes.empty()) {
        dimension_out = 1; // harmless convention for empty input
        return;
    }

    const Box* first = nullptr;
    if (!r_boxes.empty()) first = &r_boxes.front();
    else first = &s_boxes.front();

    if (first->low.empty() || first->low.size() != first->high.size()) {
        fail("boxes must have dimension d >= 1 and low/high of equal length");
    }
    const std::size_t dim = first->low.size();
    dimension_out = dim;

    if (!do_validate) return;

    auto check_one = [dim](const Box& b, const char* side_name) {
        if (b.low.size() != dim || b.high.size() != dim) {
            fail(std::string("all boxes on both sides must have the same dimension; bad box on ") + side_name);
        }
        for (std::size_t k = 0; k < dim; ++k) {
            if (!std::isfinite(b.low[k]) || !std::isfinite(b.high[k])) {
                fail("non-finite coordinates are not allowed");
            }
            if (!(b.low[k] < b.high[k])) {
                fail("each input box must satisfy low[k] < high[k] in every dimension");
            }
        }
    };

    std::unordered_set<BoxId> r_ids;
    std::unordered_set<BoxId> s_ids;
    r_ids.reserve(r_boxes.size() * 2 + 1);
    s_ids.reserve(s_boxes.size() * 2 + 1);

    for (const auto& b : r_boxes) {
        check_one(b, "R");
        if (!r_ids.insert(b.id).second) fail("duplicate ids within R are not allowed");
    }
    for (const auto& b : s_boxes) {
        check_one(b, "S");
        if (!s_ids.insert(b.id).second) fail("duplicate ids within S are not allowed");
    }
}

std::uint64_t stateless_mix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() noexcept {
        std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // Unbiased integer in [0, bound). bound must be nonzero.
    std::uint64_t uniform(std::uint64_t bound) {
        if (bound == 0) {
            throw std::logic_error("LiftedRT: attempted to draw from an empty distribution");
        }
        const std::uint64_t threshold = static_cast<std::uint64_t>(-bound) % bound;
        for (;;) {
            const std::uint64_t r = next();
            if (r >= threshold) return r % bound;
        }
    }

private:
    std::uint64_t state_;
};

class StaticRangeTreeIQS {
public:
    StaticRangeTreeIQS(std::vector<Box> index_boxes, std::size_t dimension)
        : index_boxes_(std::move(index_boxes)), dimension_(dimension), D_(2 * dimension_) {
        points_.reserve(index_boxes_.size());
        for (std::size_t i = 0; i < index_boxes_.size(); ++i) {
            const auto& b = index_boxes_[i];
            Point p;
            p.box_index = i;
            p.coords.reserve(D_);
            for (std::size_t j = 0; j < dimension_; ++j) p.coords.push_back(b.low[j]);
            for (std::size_t j = 0; j < dimension_; ++j) p.coords.push_back(b.high[j]);
            points_.push_back(std::move(p));
        }
        if (!points_.empty()) {
            std::vector<std::size_t> indices(points_.size());
            std::iota(indices.begin(), indices.end(), static_cast<std::size_t>(0));
            root_level_ = std::make_unique<RangeLevel>(*this, 0, indices);
        }
    }

    const std::vector<Box>& index_boxes() const noexcept { return index_boxes_; }

    std::uint64_t count(const Box& query_box) const {
        if (!root_level_) return 0;
        std::vector<Block> blocks;
        root_level_->collect_blocks(query_box, blocks);
        std::uint64_t total = 0;
        for (const auto& b : blocks) total = checked_add(total, b.weight, "range-query weights");
        return total;
    }

    std::vector<std::size_t> sample(const Box& query_box,
                                    std::size_t k,
                                    SplitMix64& rng) const {
        std::vector<std::size_t> out;
        out.reserve(k);
        if (k == 0) return out;
        if (!root_level_) {
            throw std::logic_error("LiftedRT: RT.Sample called on an empty range tree");
        }

        std::vector<Block> blocks;
        root_level_->collect_blocks(query_box, blocks);
        std::uint64_t total = 0;
        std::vector<std::uint64_t> prefix;
        prefix.reserve(blocks.size());
        for (const auto& b : blocks) {
            total = checked_add(total, b.weight, "range-query sample weights");
            prefix.push_back(total);
        }
        if (total == 0) {
            throw std::logic_error("LiftedRT: RT.Sample called on an empty query result");
        }

        for (std::size_t i = 0; i < k; ++i) {
            const std::uint64_t block_draw = rng.uniform(total);
            const auto it = std::upper_bound(prefix.begin(), prefix.end(), block_draw);
            if (it == prefix.end()) throw std::logic_error("LiftedRT: block sampler failed");
            const std::size_t block_idx = static_cast<std::size_t>(it - prefix.begin());
            const Block& b = blocks[block_idx];
            const std::uint64_t inner_rank = rng.uniform(b.weight);
            out.push_back(select_by_rank(b.node, inner_rank));
        }
        return out;
    }

private:
    struct RangeLevel;

    struct Point {
        std::size_t box_index = 0;
        std::vector<double> coords;
    };

    struct Key {
        double coord = 0.0;
        std::size_t point_index = 0;
    };

    struct Node {
        double min_coord = std::numeric_limits<double>::infinity();
        double max_coord = -std::numeric_limits<double>::infinity();
        Key max_key;
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
        std::unique_ptr<RangeLevel> associated;
        std::size_t point_index = npos();
        std::uint64_t subtree_size = 0;

        bool is_leaf() const noexcept { return point_index != npos(); }
    };

    struct Block {
        const Node* node = nullptr;
        std::uint64_t weight = 0;
    };

    enum class Relation : std::uint8_t { Outside, Inside, Partial };

    struct RangeLevel {
        RangeLevel(StaticRangeTreeIQS& owner,
                   std::size_t dim,
                   const std::vector<std::size_t>& point_indices)
            : owner_(owner), dim_(dim) {
            if (!point_indices.empty()) {
                std::vector<std::size_t> copy = point_indices;
                root_ = build(copy);
            }
        }

        void collect_blocks(const Box& q, std::vector<Block>& blocks) const {
            collect(root_.get(), q, blocks);
        }

    private:
        std::unique_ptr<Node> build(std::vector<std::size_t>& indices) {
            auto node = std::make_unique<Node>();
            node->subtree_size = static_cast<std::uint64_t>(indices.size());
            for (std::size_t pidx : indices) {
                const double c = owner_.points_[pidx].coords[dim_];
                node->min_coord = std::min(node->min_coord, c);
                node->max_coord = std::max(node->max_coord, c);
            }

            std::sort(indices.begin(), indices.end(), [&](std::size_t a, std::size_t b) {
                return owner_.key_less(owner_.make_key(a, dim_), owner_.make_key(b, dim_));
            });
            node->max_key = owner_.make_key(indices.back(), dim_);

            if (indices.size() == 1) {
                node->point_index = indices.front();
            } else {
                const std::size_t mid = indices.size() / 2;
                std::vector<std::size_t> left_indices(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(mid));
                std::vector<std::size_t> right_indices(indices.begin() + static_cast<std::ptrdiff_t>(mid), indices.end());
                node->left = build(left_indices);
                node->right = build(right_indices);
            }

            if (dim_ + 1 < owner_.D_) {
                node->associated = std::make_unique<RangeLevel>(owner_, dim_ + 1, indices);
            }
            return node;
        }

        void collect(const Node* node, const Box& q, std::vector<Block>& blocks) const {
            if (node == nullptr || node->subtree_size == 0) return;
            const Relation rel = owner_.relation_for_dim(node->min_coord, node->max_coord, dim_, q);
            if (rel == Relation::Outside) return;

            if (rel == Relation::Inside) {
                if (dim_ + 1 == owner_.D_) {
                    blocks.push_back(Block{node, node->subtree_size});
                } else {
                    if (!node->associated) {
                        throw std::logic_error("LiftedRT: missing associated range-tree level during query");
                    }
                    node->associated->collect_blocks(q, blocks);
                }
                return;
            }

            if (node->is_leaf()) {
                const Point& p = owner_.points_[node->point_index];
                if (owner_.point_satisfies(p, q)) blocks.push_back(Block{node, 1});
                return;
            }
            collect(node->left.get(), q, blocks);
            collect(node->right.get(), q, blocks);
        }

        StaticRangeTreeIQS& owner_;
        std::size_t dim_ = 0;
        std::unique_ptr<Node> root_;
    };

    static constexpr std::size_t npos() noexcept {
        return std::numeric_limits<std::size_t>::max();
    }

    Key make_key(std::size_t point_index, std::size_t dim) const noexcept {
        return Key{points_[point_index].coords[dim], point_index};
    }

    bool key_less(const Key& a, const Key& b) const noexcept {
        if (a.coord < b.coord) return true;
        if (b.coord < a.coord) return false;
        return a.point_index < b.point_index;
    }

    Relation relation_for_dim(double min_coord,
                              double max_coord,
                              std::size_t dim,
                              const Box& q) const noexcept {
        if (dim < dimension_) {
            // L_j(index) < U_j(query).
            const double upper = q.high[dim];
            if (min_coord >= upper) return Relation::Outside;
            if (max_coord < upper) return Relation::Inside;
            return Relation::Partial;
        }
        // U_j(index) > L_j(query).
        const std::size_t j = dim - dimension_;
        const double lower = q.low[j];
        if (max_coord <= lower) return Relation::Outside;
        if (min_coord > lower) return Relation::Inside;
        return Relation::Partial;
    }

    bool point_satisfies(const Point& p, const Box& q) const noexcept {
        for (std::size_t j = 0; j < dimension_; ++j) {
            if (!(p.coords[j] < q.high[j])) return false;
            if (!(p.coords[dimension_ + j] > q.low[j])) return false;
        }
        return true;
    }

    std::size_t select_by_rank(const Node* node, std::uint64_t rank) const {
        if (node == nullptr || rank >= node->subtree_size) {
            throw std::logic_error("LiftedRT: rank outside terminal block");
        }
        if (node->is_leaf()) {
            if (rank != 0) throw std::logic_error("LiftedRT: corrupted leaf rank during sampling");
            return points_[node->point_index].box_index;
        }
        const std::uint64_t left_count = node->left ? node->left->subtree_size : 0;
        if (rank < left_count) return select_by_rank(node->left.get(), rank);
        return select_by_rank(node->right.get(), rank - left_count);
    }

    std::vector<Box> index_boxes_;
    std::size_t dimension_ = 0;
    std::size_t D_ = 0;
    std::vector<Point> points_;
    std::unique_ptr<RangeLevel> root_level_;
};

long double orientation_cost(std::size_t index_size,
                             std::size_t query_size,
                             std::size_t dimension) {
    if (index_size <= 1) return static_cast<long double>(query_size);
    const long double lg = std::log2(static_cast<long double>(std::max<std::size_t>(index_size, 2)));
    const long double D = static_cast<long double>(2 * dimension);
    const long double build = static_cast<long double>(index_size) * std::pow(lg, std::max<long double>(0.0L, D - 1.0L));
    const long double query = static_cast<long double>(query_size) * std::pow(lg, D);
    return build + query + static_cast<long double>(query_size);
}

IndexSide resolve_side(IndexSideChoice choice,
                       std::size_t nR,
                       std::size_t nS,
                       std::size_t dimension) {
    if (choice == IndexSideChoice::R) return IndexSide::R;
    if (choice == IndexSideChoice::S) return IndexSide::S;

    // Cost if we index S and query R versus indexing R and querying S.
    const long double cost_index_s = orientation_cost(nS, nR, dimension);
    const long double cost_index_r = orientation_cost(nR, nS, dimension);
    if (cost_index_s < cost_index_r) return IndexSide::S;
    if (cost_index_r < cost_index_s) return IndexSide::R;
    // Tie-break toward the smaller index side; if equal, keep the conventional S-indexed orientation.
    if (nR < nS) return IndexSide::R;
    return IndexSide::S;
}

std::vector<std::uint64_t> build_prefix(const std::vector<std::uint64_t>& degrees,
                                        std::vector<std::size_t>& positive_indices,
                                        std::uint64_t& total) {
    std::vector<std::uint64_t> prefix;
    positive_indices.clear();
    total = 0;
    for (std::size_t i = 0; i < degrees.size(); ++i) {
        const std::uint64_t w = degrees[i];
        if (w == 0) continue;
        total = checked_add(total, w, "query-side degrees");
        positive_indices.push_back(i);
        prefix.push_back(total);
    }
    return prefix;
}

} // namespace

struct BuiltIndex::Impl {
    const LiftedRT* owner = nullptr;
    IndexSide side = IndexSide::S;
    std::size_t dimension = 0;
    std::vector<Box> query_boxes;
    std::unique_ptr<StaticRangeTreeIQS> tree;
    std::vector<std::uint64_t> degrees;
    std::vector<std::size_t> positive_query_indices;
    std::vector<std::uint64_t> prefix;
    std::uint64_t total_weight = 0;
};

BuiltIndex::BuiltIndex() = default;
BuiltIndex::~BuiltIndex() = default;
BuiltIndex::BuiltIndex(BuiltIndex&&) noexcept = default;
BuiltIndex& BuiltIndex::operator=(BuiltIndex&&) noexcept = default;
BuiltIndex::BuiltIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

std::uint64_t BuiltIndex::total_weight() const noexcept {
    return impl_ ? impl_->total_weight : 0;
}

std::size_t BuiltIndex::query_size() const noexcept {
    return impl_ ? impl_->query_boxes.size() : 0;
}

std::size_t BuiltIndex::index_size() const noexcept {
    return (impl_ && impl_->tree) ? impl_->tree->index_boxes().size() : 0;
}

std::size_t BuiltIndex::nonzero_query_objects() const noexcept {
    return impl_ ? impl_->positive_query_indices.size() : 0;
}

IndexSide BuiltIndex::index_side() const noexcept {
    return impl_ ? impl_->side : IndexSide::S;
}

std::string BuiltIndex::index_side_name() const {
    return to_string(index_side());
}

LiftedRT::LiftedRT(std::vector<Box> r_boxes,
                   std::vector<Box> s_boxes,
                   Options options)
    : r_boxes_(std::move(r_boxes)),
      s_boxes_(std::move(s_boxes)),
      options_(options) {
    validate_boxes(r_boxes_, s_boxes_, options_.validate_input, dimension_);
}

std::size_t LiftedRT::dimension() const noexcept {
    return dimension_;
}

const std::vector<Box>& LiftedRT::r_boxes() const noexcept {
    return r_boxes_;
}

const std::vector<Box>& LiftedRT::s_boxes() const noexcept {
    return s_boxes_;
}

BuiltIndex LiftedRT::build() const {
    return build(options_.index_side);
}

BuiltIndex LiftedRT::build(IndexSideChoice choice) const {
    auto impl = std::make_unique<BuiltIndex::Impl>();
    impl->owner = this;
    impl->dimension = dimension_;
    impl->side = resolve_side(choice, r_boxes_.size(), s_boxes_.size(), dimension_);

    std::vector<Box> index_boxes;
    if (impl->side == IndexSide::S) {
        index_boxes = s_boxes_;
        impl->query_boxes = r_boxes_;
    } else {
        index_boxes = r_boxes_;
        impl->query_boxes = s_boxes_;
    }

    impl->tree = std::make_unique<StaticRangeTreeIQS>(std::move(index_boxes), dimension_);
    impl->degrees.assign(impl->query_boxes.size(), 0);
    for (std::size_t i = 0; i < impl->query_boxes.size(); ++i) {
        impl->degrees[i] = impl->tree->count(impl->query_boxes[i]);
    }
    impl->prefix = build_prefix(impl->degrees, impl->positive_query_indices, impl->total_weight);
    return BuiltIndex(std::move(impl));
}

std::uint64_t LiftedRT::count_join_size() const {
    return build().total_weight();
}

LiftedResult LiftedRT::sample(const BuiltIndex& index,
                              std::size_t t,
                              std::uint64_t master_seed) const {
    if (!index.impl_) throw std::invalid_argument("LiftedRT: sample called with an empty BuiltIndex");
    const auto& impl = *index.impl_;
    if (impl.owner != this || impl.dimension != dimension_) {
        throw std::invalid_argument("LiftedRT: BuiltIndex belongs to a different LiftedRT instance");
    }
    LiftedResult result;
    result.total_weight = impl.total_weight;
    if (t == 0 || impl.total_weight == 0) return result;
    if (!impl.tree) throw std::logic_error("LiftedRT: missing range tree in BuiltIndex");

    SplitMix64 rng(stateless_mix64(master_seed ^ 0x51d3a77f9e3779b9ULL));
    std::unordered_map<std::size_t, std::vector<std::size_t>> groups;
    std::vector<std::size_t> group_keys;
    groups.reserve(std::min<std::size_t>(t, impl.positive_query_indices.size()) * 2 + 1);

    for (std::size_t out_pos = 0; out_pos < t; ++out_pos) {
        const std::uint64_t draw = rng.uniform(impl.total_weight);
        const auto it = std::upper_bound(impl.prefix.begin(), impl.prefix.end(), draw);
        if (it == impl.prefix.end()) throw std::logic_error("LiftedRT: outer sampler failed");
        const std::size_t pos_idx = static_cast<std::size_t>(it - impl.prefix.begin());
        const std::size_t query_idx = impl.positive_query_indices[pos_idx];
        auto [git, inserted] = groups.try_emplace(query_idx);
        if (inserted) group_keys.push_back(query_idx);
        git->second.push_back(out_pos);
    }

    result.distinct_query_objects = groups.size();
    result.samples.resize(t);
    std::vector<unsigned char> filled(t, 0);
    std::sort(group_keys.begin(), group_keys.end());

    for (std::size_t query_idx : group_keys) {
        const auto& positions = groups.at(query_idx);
        if (query_idx >= impl.query_boxes.size()) throw std::logic_error("LiftedRT: query index out of range");
        const Box& q = impl.query_boxes[query_idx];
        const auto partners = impl.tree->sample(q, positions.size(), rng);
        if (partners.size() != positions.size()) {
            throw std::logic_error("LiftedRT: RT.Sample returned an unexpected number of partners");
        }
        const auto& indexed_boxes = impl.tree->index_boxes();
        for (std::size_t h = 0; h < positions.size(); ++h) {
            const std::size_t out_pos = positions[h];
            const std::size_t partner_idx = partners[h];
            if (out_pos >= t || partner_idx >= indexed_boxes.size()) {
                throw std::logic_error("LiftedRT: sampled index out of range");
            }
            const Box& partner = indexed_boxes[partner_idx];
            if (impl.side == IndexSide::S) {
                result.samples[out_pos] = SamplePair{q.id, partner.id};
            } else {
                result.samples[out_pos] = SamplePair{partner.id, q.id};
            }
            filled[out_pos] = 1;
        }
    }

    for (std::size_t j = 0; j < t; ++j) {
        if (!filled[j]) throw std::logic_error("LiftedRT: an output position was not filled");
    }
    return result;
}

LiftedResult LiftedRT::sample(std::size_t t, std::uint64_t master_seed) const {
    BuiltIndex idx = build();
    return sample(idx, t, master_seed);
}

std::string to_string(IndexSide side) {
    return side == IndexSide::R ? "R" : "S";
}

IndexSideChoice parse_index_side_choice(const std::string& value) {
    if (value.empty() || value == "auto" || value == "AUTO" || value == "Auto") return IndexSideChoice::Auto;
    if (value == "R" || value == "r") return IndexSideChoice::R;
    if (value == "S" || value == "s") return IndexSideChoice::S;
    throw std::invalid_argument("LiftedRT: --index-side must be auto|R|S");
}

LiftedResult sample(const std::vector<Box>& r_boxes,
                    const std::vector<Box>& s_boxes,
                    std::size_t t,
                    std::uint64_t master_seed,
                    Options options) {
    LiftedRT alg(r_boxes, s_boxes, options);
    return alg.sample(t, master_seed);
}

} // namespace liftedrt
