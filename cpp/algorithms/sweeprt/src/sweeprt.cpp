#include "sweeprt.hpp"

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

namespace sweeprt {
namespace {

enum class Side : std::uint8_t { C = 0, Bar = 1 };
enum class EventType : std::uint8_t { End = 0, Start = 1 };

struct InternalBox {
    Side side = Side::C;
    std::size_t input_index = 0;
    BoxId id = 0;
    std::vector<double> low;
    std::vector<double> high;
};

struct Event {
    double coord = 0.0;
    EventType type = EventType::Start;
    std::size_t box_index = 0;
};

struct Context {
    std::vector<InternalBox> boxes;
    std::vector<std::size_t> c_indices;
    std::vector<std::size_t> bar_indices;
    bool ids_are_globally_unique = false;
};

[[noreturn]] void fail(const std::string& msg) {
    throw std::invalid_argument("SweepRT: " + msg);
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char* what) {
    if (std::numeric_limits<std::uint64_t>::max() - a < b) {
        throw std::overflow_error(std::string("SweepRT: uint64 overflow while summing ") + what);
    }
    return a + b;
}

struct PairHash {
    std::size_t operator()(const std::pair<std::uint8_t, BoxId>& p) const noexcept {
        std::uint64_t x = (static_cast<std::uint64_t>(p.first) << 56) ^ p.second;
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= (x >> 31);
        return static_cast<std::size_t>(x);
    }
};

void validate_boxes(const std::vector<Box>& c_boxes,
                    const std::vector<Box>& bar_boxes,
                    bool do_validate,
                    std::size_t& dimension_out) {
    if (c_boxes.empty() && bar_boxes.empty()) {
        dimension_out = 1; // harmless convention for empty input
        return;
    }

    const Box* first = nullptr;
    if (!c_boxes.empty()) first = &c_boxes.front();
    else first = &bar_boxes.front();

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

    std::unordered_set<BoxId> c_ids;
    std::unordered_set<BoxId> bar_ids;
    c_ids.reserve(c_boxes.size() * 2 + 1);
    bar_ids.reserve(bar_boxes.size() * 2 + 1);

    for (const auto& b : c_boxes) {
        check_one(b, "Rc");
        if (!c_ids.insert(b.id).second) {
            fail("duplicate ids within Rc are not allowed");
        }
    }
    for (const auto& b : bar_boxes) {
        check_one(b, "Rbar");
        if (!bar_ids.insert(b.id).second) {
            fail("duplicate ids within Rbar are not allowed");
        }
    }
}

Context build_context(const std::vector<Box>& c_boxes,
                      const std::vector<Box>& bar_boxes) {
    Context ctx;
    ctx.boxes.reserve(c_boxes.size() + bar_boxes.size());
    ctx.c_indices.reserve(c_boxes.size());
    ctx.bar_indices.reserve(bar_boxes.size());

    std::unordered_set<BoxId> global_ids;
    global_ids.reserve((c_boxes.size() + bar_boxes.size()) * 2 + 1);
    bool global_unique = true;

    for (std::size_t i = 0; i < c_boxes.size(); ++i) {
        const auto& b = c_boxes[i];
        if (!global_ids.insert(b.id).second) global_unique = false;
        const std::size_t idx = ctx.boxes.size();
        ctx.boxes.push_back(InternalBox{Side::C, i, b.id, b.low, b.high});
        ctx.c_indices.push_back(idx);
    }
    for (std::size_t i = 0; i < bar_boxes.size(); ++i) {
        const auto& b = bar_boxes[i];
        if (!global_ids.insert(b.id).second) global_unique = false;
        const std::size_t idx = ctx.boxes.size();
        ctx.boxes.push_back(InternalBox{Side::Bar, i, b.id, b.low, b.high});
        ctx.bar_indices.push_back(idx);
    }
    ctx.ids_are_globally_unique = global_unique;
    return ctx;
}

int side_rank(Side s) noexcept {
    return s == Side::C ? 0 : 1;
}

std::vector<Event> build_events(const Context& ctx) {
    std::vector<Event> events;
    events.reserve(ctx.boxes.size() * 2);
    for (std::size_t i = 0; i < ctx.boxes.size(); ++i) {
        const auto& b = ctx.boxes[i];
        events.push_back(Event{b.low[0], EventType::Start, i});
        events.push_back(Event{b.high[0], EventType::End, i});
    }

    std::sort(events.begin(), events.end(), [&](const Event& a, const Event& b) {
        if (a.coord < b.coord) return true;
        if (b.coord < a.coord) return false;

        if (a.type != b.type) {
            return static_cast<int>(a.type) < static_cast<int>(b.type); // END before START
        }

        const InternalBox& ba = ctx.boxes[a.box_index];
        const InternalBox& bb = ctx.boxes[b.box_index];
        if (ctx.ids_are_globally_unique) {
            if (ba.id != bb.id) return ba.id < bb.id;
        } else {
            if (side_rank(ba.side) != side_rank(bb.side)) return side_rank(ba.side) < side_rank(bb.side);
            if (ba.id != bb.id) return ba.id < bb.id;
        }
        return a.box_index < b.box_index;
    });
    return events;
}

std::uint64_t stateless_mix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::uint64_t derive_seed(std::uint64_t master_seed,
                          std::uint64_t phase_id,
                          std::uint64_t event_id,
                          std::uint64_t counter) noexcept {
    std::uint64_t x = stateless_mix64(master_seed ^ 0xa0761d6478bd642fULL);
    x = stateless_mix64(x ^ (phase_id + 0xe7037ed1a0b428dbULL));
    x = stateless_mix64(x ^ (event_id + 0x8ebc6af09c88c6e3ULL));
    x = stateless_mix64(x ^ (counter + 0x589965cc75374cc3ULL));
    return x;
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
            throw std::logic_error("SweepRT: attempted to draw from an empty distribution");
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

class DynamicRangeTree {
public:
    DynamicRangeTree(const std::vector<InternalBox>& boxes,
                     const std::vector<std::size_t>& box_indices,
                     std::size_t dimension)
        : boxes_(boxes), dimension_(dimension), h_(dimension > 0 ? dimension - 1 : 0), D_(2 * h_) {
        points_.reserve(box_indices.size());
        active_pos_.assign(box_indices.size(), npos());
        for (std::size_t box_idx : box_indices) {
            const auto& b = boxes_[box_idx];
            Point p;
            p.box_index = box_idx;
            p.coords.reserve(D_);
            for (std::size_t j = 1; j < dimension_; ++j) p.coords.push_back(b.low[j]);
            for (std::size_t j = 1; j < dimension_; ++j) p.coords.push_back(b.high[j]);
            const std::size_t point_idx = points_.size();
            points_.push_back(std::move(p));
            by_box_.emplace(box_idx, point_idx);
        }
        if (D_ > 0 && !points_.empty()) {
            std::vector<std::size_t> indices(points_.size());
            std::iota(indices.begin(), indices.end(), static_cast<std::size_t>(0));
            root_level_ = std::make_unique<RangeLevel>(*this, 0, indices);
        }
    }

    void insert(std::size_t box_index) {
        const std::size_t p = point_index_for_box(box_index);
        if (points_[p].active) {
            throw std::logic_error("SweepRT: inserting an already-active point");
        }
        points_[p].active = true;
        if (D_ == 0) {
            active_pos_[p] = active_points_.size();
            active_points_.push_back(p);
            return;
        }
        root_level_->activate(p, +1);
    }

    void erase(std::size_t box_index) {
        const std::size_t p = point_index_for_box(box_index);
        if (!points_[p].active) {
            throw std::logic_error("SweepRT: deleting a point that is not active");
        }
        points_[p].active = false;
        if (D_ == 0) {
            const std::size_t pos = active_pos_[p];
            if (pos == npos() || pos >= active_points_.size()) {
                throw std::logic_error("SweepRT: corrupted active set position");
            }
            const std::size_t last = active_points_.back();
            active_points_[pos] = last;
            active_pos_[last] = pos;
            active_points_.pop_back();
            active_pos_[p] = npos();
            return;
        }
        root_level_->activate(p, -1);
    }

    std::uint64_t count(const InternalBox& query_box) const {
        if (D_ == 0) return static_cast<std::uint64_t>(active_points_.size());
        if (!root_level_) return 0;
        std::vector<Block> blocks;
        root_level_->collect_blocks(query_box, blocks);
        std::uint64_t total = 0;
        for (const auto& b : blocks) total = checked_add(total, b.weight, "range-query weights");
        return total;
    }

    std::vector<std::size_t> sample(const InternalBox& query_box,
                                    std::size_t k,
                                    SplitMix64& rng) const {
        std::vector<std::size_t> out;
        out.reserve(k);
        if (k == 0) return out;

        if (D_ == 0) {
            const std::uint64_t total = static_cast<std::uint64_t>(active_points_.size());
            if (total == 0) {
                throw std::logic_error("SweepRT: RT-Sample called on an empty zero-dimensional active set");
            }
            for (std::size_t i = 0; i < k; ++i) {
                const std::uint64_t rank = rng.uniform(total);
                out.push_back(points_[active_points_[static_cast<std::size_t>(rank)]].box_index);
            }
            return out;
        }

        if (!root_level_) {
            throw std::logic_error("SweepRT: RT-Sample called on an empty range tree");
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
            throw std::logic_error("SweepRT: RT-Sample called on an empty query result");
        }

        for (std::size_t i = 0; i < k; ++i) {
            const std::uint64_t block_draw = rng.uniform(total);
            const auto it = std::upper_bound(prefix.begin(), prefix.end(), block_draw);
            const std::size_t block_idx = static_cast<std::size_t>(it - prefix.begin());
            const Block& b = blocks[block_idx];
            const std::uint64_t inner_rank = rng.uniform(b.weight);
            out.push_back(select_active_by_rank(b.node, inner_rank));
        }
        return out;
    }

private:
    struct RangeLevel;

    struct Point {
        std::size_t box_index = 0;
        std::vector<double> coords;
        bool active = false;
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
        std::uint64_t active_count = 0;

        bool is_leaf() const noexcept { return point_index != npos(); }
    };

    struct Block {
        const Node* node = nullptr;
        std::uint64_t weight = 0;
    };

    enum class Relation : std::uint8_t { Outside, Inside, Partial };

    struct RangeLevel {
        RangeLevel(DynamicRangeTree& owner,
                   std::size_t dim,
                   const std::vector<std::size_t>& point_indices)
            : owner_(owner), dim_(dim) {
            if (!point_indices.empty()) {
                std::vector<std::size_t> copy = point_indices;
                root_ = build(copy);
            }
        }

        void activate(std::size_t point_index, int delta) {
            update(root_.get(), point_index, delta);
        }

        void collect_blocks(const InternalBox& q, std::vector<Block>& blocks) const {
            collect(root_.get(), q, blocks);
        }

    private:
        std::unique_ptr<Node> build(std::vector<std::size_t>& indices) {
            auto node = std::make_unique<Node>();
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

        void update(Node* node, std::size_t point_index, int delta) {
            if (node == nullptr) {
                throw std::logic_error("SweepRT: missing range-tree node during update");
            }
            if (delta > 0) {
                node->active_count = checked_add(node->active_count, 1, "active counts");
            } else {
                if (node->active_count == 0) {
                    throw std::logic_error("SweepRT: corrupted active count during deletion");
                }
                --node->active_count;
            }

            if (node->associated) node->associated->activate(point_index, delta);
            if (node->is_leaf()) return;

            const Key key = owner_.make_key(point_index, dim_);
            if (owner_.key_less(node->left->max_key, key)) {
                update(node->right.get(), point_index, delta);
            } else {
                update(node->left.get(), point_index, delta);
            }
        }

        void collect(const Node* node, const InternalBox& q, std::vector<Block>& blocks) const {
            if (node == nullptr || node->active_count == 0) return;
            const Relation rel = owner_.relation_for_dim(node->min_coord, node->max_coord, dim_, q);
            if (rel == Relation::Outside) return;

            if (rel == Relation::Inside) {
                if (dim_ + 1 == owner_.D_) {
                    blocks.push_back(Block{node, node->active_count});
                } else {
                    if (!node->associated) {
                        throw std::logic_error("SweepRT: missing associated range-tree level during query");
                    }
                    node->associated->collect_blocks(q, blocks);
                }
                return;
            }

            if (node->is_leaf()) {
                const Point& p = owner_.points_[node->point_index];
                if (p.active && owner_.point_satisfies(p, q)) {
                    blocks.push_back(Block{node, 1});
                }
                return;
            }
            collect(node->left.get(), q, blocks);
            collect(node->right.get(), q, blocks);
        }

        DynamicRangeTree& owner_;
        std::size_t dim_ = 0;
        std::unique_ptr<Node> root_;
    };

    static constexpr std::size_t npos() noexcept {
        return std::numeric_limits<std::size_t>::max();
    }

    std::size_t point_index_for_box(std::size_t box_index) const {
        const auto it = by_box_.find(box_index);
        if (it == by_box_.end()) {
            throw std::logic_error("SweepRT: box index not present in this range tree");
        }
        return it->second;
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
                              const InternalBox& q) const noexcept {
        if (dim < h_) {
            // L'_j(s) < R'_j(q).
            const double upper = q.high[dim + 1];
            if (min_coord >= upper) return Relation::Outside;
            if (max_coord < upper) return Relation::Inside;
            return Relation::Partial;
        }
        // R'_j(s) > L'_j(q).
        const std::size_t j = dim - h_;
        const double lower = q.low[j + 1];
        if (max_coord <= lower) return Relation::Outside;
        if (min_coord > lower) return Relation::Inside;
        return Relation::Partial;
    }

    bool point_satisfies(const Point& p, const InternalBox& q) const noexcept {
        for (std::size_t j = 0; j < h_; ++j) {
            if (!(p.coords[j] < q.high[j + 1])) return false;
            if (!(p.coords[h_ + j] > q.low[j + 1])) return false;
        }
        return true;
    }

    std::size_t select_active_by_rank(const Node* node, std::uint64_t rank) const {
        if (node == nullptr || rank >= node->active_count) {
            throw std::logic_error("SweepRT: rank outside terminal block");
        }
        if (node->is_leaf()) {
            const Point& p = points_[node->point_index];
            if (!p.active || rank != 0) {
                throw std::logic_error("SweepRT: corrupted active leaf during sampling");
            }
            return p.box_index;
        }
        const std::uint64_t left_count = node->left ? node->left->active_count : 0;
        if (rank < left_count) return select_active_by_rank(node->left.get(), rank);
        return select_active_by_rank(node->right.get(), rank - left_count);
    }

    const std::vector<InternalBox>& boxes_;
    std::size_t dimension_ = 0;
    std::size_t h_ = 0;
    std::size_t D_ = 0;
    std::vector<Point> points_;
    std::unordered_map<std::size_t, std::size_t> by_box_;
    std::unique_ptr<RangeLevel> root_level_;

    // Used only for the d=1 zero-dimensional query case.
    std::vector<std::size_t> active_points_;
    std::vector<std::size_t> active_pos_;
};

DynamicRangeTree& own_tree(const InternalBox& b,
                           DynamicRangeTree& c_tree,
                           DynamicRangeTree& bar_tree) noexcept {
    return b.side == Side::C ? c_tree : bar_tree;
}

DynamicRangeTree& opp_tree(const InternalBox& b,
                           DynamicRangeTree& c_tree,
                           DynamicRangeTree& bar_tree) noexcept {
    return b.side == Side::C ? bar_tree : c_tree;
}

std::vector<std::uint64_t> pass1_count(const Context& ctx,
                                       const std::vector<Event>& events,
                                       std::size_t dimension) {
    DynamicRangeTree c_tree(ctx.boxes, ctx.c_indices, dimension);
    DynamicRangeTree bar_tree(ctx.boxes, ctx.bar_indices, dimension);

    const std::size_t M = ctx.boxes.size();
    std::vector<std::uint64_t> weights(M, 0);
    std::size_t start_id = 0;

    for (const Event& ev : events) {
        const InternalBox& r = ctx.boxes[ev.box_index];
        DynamicRangeTree& own = own_tree(r, c_tree, bar_tree);
        if (ev.type == EventType::End) {
            own.erase(ev.box_index);
            continue;
        }
        DynamicRangeTree& opp = opp_tree(r, c_tree, bar_tree);
        weights[start_id] = opp.count(r);
        own.insert(ev.box_index);
        ++start_id;
    }

    if (start_id != M) {
        throw std::logic_error("SweepRT: inconsistent START-event count in pass 1");
    }
    return weights;
}

struct Assignment {
    std::vector<std::vector<std::size_t>> positions;
    std::uint64_t total = 0;
};

Assignment assign_positions(const std::vector<std::uint64_t>& weights,
                            std::size_t t,
                            std::uint64_t master_seed) {
    Assignment a;
    a.positions.assign(weights.size(), {});

    std::vector<std::uint64_t> prefix;
    prefix.reserve(weights.size());
    for (std::uint64_t w : weights) {
        a.total = checked_add(a.total, w, "event weights");
        prefix.push_back(a.total);
    }
    if (a.total == 0 || t == 0) return a;

    SplitMix64 rng(derive_seed(master_seed, /*phase=*/1, /*event=*/0, /*counter=*/0));
    for (std::size_t j = 0; j < t; ++j) {
        const std::uint64_t draw = rng.uniform(a.total);
        const auto it = std::upper_bound(prefix.begin(), prefix.end(), draw);
        if (it == prefix.end()) {
            throw std::logic_error("SweepRT: position-assignment sampler failed");
        }
        const std::size_t event_id = static_cast<std::size_t>(it - prefix.begin());
        a.positions[event_id].push_back(j);
    }
    return a;
}

SamplePair map_pair(const Context& ctx,
                    const InternalBox& q,
                    std::size_t partner_box_index) {
    const InternalBox& s = ctx.boxes[partner_box_index];
    if (q.side == Side::C) {
        return SamplePair{q.id, s.id};
    }
    return SamplePair{s.id, q.id};
}

std::vector<SamplePair> pass2_sample(const Context& ctx,
                                     const std::vector<Event>& events,
                                     const std::vector<std::vector<std::size_t>>& positions,
                                     std::size_t t,
                                     std::uint64_t master_seed,
                                     std::size_t dimension) {
    DynamicRangeTree c_tree(ctx.boxes, ctx.c_indices, dimension);
    DynamicRangeTree bar_tree(ctx.boxes, ctx.bar_indices, dimension);

    std::vector<SamplePair> Z(t);
    std::vector<unsigned char> filled(t, 0);
    std::size_t start_id = 0;

    for (const Event& ev : events) {
        const InternalBox& r = ctx.boxes[ev.box_index];
        DynamicRangeTree& own = own_tree(r, c_tree, bar_tree);
        if (ev.type == EventType::End) {
            own.erase(ev.box_index);
            continue;
        }

        DynamicRangeTree& opp = opp_tree(r, c_tree, bar_tree);
        if (start_id >= positions.size()) {
            throw std::logic_error("SweepRT: inconsistent START-event count in pass 2");
        }
        const auto& L = positions[start_id];
        if (!L.empty()) {
            SplitMix64 rng(derive_seed(master_seed, /*phase=*/2, /*event=*/start_id + 1, /*counter=*/0));
            const auto partners = opp.sample(r, L.size(), rng);
            if (partners.size() != L.size()) {
                throw std::logic_error("SweepRT: RT-Sample returned an unexpected number of partners");
            }
            for (std::size_t ell = 0; ell < L.size(); ++ell) {
                const std::size_t j = L[ell];
                if (j >= t) {
                    throw std::logic_error("SweepRT: output position out of range");
                }
                Z[j] = map_pair(ctx, r, partners[ell]);
                filled[j] = 1;
            }
        }
        own.insert(ev.box_index);
        ++start_id;
    }

    if (start_id != positions.size()) {
        throw std::logic_error("SweepRT: inconsistent START-event count after pass 2");
    }
    for (std::size_t j = 0; j < t; ++j) {
        if (!filled[j]) {
            throw std::logic_error("SweepRT: an output position was not filled");
        }
    }
    return Z;
}

std::uint64_t sum_weights(const std::vector<std::uint64_t>& weights) {
    std::uint64_t total = 0;
    for (std::uint64_t w : weights) total = checked_add(total, w, "event weights");
    return total;
}

} // namespace

SweepRT::SweepRT(std::vector<Box> c_boxes,
                 std::vector<Box> bar_boxes,
                 Options options)
    : c_boxes_(std::move(c_boxes)),
      bar_boxes_(std::move(bar_boxes)),
      options_(options) {
    validate_boxes(c_boxes_, bar_boxes_, options_.validate_input, dimension_);
}

std::size_t SweepRT::dimension() const noexcept {
    return dimension_;
}

const std::vector<Box>& SweepRT::c_boxes() const noexcept {
    return c_boxes_;
}

const std::vector<Box>& SweepRT::bar_boxes() const noexcept {
    return bar_boxes_;
}

std::vector<std::uint64_t> SweepRT::count_event_weights() const {
    const Context ctx = build_context(c_boxes_, bar_boxes_);
    const std::vector<Event> events = build_events(ctx);
    return pass1_count(ctx, events, dimension_);
}

std::uint64_t SweepRT::count_join_size() const {
    return sum_weights(count_event_weights());
}

SweepResult SweepRT::sample(std::size_t t, std::uint64_t master_seed) const {
    const Context ctx = build_context(c_boxes_, bar_boxes_);
    const std::vector<Event> events = build_events(ctx);
    const std::vector<std::uint64_t> weights = pass1_count(ctx, events, dimension_);
    return sample_with_event_weights(weights, t, master_seed);
}

SweepResult SweepRT::sample_with_event_weights(const std::vector<std::uint64_t>& event_weights,
                                               std::size_t t,
                                               std::uint64_t master_seed) const {
    const Context ctx = build_context(c_boxes_, bar_boxes_);
    const std::vector<Event> events = build_events(ctx);
    if (event_weights.size() != ctx.boxes.size()) {
        throw std::invalid_argument("SweepRT: event_weights size does not match START-event count");
    }

    SweepResult result;
    result.event_weights = event_weights;
    Assignment assignment = assign_positions(result.event_weights, t, master_seed);
    result.total_weight = assignment.total;
    if (result.total_weight == 0 || t == 0) {
        result.samples.clear();
        return result;
    }

    result.samples = pass2_sample(ctx, events, assignment.positions, t, master_seed, dimension_);
    return result;
}

SweepResult sample(const std::vector<Box>& c_boxes,
                   const std::vector<Box>& bar_boxes,
                   std::size_t t,
                   std::uint64_t master_seed,
                   Options options) {
    SweepRT alg(c_boxes, bar_boxes, options);
    return alg.sample(t, master_seed);
}

} // namespace sweeprt
