#ifndef LIFTEDRT_HPP
#define LIFTEDRT_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace liftedrt {

using BoxId = std::uint64_t;

struct Box {
    BoxId id{};
    std::vector<double> low;
    std::vector<double> high;
};

struct SamplePair {
    BoxId r_id{};
    BoxId s_id{};

    friend bool operator==(const SamplePair& a, const SamplePair& b) noexcept {
        return a.r_id == b.r_id && a.s_id == b.s_id;
    }
    friend bool operator!=(const SamplePair& a, const SamplePair& b) noexcept {
        return !(a == b);
    }
};

enum class IndexSide : std::uint8_t {
    R,
    S,
};

enum class IndexSideChoice : std::uint8_t {
    Auto,
    R,
    S,
};

struct Options {
    // When true, constructor validates dimensionality, half-open non-empty
    // intervals, NaN coordinates, and duplicate ids within each side.
    bool validate_input = true;

    // Default follows the LiftedRT recommendation: estimate the two symmetric
    // orientations and index the cheaper side. R means index R and query S;
    // S means index S and query R.
    IndexSideChoice index_side = IndexSideChoice::Auto;
};

struct LiftedResult {
    // Empty iff t == 0 or the join is empty.
    std::vector<SamplePair> samples;

    // Exact join cardinality from preprocessing.
    std::uint64_t total_weight = 0;

    // Number of distinct query-side objects selected by the outer sampler in
    // this query. This is the G term in the default batched LiftedRT bound.
    std::size_t distinct_query_objects = 0;
};

class BuiltIndex {
public:
    BuiltIndex();
    ~BuiltIndex();
    BuiltIndex(BuiltIndex&&) noexcept;
    BuiltIndex& operator=(BuiltIndex&&) noexcept;
    BuiltIndex(const BuiltIndex&) = delete;
    BuiltIndex& operator=(const BuiltIndex&) = delete;

    std::uint64_t total_weight() const noexcept;
    std::size_t query_size() const noexcept;
    std::size_t index_size() const noexcept;
    std::size_t nonzero_query_objects() const noexcept;
    IndexSide index_side() const noexcept;
    std::string index_side_name() const;

private:
    struct Impl;
    explicit BuiltIndex(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class LiftedRT;
};

class LiftedRT {
public:
    LiftedRT(std::vector<Box> r_boxes,
             std::vector<Box> s_boxes,
             Options options = Options{});

    std::size_t dimension() const noexcept;
    const std::vector<Box>& r_boxes() const noexcept;
    const std::vector<Box>& s_boxes() const noexcept;

    // Preprocess: prune-free validated inputs are already stored in the object.
    // This builds the static lifted range-tree over the chosen index side,
    // computes every query-side degree, sums the exact join cardinality, and
    // builds the exact prefix sampler used by Sample().
    BuiltIndex build() const;
    BuiltIndex build(IndexSideChoice choice) const;

    // Convenience count path. Equivalent to build().total_weight().
    std::uint64_t count_join_size() const;

    // Default batched query path: first draw all query-side objects according
    // to their exact degrees, then group equal query objects and call the
    // range-tree IQS sampler once per distinct query object.
    LiftedResult sample(const BuiltIndex& index,
                        std::size_t t,
                        std::uint64_t master_seed) const;

    // Convenience two-phase wrapper that builds and samples in one call.
    LiftedResult sample(std::size_t t, std::uint64_t master_seed) const;

private:
    std::vector<Box> r_boxes_;
    std::vector<Box> s_boxes_;
    std::size_t dimension_ = 0;
    Options options_{};
};

std::string to_string(IndexSide side);
IndexSideChoice parse_index_side_choice(const std::string& value);

// Convenience wrapper.
LiftedResult sample(const std::vector<Box>& r_boxes,
                    const std::vector<Box>& s_boxes,
                    std::size_t t,
                    std::uint64_t master_seed,
                    Options options = Options{});

} // namespace liftedrt

#endif // LIFTEDRT_HPP
