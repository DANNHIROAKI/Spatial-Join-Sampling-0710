#ifndef SWEEPRT_HPP
#define SWEEPRT_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sweeprt {

using BoxId = std::uint64_t;

struct Box {
    BoxId id{};
    std::vector<double> low;
    std::vector<double> high;
};

struct SamplePair {
    BoxId c_id{};
    BoxId bar_id{};

    friend bool operator==(const SamplePair& a, const SamplePair& b) noexcept {
        return a.c_id == b.c_id && a.bar_id == b.bar_id;
    }
    friend bool operator!=(const SamplePair& a, const SamplePair& b) noexcept {
        return !(a == b);
    }
};

struct Options {
    // When true, constructor validates dimensionality, non-empty half-open
    // intervals, NaN coordinates, and duplicate ids within each side.
    bool validate_input = true;
};

struct SweepResult {
    // Empty iff t == 0 or the cross-collection intersection join is empty.
    std::vector<SamplePair> samples;

    // START-event weights in the exact event order used by both passes.
    std::vector<std::uint64_t> event_weights;

    // Sum of event_weights; equals the exact join cardinality.
    std::uint64_t total_weight = 0;
};

class SweepRT {
public:
    SweepRT(std::vector<Box> c_boxes,
            std::vector<Box> bar_boxes,
            Options options = Options{});

    std::size_t dimension() const noexcept;
    const std::vector<Box>& c_boxes() const noexcept;
    const std::vector<Box>& bar_boxes() const noexcept;

    // Pure Count pass. Returns exact START-event weights.
    std::vector<std::uint64_t> count_event_weights() const;

    // Exact cardinality of the complete cross-collection intersection join.
    std::uint64_t count_join_size() const;

    // Full SweepRT two-pass Count/Sample algorithm. Samples are iid, uniform,
    // and with replacement over the join when total_weight > 0.
    SweepResult sample(std::size_t t, std::uint64_t master_seed) const;

    // Runner-facing phase split: reuse exact START-event weights computed by
    // count_event_weights() and execute only the assignment + second sweep.
    // This is instrumentation for experiments; it does not change the algorithm.
    SweepResult sample_with_event_weights(const std::vector<std::uint64_t>& event_weights,
                                          std::size_t t,
                                          std::uint64_t master_seed) const;

private:
    std::vector<Box> c_boxes_;
    std::vector<Box> bar_boxes_;
    std::size_t dimension_ = 0;
    Options options_{};
};

// Convenience wrapper.
SweepResult sample(const std::vector<Box>& c_boxes,
                   const std::vector<Box>& bar_boxes,
                   std::size_t t,
                   std::uint64_t master_seed,
                   Options options = Options{});

} // namespace sweeprt

#endif // SWEEPRT_HPP
