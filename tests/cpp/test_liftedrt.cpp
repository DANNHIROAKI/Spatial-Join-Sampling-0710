#include "liftedrt.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using liftedrt::Box;
using liftedrt::BoxId;
using liftedrt::IndexSide;
using liftedrt::IndexSideChoice;
using liftedrt::LiftedRT;
using liftedrt::Options;
using liftedrt::SamplePair;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n"; \
        std::abort(); \
    } \
} while (0)

namespace {

bool intersects_half_open(const Box& a, const Box& b) {
    CHECK(a.low.size() == b.low.size());
    for (std::size_t k = 0; k < a.low.size(); ++k) {
        if (!(a.low[k] < b.high[k] && b.low[k] < a.high[k])) return false;
    }
    return true;
}

std::vector<SamplePair> brute_pairs(const std::vector<Box>& r,
                                    const std::vector<Box>& s) {
    std::vector<SamplePair> out;
    for (const auto& x : r) {
        for (const auto& y : s) {
            if (intersects_half_open(x, y)) out.push_back(SamplePair{x.id, y.id});
        }
    }
    return out;
}

std::set<std::pair<BoxId, BoxId>> as_set(const std::vector<SamplePair>& pairs) {
    std::set<std::pair<BoxId, BoxId>> s;
    for (auto p : pairs) s.insert({p.r_id, p.s_id});
    return s;
}

void require_all_samples_are_join_pairs(const std::vector<SamplePair>& samples,
                                        const std::vector<SamplePair>& join) {
    const auto valid = as_set(join);
    for (auto p : samples) {
        if (valid.count({p.r_id, p.s_id}) == 0) {
            std::cerr << "invalid sample pair: (" << p.r_id << ", " << p.s_id << ")\n";
            std::abort();
        }
    }
}

Options fixed_side(IndexSideChoice choice) {
    Options opt;
    opt.index_side = choice;
    return opt;
}

void test_simple_2d() {
    std::vector<Box> r{{1, {0, 0}, {2, 2}}};
    std::vector<Box> s{{10, {1, 1}, {3, 3}}};
    LiftedRT alg(r, s);
    CHECK(alg.dimension() == 2);
    auto idx = alg.build();
    CHECK(idx.total_weight() == 1);
    auto res = alg.sample(idx, 20, 123);
    CHECK(res.total_weight == 1);
    CHECK(res.samples.size() == 20);
    for (auto p : res.samples) CHECK((p == SamplePair{1, 10}));
}

void test_half_open_boundaries() {
    {
        std::vector<Box> r{{1, {0, 0}, {1, 1}}};
        std::vector<Box> s{{10, {1, 0}, {2, 1}}};
        LiftedRT alg(r, s, fixed_side(IndexSideChoice::S));
        auto idx = alg.build();
        CHECK(idx.total_weight() == 0);
        auto res = alg.sample(idx, 10, 11);
        CHECK(res.samples.empty());
    }
    {
        std::vector<Box> r{{1, {0, 0}, {2, 1}}};
        std::vector<Box> s{{10, {1, 1}, {3, 2}}};
        LiftedRT alg(r, s, fixed_side(IndexSideChoice::S));
        CHECK(alg.count_join_size() == 0);
    }
    {
        std::vector<Box> r{{1, {0, 0}, {2, 1}}};
        std::vector<Box> s{{10, {1, 0.999}, {3, 2}}};
        LiftedRT alg(r, s, fixed_side(IndexSideChoice::S));
        CHECK(alg.count_join_size() == 1);
    }
}

void test_duplicate_geometries_are_distinct() {
    std::vector<Box> r{{1, {0, 0}, {5, 5}}, {2, {0, 0}, {5, 5}}};
    std::vector<Box> s{{10, {0, 0}, {5, 5}}, {20, {0, 0}, {5, 5}}};
    LiftedRT alg(r, s, fixed_side(IndexSideChoice::S));
    auto idx = alg.build();
    CHECK(idx.total_weight() == 4);
    auto res = alg.sample(idx, 200, 777);
    CHECK(res.samples.size() == 200);
    require_all_samples_are_join_pairs(res.samples, brute_pairs(r, s));
}

void test_index_side_swap_preserves_orientation() {
    std::vector<Box> r{{1, {0, 0}, {5, 5}}, {2, {10, 10}, {11, 11}}};
    std::vector<Box> s{{10, {1, 1}, {2, 2}}, {20, {3, 3}, {4, 4}}};
    LiftedRT alg_s(r, s, fixed_side(IndexSideChoice::S));
    auto idx_s = alg_s.build();
    CHECK(idx_s.index_side() == IndexSide::S);
    CHECK(idx_s.total_weight() == 2);
    auto res_s = alg_s.sample(idx_s, 50, 9);
    for (auto p : res_s.samples) CHECK(p.r_id == 1 && (p.s_id == 10 || p.s_id == 20));

    LiftedRT alg_r(r, s, fixed_side(IndexSideChoice::R));
    auto idx_r = alg_r.build();
    CHECK(idx_r.index_side() == IndexSide::R);
    CHECK(idx_r.total_weight() == 2);
    auto res_r = alg_r.sample(idx_r, 50, 9);
    for (auto p : res_r.samples) CHECK(p.r_id == 1 && (p.s_id == 10 || p.s_id == 20));
}

void test_degenerate_d1() {
    std::vector<Box> r{
        {1, {0}, {10}},
        {2, {25}, {30}}
    };
    std::vector<Box> s{
        {10, {3}, {4}},
        {20, {5}, {25}},
        {30, {30}, {40}}
    };
    auto join = brute_pairs(r, s);
    CHECK(join.size() == 2);
    LiftedRT alg(r, s, fixed_side(IndexSideChoice::S));
    auto idx = alg.build();
    CHECK(idx.total_weight() == join.size());
    auto res = alg.sample(idx, 100, 999);
    CHECK(res.samples.size() == 100);
    require_all_samples_are_join_pairs(res.samples, join);
}

void test_empty_and_zero_t() {
    std::vector<Box> r{{1, {0, 0}, {1, 1}}};
    std::vector<Box> s{{10, {2, 2}, {3, 3}}};
    LiftedRT alg(r, s, fixed_side(IndexSideChoice::S));
    auto idx = alg.build();
    auto empty = alg.sample(idx, 10, 1);
    CHECK(empty.total_weight == 0);
    CHECK(empty.samples.empty());

    std::vector<Box> s2{{10, {0, 0}, {2, 2}}};
    LiftedRT alg2(r, s2, fixed_side(IndexSideChoice::S));
    auto idx2 = alg2.build();
    auto zero = alg2.sample(idx2, 0, 1);
    CHECK(zero.total_weight == 1);
    CHECK(zero.samples.empty());
}

void test_reproducibility() {
    std::vector<Box> r{{1, {0, 0}, {5, 5}}, {2, {0, 0}, {5, 5}}};
    std::vector<Box> s{{10, {0, 0}, {5, 5}}, {20, {0, 0}, {5, 5}}};
    LiftedRT alg(r, s, fixed_side(IndexSideChoice::S));
    auto idx = alg.build();
    auto a = alg.sample(idx, 200, 123456789);
    auto b = alg.sample(idx, 200, 123456789);
    CHECK(a.samples == b.samples);
    CHECK(a.total_weight == 4);
}

void test_uniform_smoke() {
    std::vector<Box> r{{1, {0, 0}, {5, 5}}, {2, {0, 0}, {5, 5}}};
    std::vector<Box> s{{10, {0, 0}, {5, 5}}, {20, {0, 0}, {5, 5}}};
    LiftedRT alg(r, s, fixed_side(IndexSideChoice::S));
    auto idx = alg.build();
    const auto res = alg.sample(idx, 20000, 424242);
    CHECK(res.total_weight == 4);
    std::map<std::pair<BoxId, BoxId>, int> counts;
    for (auto p : res.samples) counts[{p.r_id, p.s_id}]++;
    for (auto key : {std::pair<BoxId, BoxId>{1, 10}, {1, 20}, {2, 10}, {2, 20}}) {
        const int cnt = counts[key];
        CHECK(cnt > 4200 && cnt < 5800);
    }
}

void test_randomized_against_bruteforce() {
    std::mt19937_64 gen(20260703);
    for (int trial = 0; trial < 300; ++trial) {
        const std::size_t d = 1 + (gen() % 4);
        const std::size_t nr = gen() % 9;
        const std::size_t ns = gen() % 9;
        std::vector<Box> r;
        std::vector<Box> s;
        r.reserve(nr);
        s.reserve(ns);

        auto make_box = [&](BoxId id) {
            Box x;
            x.id = id;
            x.low.resize(d);
            x.high.resize(d);
            for (std::size_t k = 0; k < d; ++k) {
                const int lo = static_cast<int>(gen() % 8) - 2;
                const int len = 1 + static_cast<int>(gen() % 4);
                x.low[k] = static_cast<double>(lo);
                x.high[k] = static_cast<double>(lo + len);
            }
            return x;
        };

        for (std::size_t i = 0; i < nr; ++i) r.push_back(make_box(1000 + i));
        for (std::size_t i = 0; i < ns; ++i) s.push_back(make_box(2000 + i));

        const auto join = brute_pairs(r, s);
        for (IndexSideChoice side : {IndexSideChoice::S, IndexSideChoice::R, IndexSideChoice::Auto}) {
            LiftedRT alg(r, s, fixed_side(side));
            auto idx = alg.build();
            CHECK(idx.total_weight() == join.size());

            const auto res = alg.sample(idx, 50, 0xabcdef1234567890ULL + static_cast<std::uint64_t>(trial));
            CHECK(res.total_weight == join.size());
            if (join.empty()) {
                CHECK(res.samples.empty());
            } else {
                CHECK(res.samples.size() == 50);
                require_all_samples_are_join_pairs(res.samples, join);
            }
        }
    }
}

void test_validation() {
    bool threw = false;
    try {
        std::vector<Box> r{{1, {0, 0}, {0, 1}}};
        std::vector<Box> s;
        LiftedRT bad(r, s);
        (void)bad;
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

} // namespace

int main() {
    test_simple_2d();
    test_half_open_boundaries();
    test_duplicate_geometries_are_distinct();
    test_index_side_swap_preserves_orientation();
    test_degenerate_d1();
    test_empty_and_zero_t();
    test_reproducibility();
    test_uniform_smoke();
    test_randomized_against_bruteforce();
    test_validation();
    std::cout << "All LiftedRT tests passed.\n";
    return 0;
}
