// HNSW graph over L2-normalized float vectors, inner-product similarity.
//
// Same algorithm as src/codesearch/native_hnsw.py. What changes is the memory
// layout: vectors sit in one block, layer 0 links sit in one fixed-stride
// block, and "visited" is an array of stamps instead of a hash set.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

struct Hit {
    float sim;
    int32_t id;
    // Ties break on id so results do not depend on heap order.
    bool operator<(const Hit& o) const { return sim != o.sim ? sim < o.sim : id < o.id; }
    bool operator>(const Hit& o) const { return o < *this; }
};

class HnswGraph {
public:
    // diverse = false keeps the closest m neighbors. diverse = true uses the
    // heuristic from the HNSW paper (Algorithm 4).
    HnswGraph(int dim, int m, int ef_construction, bool diverse);

    // levels[i] is the top layer of node i. The caller draws them, so the
    // Python and C++ versions can be built from the same random levels.
    // `poll` runs every so often during the build (used for Ctrl-C).
    void build(const float* vectors, const int32_t* levels, size_t n,
               const std::function<void()>& poll);

    // Top k by similarity, best first.
    std::vector<Hit> search(const float* query, int k, int ef);

    // Restore a saved graph. Throws std::invalid_argument on a malformed one,
    // since search trusts every id it reads from the link arrays.
    void restore(std::vector<float> vectors, std::vector<int32_t> levels,
                 std::vector<int32_t> links0, std::vector<int32_t> upper, int32_t enter);

    int dim() const { return dim_; }
    int m() const { return m_; }
    size_t size() const { return levels_.size(); }
    int32_t enter() const { return enter_; }
    const std::vector<float>& vectors() const { return vectors_; }
    const std::vector<int32_t>& levels() const { return levels_; }
    const std::vector<int32_t>& links0() const { return links0_; }
    const std::vector<int32_t>& upper() const { return upper_; }

private:
    const float* vec(int32_t id) const { return vectors_.data() + size_t(id) * dim_; }
    float sim(const float* q, int32_t id) const;

    int cap(int level) const { return level == 0 ? 2 * m_ : m_; }
    int32_t* links(int32_t id, int level);
    int degree(int32_t id, int level);

    void allocate(size_t n);
    void insert(int32_t id);
    void connect(int32_t from, int32_t to, int level);
    Hit greedy(const float* q, Hit cur, int level);
    std::vector<Hit> search_layer(const float* q, Hit enter, int ef, int level);
    void select(std::vector<Hit>& sorted, int m) const;

    int dim_, m_, ef_construction_;
    bool diverse_;
    int32_t enter_ = -1;
    int max_level_ = -1;

    std::vector<float> vectors_;        // n * dim
    std::vector<int32_t> levels_;       // n
    std::vector<int32_t> links0_;       // n * 2m, unused slots are -1
    std::vector<int32_t> upper_;        // m slots per (node, level >= 1)
    std::vector<size_t> upper_offset_;  // where each node's block starts in upper_

    std::vector<uint32_t> stamp_;  // stamp_[id] == epoch_ means visited
    uint32_t epoch_ = 0;
};
