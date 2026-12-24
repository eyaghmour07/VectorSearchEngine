#include "hnsw.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>
#include <string>

namespace {

// A plain running sum has to be added in order, which blocks vectorizing.
// Sixteen independent sums let the compiler use SIMD without -ffast-math.
float dot(const float* a, const float* b, int dim) {
    constexpr int kLanes = 16;
    float acc[kLanes] = {};
    int i = 0;
    for (; i + kLanes <= dim; i += kLanes)
        for (int j = 0; j < kLanes; ++j) acc[j] += a[i + j] * b[i + j];
    float total = 0.0f;
    for (float x : acc) total += x;
    for (; i < dim; ++i) total += a[i] * b[i];
    return total;
}

}  // namespace

HnswGraph::HnswGraph(int dim, int m, int ef_construction, bool diverse)
    : dim_(dim), m_(m), ef_construction_(ef_construction), diverse_(diverse) {
    if (dim < 1) throw std::invalid_argument("dim must be >= 1");
    if (m < 2) throw std::invalid_argument("m must be >= 2");
    if (ef_construction < 1) throw std::invalid_argument("ef_construction must be >= 1");
}

float HnswGraph::sim(const float* q, int32_t id) const { return dot(q, vec(id), dim_); }

int32_t* HnswGraph::links(int32_t id, int level) {
    if (level == 0) return links0_.data() + size_t(id) * cap(0);
    return upper_.data() + upper_offset_[id] + size_t(level - 1) * m_;
}

int HnswGraph::degree(int32_t id, int level) {
    const int32_t* row = links(id, level);
    int d = 0;
    while (d < cap(level) && row[d] >= 0) ++d;
    return d;
}

void HnswGraph::allocate(size_t n) {
    upper_offset_.resize(n);
    size_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        if (levels_[i] < 0) throw std::invalid_argument("levels must be >= 0");
        upper_offset_[i] = total;
        total += size_t(levels_[i]) * m_;
    }
    links0_.assign(n * cap(0), -1);
    upper_.assign(total, -1);
    stamp_.assign(n, 0);
    epoch_ = 0;
    enter_ = -1;
    max_level_ = -1;
}

void HnswGraph::build(const float* vectors, const int32_t* levels, size_t n,
                      const std::function<void()>& poll) {
    vectors_.assign(vectors, vectors + n * dim_);
    levels_.assign(levels, levels + n);
    allocate(n);
    for (size_t i = 0; i < n; ++i) {
        insert(int32_t(i));
        if (i % 256 == 0) poll();
    }
}

void HnswGraph::insert(int32_t id) {
    const int level = levels_[id];
    if (enter_ < 0) {
        enter_ = id;
        max_level_ = level;
        return;
    }
    const float* q = vec(id);
    Hit enter{sim(q, enter_), enter_};
    // Above the new node's top layer: just walk downhill to a good start.
    for (int lc = max_level_; lc > level; --lc) enter = greedy(q, enter, lc);

    for (int lc = std::min(level, max_level_); lc >= 0; --lc) {
        std::vector<Hit> found = search_layer(q, enter, ef_construction_, lc);
        select(found, m_);
        int32_t* own = links(id, lc);
        for (size_t i = 0; i < found.size(); ++i) own[i] = found[i].id;
        for (const Hit& h : found) connect(h.id, id, lc);
        enter = found.front();
    }
    if (level > max_level_) {
        max_level_ = level;
        enter_ = id;
    }
}

// Add the back edge from -> to. If the list is full, re-select from the old
// links plus the new one.
void HnswGraph::connect(int32_t from, int32_t to, int level) {
    int32_t* row = links(from, level);
    const int max = cap(level);
    const int d = degree(from, level);
    if (d < max) {
        row[d] = to;
        return;
    }
    const float* base = vec(from);
    std::vector<Hit> pool;
    pool.reserve(max + 1);
    for (int i = 0; i < max; ++i) pool.push_back({sim(base, row[i]), row[i]});
    pool.push_back({sim(base, to), to});
    std::sort(pool.begin(), pool.end(), std::greater<Hit>());
    select(pool, max);
    for (int i = 0; i < max; ++i) row[i] = i < int(pool.size()) ? pool[i].id : -1;
}

// `sorted` holds candidate neighbors of one base node, best first.
//
// Closest: keep the first m.
// Diverse: keep a candidate only if it is closer to the base node than to every
// neighbor kept so far. If some kept neighbor is closer to it, the graph can
// already reach it through that neighbor, so the slot is better spent on
// another direction. This can return fewer than m.
void HnswGraph::select(std::vector<Hit>& sorted, int m) const {
    if (diverse_) {
        size_t kept = 0;
        for (size_t i = 0; i < sorted.size() && int(kept) < m; ++i) {
            const Hit c = sorted[i];
            bool keep = true;
            for (size_t j = 0; j < kept && keep; ++j)
                keep = c.sim > sim(vec(c.id), sorted[j].id);
            if (keep) sorted[kept++] = c;
        }
        sorted.resize(kept);
    } else if (int(sorted.size()) > m) {
        sorted.resize(m);
    }
}

Hit HnswGraph::greedy(const float* q, Hit cur, int level) {
    for (bool moved = true; moved;) {
        moved = false;
        const int32_t* row = links(cur.id, level);
        for (int i = 0; i < cap(level) && row[i] >= 0; ++i) {
            const float s = sim(q, row[i]);
            if (s > cur.sim) {
                cur = {s, row[i]};
                moved = true;
            }
        }
    }
    return cur;
}

std::vector<Hit> HnswGraph::search_layer(const float* q, Hit enter, int ef, int level) {
    // Bumping the epoch clears every visited mark at once.
    if (++epoch_ == 0) {
        std::fill(stamp_.begin(), stamp_.end(), 0);
        epoch_ = 1;
    }
    std::priority_queue<Hit> frontier;                                   // best on top
    std::priority_queue<Hit, std::vector<Hit>, std::greater<Hit>> best;  // worst on top
    frontier.push(enter);
    best.push(enter);
    stamp_[enter.id] = epoch_;

    while (!frontier.empty()) {
        const Hit cur = frontier.top();
        // Everything left to expand is worse than the worst kept hit.
        if (int(best.size()) >= ef && cur.sim < best.top().sim) break;
        frontier.pop();

        const int32_t* row = links(cur.id, level);
        for (int i = 0; i < cap(level) && row[i] >= 0; ++i) {
            const int32_t id = row[i];
            if (stamp_[id] == epoch_) continue;
            stamp_[id] = epoch_;
            const float s = sim(q, id);
            if (int(best.size()) < ef || s > best.top().sim) {
                frontier.push({s, id});
                best.push({s, id});
                if (int(best.size()) > ef) best.pop();
            }
        }
    }

    std::vector<Hit> out(best.size());
    for (size_t i = out.size(); i-- > 0; best.pop()) out[i] = best.top();
    return out;
}

std::vector<Hit> HnswGraph::search(const float* query, int k, int ef) {
    if (enter_ < 0) return {};
    Hit enter{sim(query, enter_), enter_};
    for (int lc = max_level_; lc > 0; --lc) enter = greedy(query, enter, lc);
    std::vector<Hit> out = search_layer(query, enter, std::max(ef, k), 0);
    if (int(out.size()) > k) out.resize(k);
    return out;
}

void HnswGraph::restore(std::vector<float> vectors, std::vector<int32_t> levels,
                        std::vector<int32_t> links0, std::vector<int32_t> upper,
                        int32_t enter) {
    const size_t n = levels.size();
    if (vectors.size() != n * dim_) throw std::invalid_argument("vectors have the wrong size");
    levels_ = std::move(levels);
    vectors_ = std::move(vectors);
    allocate(n);
    if (links0.size() != links0_.size() || upper.size() != upper_.size())
        throw std::invalid_argument("link arrays have the wrong size");
    links0_ = std::move(links0);
    upper_ = std::move(upper);
    if (n == 0) return;
    if (enter < 0 || size_t(enter) >= n) throw std::invalid_argument("bad entry point");

    for (size_t i = 0; i < n; ++i) {
        for (int lc = 0; lc <= levels_[i]; ++lc) {
            const int32_t* row = links(int32_t(i), lc);
            for (int j = 0; j < cap(lc); ++j) {
                if (row[j] == -1) continue;
                if (row[j] < 0 || size_t(row[j]) >= n || levels_[row[j]] < lc)
                    throw std::invalid_argument("bad link at node " + std::to_string(i));
            }
        }
    }
    enter_ = enter;
    max_level_ = levels_[enter];
}
