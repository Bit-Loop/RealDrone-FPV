// SPDX-License-Identifier: GPL-3.0-or-later OR MIT
//
// RealDrone-FPV (libfpv-hetero) — Async CPU Mesh-to-SdfMaterialBrick Compiler,
// Exact Angle-Weighted Pseudonormal Signed Distance, Morton Hash Table Builder
// & 256-Byte Aligned PCIe 5.0 Dirty-Brick Staging Ring

#include "sdf_brick_compiler.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <unordered_map>

namespace fpv::world {

namespace {

inline uint32_t NextPow2(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

inline int32_t FloorDiv8(int32_t v) noexcept {
    if (v >= 0) return v >> 3;
    // UB-free negative floor division by 8 (safe even for INT32_MIN)
    const uint32_t mag = static_cast<uint32_t>(-(v + 1));
    return -static_cast<int32_t>((mag >> 3) + 1u);
}

inline bool IsFiniteVec3f(const Vec3f& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool IsFiniteQuatd(const Quatd& q) noexcept {
    return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
}

inline void MergeBricksCsgUnion(gpu::SdfMaterialBrick& dst, const gpu::SdfMaterialBrick& src) noexcept {
    for (uint32_t off = 0u; off < 512u; ++off) {
        const float d_dst = gpu::HalfBitsToFloat(dst.sdf_dist[off]);
        const float d_src = gpu::HalfBitsToFloat(src.sdf_dist[off]);
        const bool  s_dst = ((dst.solid_mask[off >> 6] >> (off & 63u)) & 1ULL) != 0ULL;
        const bool  s_src = ((src.solid_mask[off >> 6] >> (off & 63u)) & 1ULL) != 0ULL;
        if (std::isfinite(d_src) && (!std::isfinite(d_dst) || d_src < d_dst)) {
            dst.sdf_dist[off] = src.sdf_dist[off];
            if (src.itu_mat_id[off] != 0u) {
                dst.itu_mat_id[off] = src.itu_mat_id[off];
            }
        }
        if (s_src && !s_dst) {
            dst.solid_mask[off >> 6] |= (1ULL << (off & 63u));
            if (dst.itu_mat_id[off] == 0u && src.itu_mat_id[off] != 0u) {
                dst.itu_mat_id[off] = src.itu_mat_id[off];
            }
        }
    }
}

inline constexpr size_t kMaxLookaheadDedupKeysPerChunk = 1024u;

struct Aabb3f {
    Vec3f min_p{std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max()};
    Vec3f max_p{std::numeric_limits<float>::lowest(),
                std::numeric_limits<float>::lowest(),
                std::numeric_limits<float>::lowest()};

    void Expand(const Vec3f& p) noexcept {
        min_p.x = std::min(min_p.x, p.x);
        min_p.y = std::min(min_p.y, p.y);
        min_p.z = std::min(min_p.z, p.z);
        max_p.x = std::max(max_p.x, p.x);
        max_p.y = std::max(max_p.y, p.y);
        max_p.z = std::max(max_p.z, p.z);
    }

    void Expand(const Aabb3f& o) noexcept {
        Expand(o.min_p);
        Expand(o.max_p);
    }

    float DistanceSqToPoint(const Vec3f& p) const noexcept {
        const float dx = std::max({min_p.x - p.x, 0.0f, p.x - max_p.x});
        const float dy = std::max({min_p.y - p.y, 0.0f, p.y - max_p.y});
        const float dz = std::max({min_p.z - p.z, 0.0f, p.z - max_p.z});
        return dx * dx + dy * dy + dz * dz;
    }
};

// Exact Voronoi-region point-to-triangle distance + feature classification
// (Christer Ericson, Real-Time Collision Detection, Section 5.1.5)
enum class TriFeature : uint8_t {
    VertexA = 0,
    VertexB = 1,
    VertexC = 2,
    EdgeAB  = 3,
    EdgeBC  = 4,
    EdgeCA  = 5,
    Face    = 6
};

struct ClosestTriResult {
    Vec3f      closest;
    float      dist_sq;
    TriFeature feature;
};

inline ClosestTriResult ClosestPointOnTriangle(const Vec3f& p,
                                               const Vec3f& a,
                                               const Vec3f& b,
                                               const Vec3f& c) noexcept {
    const Vec3f ab = b - a;
    const Vec3f ac = c - a;
    const Vec3f ap = p - a;

    const float d1 = ab.dot(ap);
    const float d2 = ac.dot(ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        return {a, (p - a).lengthSq(), TriFeature::VertexA};
    }

    const Vec3f bp = p - b;
    const float d3 = ab.dot(bp);
    const float d4 = ac.dot(bp);
    if (d3 >= 0.0f && d4 <= d3) {
        return {b, (p - b).lengthSq(), TriFeature::VertexB};
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        const Vec3f q = a + ab * v;
        return {q, (p - q).lengthSq(), TriFeature::EdgeAB};
    }

    const Vec3f cp = p - c;
    const float d5 = ab.dot(cp);
    const float d6 = ac.dot(cp);
    if (d6 >= 0.0f && d5 <= d6) {
        return {c, (p - c).lengthSq(), TriFeature::VertexC};
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        const Vec3f q = a + ac * w;
        return {q, (p - q).lengthSq(), TriFeature::EdgeCA};
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const Vec3f q = b + (c - b) * w;
        return {q, (p - q).lengthSq(), TriFeature::EdgeBC};
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v     = vb * denom;
    const float w     = vc * denom;
    const Vec3f q     = a + ab * v + ac * w;
    return {q, (p - q).lengthSq(), TriFeature::Face};
}

// Precomputed triangle with Baerentzen & Aanaes (2005) angle-weighted pseudonormals
// for exact signed distance on closed manifold meshes and oriented open surfaces.
struct PrecompTriangle {
    Vec3f   v0, v1, v2;
    Vec3f   n_face;
    Vec3f   n_vert[3]; // Angle-weighted pseudonormals at vertices 0, 1, 2
    Vec3f   n_edge[3]; // Adjacent-face sum pseudonormals on edges 01, 12, 20
    Aabb3f  bounds;
    Vec3f   centroid;
    uint8_t itu_mat_id = 1u;
};

struct QuantizedVertKey {
    int64_t qx, qy, qz;
    bool operator==(const QuantizedVertKey& o) const noexcept {
        return qx == o.qx && qy == o.qy && qz == o.qz;
    }
};

struct QuantizedVertHash {
    size_t operator()(const QuantizedVertKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.qx) * 73856093ULL ^
                     static_cast<uint64_t>(k.qy) * 19349663ULL ^
                     static_cast<uint64_t>(k.qz) * 83492791ULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct EdgeKey {
    uint32_t lo, hi;
    bool operator==(const EdgeKey& o) const noexcept { return lo == o.lo && hi == o.hi; }
};

struct EdgeKeyHash {
    size_t operator()(const EdgeKey& e) const noexcept {
        return static_cast<size_t>((static_cast<uint64_t>(e.lo) << 32) | e.hi);
    }
};

inline QuantizedVertKey QuantizePos(const Vec3f& v) noexcept {
    constexpr double kInvWeldTol = 1e4; // 0.1 mm weld tolerance
    return {static_cast<int64_t>(std::llround(static_cast<double>(v.x) * kInvWeldTol)),
            static_cast<int64_t>(std::llround(static_cast<double>(v.y) * kInvWeldTol)),
            static_cast<int64_t>(std::llround(static_cast<double>(v.z) * kInvWeldTol))};
}

// Lightweight median-split triangle BVH for fast exact closest-point queries
class TriangleSdfBvh {
public:
    void Build(const std::vector<WorldTriangle>& raw_tris) {
        tris_.clear();
        nodes_.clear();
        if (raw_tris.empty()) return;

        // 1. Weld vertices & accumulate angle-weighted vertex & edge pseudonormals
        std::unordered_map<QuantizedVertKey, uint32_t, QuantizedVertHash> vert_map;
        std::vector<Vec3f>                                                vert_n_accum;
        std::unordered_map<EdgeKey, Vec3f, EdgeKeyHash>                   edge_n_accum;

        struct TempIdx {
            uint32_t i0, i1, i2;
        };
        std::vector<TempIdx> tri_indices;
        tris_.reserve(raw_tris.size());
        tri_indices.reserve(raw_tris.size());

        auto get_vert_id = [&](const Vec3f& p) -> uint32_t {
            const QuantizedVertKey key = QuantizePos(p);
            auto [it, inserted] = vert_map.emplace(key, static_cast<uint32_t>(vert_n_accum.size()));
            if (inserted) {
                vert_n_accum.push_back({0.0f, 0.0f, 0.0f});
            }
            return it->second;
        };

        for (const auto& rt : raw_tris) {
            if (!IsFiniteVec3f(rt.v0) || !IsFiniteVec3f(rt.v1) || !IsFiniteVec3f(rt.v2)) continue;
            const Vec3f e01 = rt.v1 - rt.v0;
            const Vec3f e02 = rt.v2 - rt.v0;
            const Vec3f cr  = e01.cross(e02);
            const float len = cr.length();
            if (len < 1e-9f) continue;

            PrecompTriangle pt{};
            pt.v0         = rt.v0;
            pt.v1         = rt.v1;
            pt.v2         = rt.v2;
            pt.n_face     = cr / len;
            pt.itu_mat_id = (rt.itu_mat_id >= 1u && rt.itu_mat_id <= 8u) ? rt.itu_mat_id : 1u;
            pt.bounds.Expand(rt.v0);
            pt.bounds.Expand(rt.v1);
            pt.bounds.Expand(rt.v2);
            pt.centroid = (rt.v0 + rt.v1 + rt.v2) * (1.0f / 3.0f);

            const uint32_t i0 = get_vert_id(rt.v0);
            const uint32_t i1 = get_vert_id(rt.v1);
            const uint32_t i2 = get_vert_id(rt.v2);

            // Interior angles at each vertex for exact angle-weighted pseudonormals
            const Vec3f d01 = (rt.v1 - rt.v0).normalized();
            const Vec3f d02 = (rt.v2 - rt.v0).normalized();
            const Vec3f d12 = (rt.v2 - rt.v1).normalized();
            const float a0  = std::acos(std::clamp(d01.dot(d02), -1.0f, 1.0f));
            const float a1  = std::acos(std::clamp((-d01).dot(d12), -1.0f, 1.0f));
            const float a2  = std::acos(std::clamp((-d02).dot(-d12), -1.0f, 1.0f));

            vert_n_accum[i0] += pt.n_face * a0;
            vert_n_accum[i1] += pt.n_face * a1;
            vert_n_accum[i2] += pt.n_face * a2;

            auto add_edge = [&](uint32_t u, uint32_t v) {
                const EdgeKey ek{std::min(u, v), std::max(u, v)};
                edge_n_accum[ek] += pt.n_face;
            };
            add_edge(i0, i1);
            add_edge(i1, i2);
            add_edge(i2, i0);

            tris_.push_back(pt);
            tri_indices.push_back({i0, i1, i2});
        }

        for (size_t i = 0; i < tris_.size(); ++i) {
            const TempIdx ti = tri_indices[i];
            PrecompTriangle& pt = tris_[i];
            pt.n_vert[0] = vert_n_accum[ti.i0].normalized();
            pt.n_vert[1] = vert_n_accum[ti.i1].normalized();
            pt.n_vert[2] = vert_n_accum[ti.i2].normalized();
            if (pt.n_vert[0].lengthSq() < 0.25f) pt.n_vert[0] = pt.n_face;
            if (pt.n_vert[1].lengthSq() < 0.25f) pt.n_vert[1] = pt.n_face;
            if (pt.n_vert[2].lengthSq() < 0.25f) pt.n_vert[2] = pt.n_face;

            auto lookup_edge_n = [&](uint32_t u, uint32_t v) -> Vec3f {
                const EdgeKey ek{std::min(u, v), std::max(u, v)};
                Vec3f         n = edge_n_accum[ek].normalized();
                return (n.lengthSq() >= 0.25f) ? n : pt.n_face;
            };
            pt.n_edge[0] = lookup_edge_n(ti.i0, ti.i1);
            pt.n_edge[1] = lookup_edge_n(ti.i1, ti.i2);
            pt.n_edge[2] = lookup_edge_n(ti.i2, ti.i0);
        }

        if (tris_.empty()) return;

        // 2. Build recursive median-split BVH
        nodes_.reserve(tris_.size() * 2u);
        BuildNode(0u, static_cast<uint32_t>(tris_.size()));
    }

    bool Empty() const noexcept { return tris_.empty(); }

    const Aabb3f& RootBounds() const noexcept { return nodes_[0].bounds; }

    bool QuerySignedDistance(const Vec3f& p,
                             float        max_dist_sq,
                             float&       out_sdf,
                             uint8_t&     out_mat_id) const noexcept {
        if (nodes_.empty()) return false;

        float    best_d2   = max_dist_sq;
        float    best_sign = 1.0f;
        uint8_t  best_mat  = 1u;
        bool     found     = false;

        uint32_t stack[64];
        int      sp = 0;
        stack[sp++] = 0u;

        while (sp > 0) {
            const Node& node = nodes_[stack[--sp]];
            if (node.bounds.DistanceSqToPoint(p) > best_d2) {
                continue;
            }
            if (node.count > 0u) {
                for (uint32_t i = 0u; i < node.count; ++i) {
                    const PrecompTriangle& t = tris_[node.first_or_left + i];
                    if (t.bounds.DistanceSqToPoint(p) > best_d2) continue;
                    const ClosestTriResult cr = ClosestPointOnTriangle(p, t.v0, t.v1, t.v2);
                    // On exact ties (shared edge/vertex), prefer the feature with stronger projection
                    if (cr.dist_sq < best_d2 - 1e-12f || (!found && cr.dist_sq <= best_d2)) {
                        Vec3f n_pseudo = t.n_face;
                        switch (cr.feature) {
                            case TriFeature::VertexA: n_pseudo = t.n_vert[0]; break;
                            case TriFeature::VertexB: n_pseudo = t.n_vert[1]; break;
                            case TriFeature::VertexC: n_pseudo = t.n_vert[2]; break;
                            case TriFeature::EdgeAB:  n_pseudo = t.n_edge[0]; break;
                            case TriFeature::EdgeBC:  n_pseudo = t.n_edge[1]; break;
                            case TriFeature::EdgeCA:  n_pseudo = t.n_edge[2]; break;
                            case TriFeature::Face:    n_pseudo = t.n_face;    break;
                        }
                        const float dot = (p - cr.closest).dot(n_pseudo);
                        best_d2         = cr.dist_sq;
                        best_sign       = (dot < 0.0f) ? -1.0f : 1.0f;
                        best_mat        = t.itu_mat_id;
                        found           = true;
                    }
                }
            } else {
                const uint32_t left  = node.first_or_left;
                const uint32_t right = node.right;
                const float    dl    = nodes_[left].bounds.DistanceSqToPoint(p);
                const float    dr    = nodes_[right].bounds.DistanceSqToPoint(p);
                if (dl < dr) {
                    if (dr <= best_d2 && sp < 64) stack[sp++] = right;
                    if (dl <= best_d2 && sp < 64) stack[sp++] = left;
                } else {
                    if (dl <= best_d2 && sp < 64) stack[sp++] = left;
                    if (dr <= best_d2 && sp < 64) stack[sp++] = right;
                }
            }
        }

        if (!found) return false;
        out_sdf    = best_sign * std::sqrt(std::max(0.0f, best_d2));
        out_mat_id = best_mat;
        return true;
    }

private:
    struct Node {
        Aabb3f   bounds;
        uint32_t first_or_left = 0u;
        uint32_t right         = 0u;
        uint32_t count         = 0u;
    };

    uint32_t BuildNode(uint32_t begin, uint32_t end) {
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(Node{});

        Aabb3f bounds{};
        Aabb3f cent_bounds{};
        for (uint32_t i = begin; i < end; ++i) {
            bounds.Expand(tris_[i].bounds);
            cent_bounds.Expand(tris_[i].centroid);
        }
        nodes_[idx].bounds = bounds;

        const uint32_t count = end - begin;
        if (count <= 4u) {
            nodes_[idx].first_or_left = begin;
            nodes_[idx].count         = count;
            return idx;
        }

        const Vec3f ext = cent_bounds.max_p - cent_bounds.min_p;
        int         axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

        const uint32_t mid = begin + count / 2u;
        std::nth_element(tris_.begin() + begin, tris_.begin() + mid, tris_.begin() + end,
                         [axis](const PrecompTriangle& a, const PrecompTriangle& b) {
                             if (axis == 0) return a.centroid.x < b.centroid.x;
                             if (axis == 1) return a.centroid.y < b.centroid.y;
                             return a.centroid.z < b.centroid.z;
                         });

        const uint32_t left  = BuildNode(begin, mid);
        const uint32_t right = BuildNode(mid, end);
        nodes_[idx].first_or_left = left;
        nodes_[idx].right         = right;
        nodes_[idx].count         = 0u;
        return idx;
    }

    std::vector<PrecompTriangle> tris_;
    std::vector<Node>            nodes_;
};

// Exact analytic signed distance to an oriented box (negative inside, positive outside)
inline float AnalyticBoxSignedDistance(const Vec3f& p_world, const WorldBox& box) noexcept {
    const Vec3d rel_w  = ToVec3d(p_world - box.center);
    const Vec3f p_loc  = ToVec3f(box.rotation.rotateInverse(rel_w));
    const Vec3f q{std::fabs(p_loc.x) - box.half_extents.x,
                  std::fabs(p_loc.y) - box.half_extents.y,
                  std::fabs(p_loc.z) - box.half_extents.z};
    const Vec3f q_pos{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)};
    const float outside_d = q_pos.length();
    const float inside_d  = std::min(std::max({q.x, q.y, q.z}), 0.0f);
    return outside_d + inside_d;
}

inline Aabb3f ComputeOrientedBoxAabb(const WorldBox& box) noexcept {
    Aabb3f aabb{};
    const float sx[2] = {-box.half_extents.x, box.half_extents.x};
    const float sy[2] = {-box.half_extents.y, box.half_extents.y};
    const float sz[2] = {-box.half_extents.z, box.half_extents.z};
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                const Vec3d corner_loc{sx[ix], sy[iy], sz[iz]};
                const Vec3f corner_w = box.center + ToVec3f(box.rotation.rotate(corner_loc));
                aabb.Expand(corner_w);
            }
        }
    }
    return aabb;
}

// Evaluate heightfield signed distance (vertical height difference approximation exact for flat/gentle terrain)
inline bool EvaluateHeightFieldSdf(const Vec3f& p, const WorldHeightField& hf, float& out_sdf) noexcept {
    if (hf.sample_count < 2u || !hf.z_up_terrain) return false;
    const float fx = (p.x - hf.offset.x) / std::max(hf.scale.x, 1e-6f);
    const float fy = (p.y - hf.offset.y) / std::max(hf.scale.y, 1e-6f);
    const float max_idx = static_cast<float>(hf.sample_count - 1u);
    if (fx < 0.0f || fy < 0.0f || fx > max_idx || fy > max_idx) return false;

    const uint32_t x0 = std::min(hf.sample_count - 2u, static_cast<uint32_t>(std::floor(fx)));
    const uint32_t y0 = std::min(hf.sample_count - 2u, static_cast<uint32_t>(std::floor(fy)));
    const float    tx = fx - static_cast<float>(x0);
    const float    ty = fy - static_cast<float>(y0);
    const uint32_t n  = hf.sample_count;

    const float h00 = hf.heights[static_cast<size_t>(y0) * n + x0];
    const float h10 = hf.heights[static_cast<size_t>(y0) * n + x0 + 1u];
    const float h01 = hf.heights[static_cast<size_t>(y0 + 1u) * n + x0];
    const float h11 = hf.heights[static_cast<size_t>(y0 + 1u) * n + x0 + 1u];

    const float h = (1.0f - ty) * ((1.0f - tx) * h00 + tx * h10) +
                    ty * ((1.0f - tx) * h01 + tx * h11);
    const float surf_z = hf.offset.z + h * hf.scale.z;
    out_sdf = p.z - surf_z;
    return true;
}

} // namespace

// =============================================================================
// MortonBrickHashTable
// =============================================================================
void MortonBrickHashTable::Build(std::vector<gpu::SdfMaterialBrick> bricks, float voxel_size_m) {
    voxel_size_m_ = std::max(voxel_size_m, 1e-4f);

    // Sort via lightweight index permutation to avoid swapping 2,048-byte alignas(256) bricks
    std::vector<uint32_t> order(bricks.size());
    for (uint32_t i = 0u; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&bricks](uint32_t ia, uint32_t ib) {
        const auto& a = bricks[ia];
        const auto& b = bricks[ib];
        if (a.morton_key != b.morton_key) return a.morton_key < b.morton_key;
        if (a.world_brick_coord.x != b.world_brick_coord.x) return a.world_brick_coord.x < b.world_brick_coord.x;
        if (a.world_brick_coord.y != b.world_brick_coord.y) return a.world_brick_coord.y < b.world_brick_coord.y;
        return a.world_brick_coord.z < b.world_brick_coord.z;
    });

    bricks_.clear();
    bricks_.reserve(bricks.size());
    for (uint32_t idx : order) {
        if (!bricks_.empty() && bricks_.back().world_brick_coord == bricks[idx].world_brick_coord) {
            MergeBricksCsgUnion(bricks_.back(), bricks[idx]);
        } else {
            bricks_.push_back(bricks[idx]);
        }
    }

    const uint32_t count = static_cast<uint32_t>(bricks_.size());
    const uint32_t cap   = std::max<uint32_t>(64u, NextPow2(std::max<uint32_t>(1u, count * 2u)));
    const uint32_t mask  = cap - 1u;

    slots_.assign(cap, gpu::SdfBrickHashSlot{0, 0, 0, gpu::kInvalidBrickIndex});

    for (uint32_t idx = 0u; idx < count; ++idx) {
        const Vec3i c = bricks_[idx].world_brick_coord;
        uint32_t    h = gpu::HashBrickCoord(c.x, c.y, c.z) & mask;
        for (uint32_t probe = 0u; probe < cap; ++probe) {
            gpu::SdfBrickHashSlot& slot = slots_[(h + probe) & mask];
            if (slot.brick_index == gpu::kInvalidBrickIndex ||
                (slot.bx == c.x && slot.by == c.y && slot.bz == c.z)) {
                slot.bx          = c.x;
                slot.by          = c.y;
                slot.bz          = c.z;
                slot.brick_index = idx;
                break;
            }
        }
    }
}

void MortonBrickHashTable::Clear() {
    bricks_.clear();
    slots_.clear();
}

uint32_t MortonBrickHashTable::LookupBrickIndex(int32_t bx, int32_t by, int32_t bz) const noexcept {
    if (slots_.empty()) return gpu::kInvalidBrickIndex;
    const uint32_t cap  = static_cast<uint32_t>(slots_.size());
    const uint32_t mask = cap - 1u;
    const uint32_t h    = gpu::HashBrickCoord(bx, by, bz) & mask;
    for (uint32_t probe = 0u; probe < cap; ++probe) {
        const gpu::SdfBrickHashSlot& slot = slots_[(h + probe) & mask];
        if (slot.brick_index == gpu::kInvalidBrickIndex) {
            return gpu::kInvalidBrickIndex;
        }
        if (slot.bx == bx && slot.by == by && slot.bz == bz) {
            return slot.brick_index;
        }
    }
    return gpu::kInvalidBrickIndex;
}

const gpu::SdfMaterialBrick* MortonBrickHashTable::LookupBrick(int32_t bx, int32_t by, int32_t bz) const noexcept {
    const uint32_t idx = LookupBrickIndex(bx, by, bz);
    return (idx < bricks_.size()) ? &bricks_[idx] : nullptr;
}

bool MortonBrickHashTable::SampleVoxel(const Vec3f& world_pos,
                                       float&       out_sdf_m,
                                       uint8_t&     out_itu_mat_id,
                                       bool&        out_solid) const noexcept {
    const float   inv_dx = 1.0f / voxel_size_m_;
    const int32_t vx     = static_cast<int32_t>(std::floor(world_pos.x * inv_dx));
    const int32_t vy     = static_cast<int32_t>(std::floor(world_pos.y * inv_dx));
    const int32_t vz     = static_cast<int32_t>(std::floor(world_pos.z * inv_dx));

    const int32_t bx = FloorDiv8(vx);
    const int32_t by = FloorDiv8(vy);
    const int32_t bz = FloorDiv8(vz);

    const gpu::SdfMaterialBrick* brick = LookupBrick(bx, by, bz);
    if (!brick) return false;

    const int lx = vx - (bx * 8);
    const int ly = vy - (by * 8);
    const int lz = vz - (bz * 8);

    const uint32_t off = gpu::SdfBrickVoxelOffset(lx, ly, lz);
    out_sdf_m          = gpu::HalfBitsToFloat(brick->sdf_dist[off]);
    out_itu_mat_id     = brick->itu_mat_id[off];
    out_solid          = gpu::SdfBrickIsSolid(*brick, lx, ly, lz);
    return true;
}

bool MortonBrickHashTable::SampleTrilinearSdf(const Vec3f& world_pos,
                                              float&       out_sdf_m,
                                              uint8_t&     out_itu_mat_id) const noexcept {
    // Voxel centers sit at (v + 0.5) * voxel_size_m
    const float   inv_dx = 1.0f / voxel_size_m_;
    const float   gx     = world_pos.x * inv_dx - 0.5f;
    const float   gy     = world_pos.y * inv_dx - 0.5f;
    const float   gz     = world_pos.z * inv_dx - 0.5f;
    const int32_t x0     = static_cast<int32_t>(std::floor(gx));
    const int32_t y0     = static_cast<int32_t>(std::floor(gy));
    const int32_t z0     = static_cast<int32_t>(std::floor(gz));
    const float   fx     = gx - static_cast<float>(x0);
    const float   fy     = gy - static_cast<float>(y0);
    const float   fz     = gz - static_cast<float>(z0);

    float   c[2][2][2]{};
    bool    all_found = true;
    uint8_t mat_near  = 0u;
    float   min_abs_d = std::numeric_limits<float>::max();

    for (int dx = 0; dx < 2; ++dx) {
        for (int dy = 0; dy < 2; ++dy) {
            for (int dz = 0; dz < 2; ++dz) {
                const int32_t vx = x0 + dx;
                const int32_t vy = y0 + dy;
                const int32_t vz = z0 + dz;
                const int32_t bx = FloorDiv8(vx);
                const int32_t by = FloorDiv8(vy);
                const int32_t bz = FloorDiv8(vz);
                const gpu::SdfMaterialBrick* brick = LookupBrick(bx, by, bz);
                if (!brick) {
                    all_found = false;
                    break;
                }
                const uint32_t off = gpu::SdfBrickVoxelOffset(vx - bx * 8, vy - by * 8, vz - bz * 8);
                const float    d   = gpu::HalfBitsToFloat(brick->sdf_dist[off]);
                c[dx][dy][dz]      = d;
                if (std::fabs(d) < min_abs_d && brick->itu_mat_id[off] != 0u) {
                    min_abs_d = std::fabs(d);
                    mat_near  = brick->itu_mat_id[off];
                }
            }
            if (!all_found) break;
        }
        if (!all_found) break;
    }

    if (!all_found) {
        bool solid_unused = false;
        return SampleVoxel(world_pos, out_sdf_m, out_itu_mat_id, solid_unused);
    }

    const float c00 = c[0][0][0] * (1.0f - fx) + c[1][0][0] * fx;
    const float c01 = c[0][0][1] * (1.0f - fx) + c[1][0][1] * fx;
    const float c10 = c[0][1][0] * (1.0f - fx) + c[1][1][0] * fx;
    const float c11 = c[0][1][1] * (1.0f - fx) + c[1][1][1] * fx;
    const float c0  = c00 * (1.0f - fy) + c10 * fy;
    const float c1  = c01 * (1.0f - fy) + c11 * fy;
    out_sdf_m       = c0 * (1.0f - fz) + c1 * fz;
    out_itu_mat_id  = mat_near;
    return true;
}

// =============================================================================
// SdfBrickStagingRing (256-byte aligned PCIe 5.0 DMA staging ring)
// =============================================================================
SdfBrickStagingRing::SdfBrickStagingRing(uint32_t capacity_pow2) {
    capacity_ = std::max<uint32_t>(16u, NextPow2(capacity_pow2));
    mask_     = capacity_ - 1u;
    const size_t bytes = static_cast<size_t>(capacity_) * sizeof(gpu::SdfMaterialBrick);
    buffer_            = static_cast<gpu::SdfMaterialBrick*>(
        ::operator new(bytes, std::align_val_t(alignof(gpu::SdfMaterialBrick))));
    std::memset(static_cast<void*>(buffer_), 0, bytes);
}

SdfBrickStagingRing::~SdfBrickStagingRing() {
    if (buffer_ != nullptr) {
        ::operator delete(buffer_, std::align_val_t(alignof(gpu::SdfMaterialBrick)));
        buffer_ = nullptr;
    }
}

uint32_t SdfBrickStagingRing::PushBatch(const gpu::SdfMaterialBrick* bricks, uint32_t count) {
    if (!bricks || count == 0u || !buffer_) return 0u;
    std::lock_guard<std::mutex> lock(push_mutex_);

    const uint64_t w    = write_idx_.load(std::memory_order_relaxed);
    const uint64_t r    = read_idx_.load(std::memory_order_acquire);
    const uint64_t free = static_cast<uint64_t>(capacity_) - (w - r);
    const uint32_t push = static_cast<uint32_t>(std::min<uint64_t>(free, count));

    if (push < count) {
        dropped_.fetch_add(count - push, std::memory_order_relaxed);
    }
    if (push == 0u) return 0u;

    const uint32_t off   = static_cast<uint32_t>(w & mask_);
    const uint32_t first = std::min(push, capacity_ - off);
    std::memcpy(static_cast<void*>(buffer_ + off),
                static_cast<const void*>(bricks),
                static_cast<size_t>(first) * sizeof(gpu::SdfMaterialBrick));
    if (push > first) {
        std::memcpy(static_cast<void*>(buffer_),
                    static_cast<const void*>(bricks + first),
                    static_cast<size_t>(push - first) * sizeof(gpu::SdfMaterialBrick));
    }

    write_idx_.store(w + push, std::memory_order_release);
    return push;
}

uint32_t SdfBrickStagingRing::DrainBatch(gpu::SdfMaterialBrick* dst_pinned, uint32_t max_count) noexcept {
    if (!dst_pinned || max_count == 0u || !buffer_) return 0u;

    const uint64_t r     = read_idx_.load(std::memory_order_relaxed);
    const uint64_t w     = write_idx_.load(std::memory_order_acquire);
    const uint64_t avail = (w >= r) ? (w - r) : 0ULL;
    if (avail == 0ULL) return 0u;

    const uint32_t take  = static_cast<uint32_t>(std::min<uint64_t>(avail, max_count));
    const uint32_t off   = static_cast<uint32_t>(r & mask_);
    const uint32_t first = std::min(take, capacity_ - off);
    std::memcpy(static_cast<void*>(dst_pinned),
                static_cast<const void*>(buffer_ + off),
                static_cast<size_t>(first) * sizeof(gpu::SdfMaterialBrick));
    if (take > first) {
        std::memcpy(static_cast<void*>(dst_pinned + first),
                    static_cast<const void*>(buffer_),
                    static_cast<size_t>(take - first) * sizeof(gpu::SdfMaterialBrick));
    }

    read_idx_.store(r + take, std::memory_order_release);
    return take;
}

uint32_t SdfBrickStagingRing::Available() const noexcept {
    const uint64_t w = write_idx_.load(std::memory_order_acquire);
    const uint64_t r = read_idx_.load(std::memory_order_relaxed);
    return (w >= r) ? static_cast<uint32_t>(w - r) : 0u;
}

// =============================================================================
// SdfBrickCompiler
// =============================================================================
SdfBrickCompiler::SdfBrickCompiler(const SdfCompilerConfig& cfg)
    : cfg_(cfg), staging_ring_(cfg.staging_ring_bricks) {
    workers_.reserve(cfg_.worker_threads);
    for (uint32_t i = 0u; i < cfg_.worker_threads; ++i) {
        workers_.emplace_back(&SdfBrickCompiler::WorkerLoop, this);
    }
}

SdfBrickCompiler::~SdfBrickCompiler() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        stop_ = true;
    }
    queue_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

std::vector<gpu::SdfMaterialBrick> SdfBrickCompiler::CompileGeometryToBricks(const ChunkGeometryDesc& desc,
                                                                             float                    voxel_size_m,
                                                                             float                    narrow_band_voxels,
                                                                             uint32_t                 max_bricks) {
    std::vector<gpu::SdfMaterialBrick> out_bricks;
    if (desc.triangles.empty() && desc.boxes.empty() && desc.height_fields.empty()) {
        return out_bricks;
    }

    const float dx         = std::max(voxel_size_m, 1e-4f);
    const float brick_size = dx * 8.0f;
    const float band_m     = std::max(narrow_band_voxels, 1.5f) * dx;
    const float max_d2     = (band_m + brick_size) * (band_m + brick_size);

    TriangleSdfBvh tri_bvh;
    tri_bvh.Build(desc.triangles);

    // Precompute AABBs for all valid analytic boxes & overall active brick coordinate set
    std::vector<WorldBox> valid_boxes;
    std::vector<Aabb3f>   box_aabbs;
    valid_boxes.reserve(desc.boxes.size());
    box_aabbs.reserve(desc.boxes.size());

    struct BrickSetHash {
        size_t operator()(const Vec3i& c) const noexcept {
            return static_cast<size_t>(gpu::HashBrickCoord(c.x, c.y, c.z));
        }
    };
    std::unordered_map<Vec3i, uint8_t, BrickSetHash> candidate_bricks;

    auto mark_aabb_bricks = [&](const Aabb3f& bb) {
        if (!IsFiniteVec3f(bb.min_p) || !IsFiniteVec3f(bb.max_p)) return;
        const int32_t bx0 = static_cast<int32_t>(std::floor((bb.min_p.x - band_m) / brick_size));
        const int32_t by0 = static_cast<int32_t>(std::floor((bb.min_p.y - band_m) / brick_size));
        const int32_t bz0 = static_cast<int32_t>(std::floor((bb.min_p.z - band_m) / brick_size));
        const int32_t bx1 = static_cast<int32_t>(std::floor((bb.max_p.x + band_m) / brick_size));
        const int32_t by1 = static_cast<int32_t>(std::floor((bb.max_p.y + band_m) / brick_size));
        const int32_t bz1 = static_cast<int32_t>(std::floor((bb.max_p.z + band_m) / brick_size));

        for (int32_t bx = bx0; bx <= bx1; ++bx) {
            for (int32_t by = by0; by <= by1; ++by) {
                for (int32_t bz = bz0; bz <= bz1; ++bz) {
                    if (candidate_bricks.size() >= max_bricks) return;
                    candidate_bricks.emplace(Vec3i{bx, by, bz}, 1u);
                }
            }
        }
    };

    if (!tri_bvh.Empty()) {
        // Cover full triangle mesh bounding volume (including interior of closed walls/slabs)
        // when moderate; for very large sparse meshes, mark per-triangle AABBs directly.
        const Aabb3f& root_bb = tri_bvh.RootBounds();
        const Vec3f   ext     = root_bb.max_p - root_bb.min_p;
        const float   est_bricks =
            ((ext.x + 2.0f * band_m) / brick_size) *
            ((ext.y + 2.0f * band_m) / brick_size) *
            ((ext.z + 2.0f * band_m) / brick_size);
        if (est_bricks <= static_cast<float>(max_bricks)) {
            mark_aabb_bricks(root_bb);
        } else {
            for (const auto& t : desc.triangles) {
                if (!IsFiniteVec3f(t.v0) || !IsFiniteVec3f(t.v1) || !IsFiniteVec3f(t.v2)) continue;
                Aabb3f tb{};
                tb.Expand(t.v0);
                tb.Expand(t.v1);
                tb.Expand(t.v2);
                mark_aabb_bricks(tb);
            }
        }
    }

    for (const auto& b : desc.boxes) {
        if (!IsFiniteVec3f(b.center) || !IsFiniteVec3f(b.half_extents) || !IsFiniteQuatd(b.rotation)) continue;
        if (b.half_extents.x <= 1e-4f || b.half_extents.y <= 1e-4f || b.half_extents.z <= 1e-4f) continue;
        WorldBox clean_b = b;
        clean_b.rotation = (b.rotation.normSq() > 1e-8) ? b.rotation.normalized() : Quatd::Identity();
        const Aabb3f bb  = ComputeOrientedBoxAabb(clean_b);
        valid_boxes.push_back(clean_b);
        box_aabbs.push_back(bb);
        mark_aabb_bricks(bb);
    }

    for (const auto& hf : desc.height_fields) {
        if (hf.sample_count < 2u || !hf.z_up_terrain ||
            hf.heights.size() < static_cast<size_t>(hf.sample_count) * hf.sample_count) {
            continue;
        }
        if (!IsFiniteVec3f(hf.offset) || !IsFiniteVec3f(hf.scale) ||
            hf.scale.x <= 1e-6f || hf.scale.y <= 1e-6f || hf.scale.z <= 1e-6f) {
            continue;
        }
        float hmin = std::numeric_limits<float>::max();
        float hmax = std::numeric_limits<float>::lowest();
        for (float h : hf.heights) {
            if (!std::isfinite(h)) continue;
            hmin = std::min(hmin, h);
            hmax = std::max(hmax, h);
        }
        if (hmin > hmax) continue;
        Aabb3f hbb{};
        hbb.min_p = {hf.offset.x, hf.offset.y, hf.offset.z + hmin * hf.scale.z};
        hbb.max_p = {hf.offset.x + static_cast<float>(hf.sample_count - 1u) * hf.scale.x,
                     hf.offset.y + static_cast<float>(hf.sample_count - 1u) * hf.scale.y,
                     hf.offset.z + hmax * hf.scale.z};
        mark_aabb_bricks(hbb);
    }

    out_bricks.reserve(candidate_bricks.size());

    for (const auto& kv : candidate_bricks) {
        const Vec3i bcoord = kv.first;
        const Vec3f brick_origin{static_cast<float>(bcoord.x) * brick_size,
                                 static_cast<float>(bcoord.y) * brick_size,
                                 static_cast<float>(bcoord.z) * brick_size};

        gpu::SdfMaterialBrick brick{};
        brick.world_brick_coord = bcoord;
        brick.morton_key        = gpu::MortonEncodeBrickCoord(bcoord.x, bcoord.y, bcoord.z);

        bool brick_has_active_voxel = false;

        for (int lx = 0; lx < 8; ++lx) {
            for (int ly = 0; ly < 8; ++ly) {
                for (int lz = 0; lz < 8; ++lz) {
                    const Vec3f p{brick_origin.x + (static_cast<float>(lx) + 0.5f) * dx,
                                  brick_origin.y + (static_cast<float>(ly) + 0.5f) * dx,
                                  brick_origin.z + (static_cast<float>(lz) + 0.5f) * dx};

                    float   best_sdf = band_m + 2.0f * dx;
                    uint8_t best_mat = 0u;
                    bool    has_sdf  = false;

                    // 1. Triangle mesh exact signed distance
                    if (!tri_bvh.Empty()) {
                        float   tri_sdf = 0.0f;
                        uint8_t tri_mat = 1u;
                        if (tri_bvh.QuerySignedDistance(p, max_d2, tri_sdf, tri_mat)) {
                            best_sdf = tri_sdf;
                            best_mat = tri_mat;
                            has_sdf  = true;
                        }
                    }

                    // 2. Analytic boxes exact signed distance (CSG union = min) with AABB early-out
                    for (size_t bi = 0; bi < valid_boxes.size(); ++bi) {
                        if (box_aabbs[bi].DistanceSqToPoint(p) > max_d2) continue;
                        const float d_box = AnalyticBoxSignedDistance(p, valid_boxes[bi]);
                        if (!has_sdf || d_box < best_sdf) {
                            best_sdf = d_box;
                            best_mat = (valid_boxes[bi].itu_mat_id >= 1u && valid_boxes[bi].itu_mat_id <= 8u)
                                           ? valid_boxes[bi].itu_mat_id
                                           : 1u;
                            has_sdf = true;
                        }
                    }

                    // 3. Terrain heightfields
                    for (const auto& hf : desc.height_fields) {
                        float d_hf = 0.0f;
                        if (EvaluateHeightFieldSdf(p, hf, d_hf)) {
                            if (!has_sdf || d_hf < best_sdf) {
                                best_sdf = d_hf;
                                best_mat = (hf.itu_mat_id >= 1u && hf.itu_mat_id <= 8u) ? hf.itu_mat_id : 7u;
                                has_sdf  = true;
                            }
                        }
                    }

                    const bool is_solid = has_sdf && (best_sdf <= 0.0f);
                    if (is_solid || (has_sdf && best_sdf <= band_m)) {
                        brick_has_active_voxel = true;
                    }

                    const uint32_t off = gpu::SdfBrickVoxelOffset(lx, ly, lz);
                    gpu::SdfBrickSetSolid(brick, lx, ly, lz, is_solid);
                    gpu::SdfBrickSetDist(brick, lx, ly, lz, best_sdf);

                    // Tag ITU material ID on solid voxels and within 1.5*dx surface boundary shell
                    // so 5.8 GHz Fresnel ray-marching reads exact material at the zero-isosurface.
                    if (is_solid || (has_sdf && best_sdf <= 1.5f * dx)) {
                        brick.itu_mat_id[off] = best_mat;
                    } else {
                        brick.itu_mat_id[off] = static_cast<uint8_t>(gpu::ItuMaterialId::Air);
                    }
                }
            }
        }

        if (brick_has_active_voxel) {
            out_bricks.push_back(brick);
        }
    }

    // Sort output deterministically along Morton curve via lightweight index permutation
    std::vector<uint32_t> order(out_bricks.size());
    for (uint32_t i = 0u; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&out_bricks](uint32_t ia, uint32_t ib) {
        return out_bricks[ia].morton_key < out_bricks[ib].morton_key;
    });
    std::vector<gpu::SdfMaterialBrick> sorted;
    sorted.reserve(out_bricks.size());
    for (uint32_t idx : order) {
        sorted.push_back(out_bricks[idx]);
    }
    return sorted;
}

std::vector<gpu::SdfMaterialBrick> SdfBrickCompiler::CompileChunkSync(const ChunkGeometryDesc& desc, bool append) {
    uint64_t evict_gen = 0ULL;
    {
        std::lock_guard<std::mutex> lock(atlas_mutex_);
        evict_gen = chunk_evict_gen_[desc.chunk_coord];
        if (!append) {
            chunk_lookahead_keys_.erase(desc.chunk_coord);
        }
    }
    jobs_submitted_.fetch_add(1ULL, std::memory_order_relaxed);
    auto bricks = CompileGeometryToBricks(desc, cfg_.voxel_size_m, cfg_.narrow_band_voxels, cfg_.max_bricks_per_chunk);
    CommitCompiledBricks(desc.chunk_coord, bricks, append, evict_gen);
    jobs_completed_.fetch_add(1ULL, std::memory_order_relaxed);
    return bricks;
}

uint64_t SdfBrickCompiler::SubmitChunkAsync(ChunkGeometryDesc desc, bool append) {
    const uint64_t id = next_job_id_.fetch_add(1ULL, std::memory_order_relaxed);
    if (workers_.empty()) {
        CompileChunkSync(desc, append);
        return id;
    }

    // Strict lock order: queue_mutex_ -> atlas_mutex_ (atomic w.r.t. EvictChunkBricks)
    {
        std::lock_guard<std::mutex> qlock(queue_mutex_);
        uint64_t evict_gen = 0ULL;
        {
            std::lock_guard<std::mutex> alock(atlas_mutex_);
            evict_gen = chunk_evict_gen_[desc.chunk_coord];
            if (!append) {
                chunk_lookahead_keys_.erase(desc.chunk_coord);
            }
        }
        job_queue_.push_back(CompileJob{id, evict_gen, append, std::move(desc)});
        jobs_submitted_.fetch_add(1ULL, std::memory_order_relaxed);
    }
    queue_cv_.notify_one();
    return id;
}

uint64_t SdfBrickCompiler::SubmitShmChunkAsync(const fpv::shm::ShmCollisionChunkMsg& msg) {
    if ((msg.flags & fpv::shm::kChunkFlagEvict) != 0u) {
        EvictChunkBricks(msg.chunk_coord_32m);
        return 0ULL;
    }

    const bool is_append    = ((msg.flags & fpv::shm::kChunkFlagAppend) != 0u);
    const bool is_lookahead = ((msg.flags & fpv::shm::kChunkFlagLookaheadHit) != 0u);

    ChunkGeometryDesc desc{};
    desc.chunk_coord = msg.chunk_coord_32m;
    desc.version     = msg.chunk_version;

    const uint32_t n_tris  = std::min(msg.num_triangles, fpv::shm::kMaxChunkTriangles);
    const uint32_t n_boxes = std::min(msg.num_boxes, fpv::shm::kMaxChunkBoxes);
    desc.triangles.reserve(n_tris);
    desc.boxes.reserve(n_boxes);

    if (is_append && is_lookahead) {
        // Deduplicate repetitive RDR2 START_SHAPE_TEST_CAPSULE hit patches per chunk so hovering
        // over already-mapped terrain/walls doesn't recompile or leak unbounded duplicate bricks.
        std::lock_guard<std::mutex> lock(atlas_mutex_);
        auto& hist = chunk_lookahead_keys_[msg.chunk_coord_32m];
        constexpr float kDupRadiusSq = 0.15f * 0.15f;

        for (uint32_t i = 0u; i < n_tris; ++i) {
            const auto& st = msg.triangles[i];
            if (!IsFiniteVec3f(st.v0) || !IsFiniteVec3f(st.v1) || !IsFiniteVec3f(st.v2)) continue;
            const Vec3f cand_c = (st.v0 + st.v1 + st.v2) * (1.0f / 3.0f);
            const Vec3f cand_n = (st.v1 - st.v0).cross(st.v2 - st.v0).normalized();
            if (cand_n.lengthSq() < 0.25f) continue;

            bool dup = false;
            for (const auto& k : hist) {
                if (k.itu_mat_id == st.itu_mat_id &&
                    (k.centroid - cand_c).lengthSq() <= kDupRadiusSq &&
                    k.normal.dot(cand_n) > 0.96f) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            if (hist.size() >= kMaxLookaheadDedupKeysPerChunk) {
                hist.pop_front();
            }
            hist.push_back(LookaheadPatchKey{cand_c, cand_n, st.itu_mat_id});
            desc.triangles.push_back({st.v0, st.v1, st.v2, st.itu_mat_id});
        }
    } else {
        for (uint32_t i = 0u; i < n_tris; ++i) {
            const auto& st = msg.triangles[i];
            if (!IsFiniteVec3f(st.v0) || !IsFiniteVec3f(st.v1) || !IsFiniteVec3f(st.v2)) continue;
            desc.triangles.push_back({st.v0, st.v1, st.v2, st.itu_mat_id});
        }
    }

    for (uint32_t i = 0u; i < n_boxes; ++i) {
        const auto& sb = msg.boxes[i];
        if (!IsFiniteVec3f(sb.center_world_m) || !IsFiniteVec3f(sb.half_extents_m)) continue;
        Quatd q{sb.rot_quat_xyzw[3], sb.rot_quat_xyzw[0], sb.rot_quat_xyzw[1], sb.rot_quat_xyzw[2]};
        if (!IsFiniteQuatd(q) || q.normSq() < 1e-8) q = Quatd::Identity();
        desc.boxes.push_back({sb.center_world_m, sb.half_extents_m, q.normalized(), sb.itu_mat_id});
    }

    if (is_append && desc.triangles.empty() && desc.boxes.empty()) {
        return 0ULL;
    }

    return SubmitChunkAsync(std::move(desc), is_append);
}

void SdfBrickCompiler::WaitAllIdle() {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    idle_cv_.wait(lock, [this]() { return job_queue_.empty() && in_flight_ == 0u; });
}

void SdfBrickCompiler::RebuildAtlasBrickLocked(const Vec3i& bc) {
    auto owners_it = brick_owners_.find(bc);
    if (owners_it == brick_owners_.end() || owners_it->second.empty()) {
        if (owners_it != brick_owners_.end()) {
            brick_owners_.erase(owners_it);
        }
        brick_atlas_.erase(bc);
        return;
    }

    bool                  first = true;
    gpu::SdfMaterialBrick merged{};
    for (const Vec3i& owner_chunk : owners_it->second) {
        auto cb_it = chunk_bricks_.find(owner_chunk);
        if (cb_it == chunk_bricks_.end()) continue;
        auto b_it = cb_it->second.find(bc);
        if (b_it == cb_it->second.end()) continue;
        if (first) {
            merged = b_it->second;
            first  = false;
        } else {
            MergeBricksCsgUnion(merged, b_it->second);
        }
    }

    if (first) {
        brick_owners_.erase(owners_it);
        brick_atlas_.erase(bc);
    } else {
        brick_atlas_[bc] = merged;
    }
}

void SdfBrickCompiler::EvictChunkBricks(const Vec3i& chunk_coord) {
    // Strict lock order: queue_mutex_ -> atlas_mutex_ (atomic w.r.t. SubmitChunkAsync)
    bool became_idle = false;
    {
        std::lock_guard<std::mutex> qlock(queue_mutex_);
        for (auto it = job_queue_.begin(); it != job_queue_.end();) {
            if (it->desc.chunk_coord == chunk_coord) {
                it = job_queue_.erase(it);
                jobs_completed_.fetch_add(1ULL, std::memory_order_relaxed);
            } else {
                ++it;
            }
        }
        became_idle = (job_queue_.empty() && in_flight_ == 0u);

        std::lock_guard<std::mutex> alock(atlas_mutex_);
        chunk_evict_gen_[chunk_coord] += 1ULL;
        chunk_lookahead_keys_.erase(chunk_coord);

        auto cb_it = chunk_bricks_.find(chunk_coord);
        if (cb_it != chunk_bricks_.end()) {
            std::vector<Vec3i> affected_bricks;
            affected_bricks.reserve(cb_it->second.size());
            for (const auto& kv : cb_it->second) {
                affected_bricks.push_back(kv.first);
            }
            chunk_bricks_.erase(cb_it);

            for (const Vec3i& bc : affected_bricks) {
                auto o_it = brick_owners_.find(bc);
                if (o_it != brick_owners_.end()) {
                    auto& owners = o_it->second;
                    owners.erase(std::remove(owners.begin(), owners.end(), chunk_coord), owners.end());
                }
                RebuildAtlasBrickLocked(bc);
            }
        }
    }
    if (became_idle) {
        idle_cv_.notify_all();
    }
}

uint32_t SdfBrickCompiler::DrainDirtyBricksForDma(gpu::SdfMaterialBrick* dst_pinned, uint32_t max_count) noexcept {
    return staging_ring_.DrainBatch(dst_pinned, max_count);
}

MortonBrickHashTable SdfBrickCompiler::BuildHashTableSnapshot() const {
    std::vector<gpu::SdfMaterialBrick> snapshot;
    {
        std::lock_guard<std::mutex> lock(atlas_mutex_);
        snapshot.reserve(brick_atlas_.size());
        for (const auto& kv : brick_atlas_) {
            snapshot.push_back(kv.second);
        }
    }
    MortonBrickHashTable table;
    table.Build(std::move(snapshot), cfg_.voxel_size_m);
    return table;
}

SdfCompilerStats SdfBrickCompiler::GetStats() const {
    SdfCompilerStats st{};
    st.jobs_submitted  = jobs_submitted_.load(std::memory_order_relaxed);
    st.jobs_completed  = jobs_completed_.load(std::memory_order_relaxed);
    st.bricks_compiled = bricks_compiled_.load(std::memory_order_relaxed);
    st.staging_pending = staging_ring_.Available();
    st.staging_dropped = staging_ring_.DroppedBricks();
    {
        std::lock_guard<std::mutex> lock(atlas_mutex_);
        st.active_bricks = brick_atlas_.size();
    }
    return st;
}

void SdfBrickCompiler::CommitCompiledBricks(const Vec3i&                              chunk_coord,
                                            const std::vector<gpu::SdfMaterialBrick>& bricks,
                                            bool                                      append,
                                            uint64_t                                  expected_evict_gen) {
    std::vector<gpu::SdfMaterialBrick> dirty_to_stage;
    {
        std::lock_guard<std::mutex> lock(atlas_mutex_);
        // Discard stale in-flight results if this chunk was evicted after the job was submitted
        if (chunk_evict_gen_[chunk_coord] != expected_evict_gen) {
            return;
        }

        if (!append) {
            auto old_it = chunk_bricks_.find(chunk_coord);
            if (old_it != chunk_bricks_.end()) {
                std::vector<Vec3i> old_coords;
                old_coords.reserve(old_it->second.size());
                for (const auto& kv : old_it->second) {
                    old_coords.push_back(kv.first);
                }
                old_it->second.clear();
                for (const Vec3i& bc : old_coords) {
                    auto o_it = brick_owners_.find(bc);
                    if (o_it != brick_owners_.end()) {
                        auto& owners = o_it->second;
                        owners.erase(std::remove(owners.begin(), owners.end(), chunk_coord), owners.end());
                    }
                    RebuildAtlasBrickLocked(bc);
                }
            }
        }

        BrickMap& cmap = chunk_bricks_[chunk_coord];
        dirty_to_stage.reserve(bricks.size());

        for (const auto& b : bricks) {
            const Vec3i bc = b.world_brick_coord;
            auto existing  = cmap.find(bc);
            if (existing != cmap.end()) {
                if (append) {
                    MergeBricksCsgUnion(existing->second, b);
                } else {
                    existing->second = b;
                }
            } else {
                if (cmap.size() >= cfg_.max_bricks_per_chunk) {
                    continue; // Respect per-chunk brick cap under sustained streaming
                }
                cmap.emplace(bc, b);
                auto& owners = brick_owners_[bc];
                if (std::find(owners.begin(), owners.end(), chunk_coord) == owners.end()) {
                    owners.push_back(chunk_coord);
                }
            }
            RebuildAtlasBrickLocked(bc);
            auto atlas_it = brick_atlas_.find(bc);
            if (atlas_it != brick_atlas_.end()) {
                dirty_to_stage.push_back(atlas_it->second);
            }
        }

        if (cmap.empty()) {
            chunk_bricks_.erase(chunk_coord);
        }
    }

    if (!dirty_to_stage.empty()) {
        staging_ring_.PushBatch(dirty_to_stage.data(), static_cast<uint32_t>(dirty_to_stage.size()));
        bricks_compiled_.fetch_add(dirty_to_stage.size(), std::memory_order_relaxed);
    }
}

void SdfBrickCompiler::WorkerLoop() {
    while (true) {
        CompileJob job{};
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            auto find_runnable = [&]() -> std::deque<CompileJob>::iterator {
                for (auto it = job_queue_.begin(); it != job_queue_.end(); ++it) {
                    if (in_flight_chunks_.find(it->desc.chunk_coord) == in_flight_chunks_.end()) {
                        return it;
                    }
                }
                return job_queue_.end();
            };

            queue_cv_.wait(lock, [&]() {
                return (stop_ && job_queue_.empty()) || (find_runnable() != job_queue_.end());
            });
            if (stop_ && job_queue_.empty()) return;

            auto it = find_runnable();
            if (it == job_queue_.end()) continue;
            job = std::move(*it);
            job_queue_.erase(it);
            in_flight_chunks_.insert(job.desc.chunk_coord);
            ++in_flight_;
        }

        auto bricks = CompileGeometryToBricks(job.desc,
                                              cfg_.voxel_size_m,
                                              cfg_.narrow_band_voxels,
                                              cfg_.max_bricks_per_chunk);
        CommitCompiledBricks(job.desc.chunk_coord, bricks, job.append, job.evict_gen);
        jobs_completed_.fetch_add(1ULL, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            in_flight_chunks_.erase(job.desc.chunk_coord);
            --in_flight_;
            if (job_queue_.empty() && in_flight_ == 0u) {
                idle_cv_.notify_all();
            }
        }
        queue_cv_.notify_all();
    }
}

} // namespace fpv::world
