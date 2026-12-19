// Native, bounded shifted interpolation for binary extension fields.
// Symbols use polynomial coordinates internally and physical bits at the API.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <immintrin.h>
#include <intrin.h>
#include <memory>
#include <stdexcept>
#include <vector>
#include "row_buffer.h"

using Symbol = uint16_t;
using Word = uint64_t;
using Row = std::vector<Symbol>;
constexpr int max_degree = 14;
constexpr int max_depth = 5;
constexpr int max_width = 1 << max_depth;
constexpr int inconsistent = -1;
constexpr int retry = -2;
constexpr int failure = -3;

extern "C" int solve(Word*, int, int, int, int*, Word*);
using BinarySolve = decltype(&solve);

// Optional cumulative instrumentation: setup/assembly, solve, recovery.
struct Timings {
    using Clock = std::chrono::steady_clock;
    int64_t *ns;
    Clock::time_point last;
    explicit Timings(int64_t* out) : ns(out) {
        if (ns) {
            std::fill_n(ns, 3, 0);
            last = Clock::now();
        }
    }
    void finish(int phase) {
        if (!ns) return;
        auto now = Clock::now();
        ns[phase] += std::chrono::duration_cast<std::chrono::nanoseconds>(now - last).count();
        last = now;
    }
};

static int multiply_bits(int a, int b, int modulus, int size) {
    int result = 0;
    while (b) {
        if (b & 1) result ^= a;
        b >>= 1;
        a <<= 1;
        if (a & size) a ^= modulus;
    }
    return result;
}

struct Field {
    const int s, q, period;
    Row log, exp;
    std::vector<int64_t> kernel;
    struct alignas(16) Shuffle {
        uint8_t low[16], high[16];
    };
    std::vector<Shuffle> tables;

    // log[0] indexes a padded zero tail of exp[], including the 0*0 case.
    Field(int degree, int modulus)
        : s(degree), q(1 << degree), period(q - 1), log(q), exp(4 * period + 1),
          kernel(q) {
        for (int generator = 1; generator < q; ++generator) {
            int value = 1, order = 0;
            do {
                log[value] = Symbol(order);
                exp[order++] = Symbol(value);
                value = multiply_bits(value, generator, modulus, q);
            } while (value != 1 && order <= period);
            if (order == period && value == 1) {
                std::copy_n(exp.begin(), period, exp.begin() + period);
                log[0] = Symbol(2 * period);
                std::copy(log.begin() + 1, log.end(), kernel.begin() + 1);
                walsh(kernel);
                return;
            }
        }
        throw std::invalid_argument("invalid field");
    }

    // Only projected interpolation uses multiply-add on long vectors.
    // Store one 16-entry table per nibble per scalar in polynomial basis.
    void prepare_tables() {
        if (!tables.empty()) return;
        int chunks = (s + 3) / 4;
        tables.resize(q * chunks);
        for (int a = 0; a < q; ++a) {
            for (int h = 0; h < chunks; ++h) {
                auto& table = tables[a * chunks + h];
                for (int b = 0; b < 16 && (b << (4*h)) < q; ++b) {
                    Symbol product = mul(Symbol(a), Symbol(b << (4*h)));
                    table.low[b] = uint8_t(product);
                    table.high[b] = uint8_t(product >> 8);
                }
            }
        }
    }

    Symbol mul(Symbol a, Symbol b) const { return exp[log[a] + log[b]]; }
    Symbol inv(Symbol value) const { return exp[period - log[value]]; }
    Symbol square(Symbol value) const { return mul(value, value); }

    static void walsh(std::vector<int64_t>& values) {
        for (size_t step = 1; step < values.size(); step *= 2) {
            for (size_t base = 0; base < values.size(); base += 2 * step) {
                for (size_t j = base; j < base + step; ++j) {
                    int64_t x = values[j], y = values[j + step];
                    values[j] = x + y;
                    values[j + step] = x - y;
                }
            }
        }
    }
};

#include "additive_grid.h"
#include "grid_projection.h"

static __m256i lookup(const uint8_t* table, __m256i indices) {
    auto block = _mm_load_si128(reinterpret_cast<const __m128i*>(table));
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(block), indices);
}

template<int chunks>
static void add_multiple(const Field& field, Symbol* dst, const Symbol* src,
                         size_t length, Symbol scalar) {
    size_t i = 0;
    if constexpr (chunks > 0) {
        const auto* table = field.tables.data() + scalar * chunks;
        const auto bytes = _mm256_set1_epi16(255);
        const auto nibble = _mm256_set1_epi8(15);
        for (; i + 32 <= length; i += 32) {
            auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16));
            auto ab = _mm256_packus_epi16(_mm256_and_si256(a, bytes), _mm256_and_si256(b, bytes));
            auto cd = _mm256_packus_epi16(_mm256_srli_epi16(a, 8), _mm256_srli_epi16(b, 8));
            __m256i index[] = {
                _mm256_and_si256(ab, nibble), _mm256_and_si256(_mm256_srli_epi16(ab, 4), nibble),
                _mm256_and_si256(cd, nibble), _mm256_and_si256(_mm256_srli_epi16(cd, 4), nibble)
            };
            auto lo = _mm256_setzero_si256(), hi = _mm256_setzero_si256();
            for (int h = 0; h < chunks; ++h) {
                lo = _mm256_xor_si256(lo, lookup(table[h].low, index[h]));
                hi = _mm256_xor_si256(hi, lookup(table[h].high, index[h]));
            }
            auto* out = reinterpret_cast<__m256i*>(dst + i);
            auto x = _mm256_xor_si256(_mm256_loadu_si256(out), _mm256_unpacklo_epi8(lo, hi));
            auto y = _mm256_xor_si256(_mm256_loadu_si256(out + 1), _mm256_unpackhi_epi8(lo, hi));
            _mm256_storeu_si256(out, x);
            _mm256_storeu_si256(out + 1, y);
        }
    }
    auto* products = field.exp.data() + field.log[scalar];
    for (; i < length; ++i) dst[i] ^= products[field.log[src[i]]];
}

static int first_bit(unsigned value) {
    unsigned long bit;
    _BitScanForward(&bit, value);
    return int(bit);
}

static Symbol combine(unsigned bits, const Symbol* basis) {
    if (!basis) return Symbol(bits);
    Symbol value = 0;
    while (bits) {
        value ^= basis[first_bit(bits)];
        bits &= bits - 1;
    }
    return value;
}

struct Instance {
    Field& field;
    int n, k;
    const Symbol *nodes, *multipliers, *basis, *inverse, *received, *mask;
    Symbol* word;

    Symbol physical(int i, Symbol value) const {
        return combine(value, inverse ? inverse + i * field.s : nullptr);
    }
    Symbol algebraic(int i, Symbol bits) const {
        return combine(bits, basis ? basis + i * field.s : nullptr);
    }
    int count(int i) const { return __popcnt(mask[i]); }
    bool matches(int i) const { return !((word[i] ^ received[i]) & ~mask[i]); }
};

// G(X) = product of X-x_i over the anchors. At anchors replace G by G'.
// log of that product is an XOR convolution with log(0) replaced by zero.
static std::vector<int64_t> locator_logs(const Field& f, const std::vector<int>& anchors,
                                         const Symbol* nodes) {
    std::vector<int64_t> logs(f.q);
    for (int i : anchors) logs[nodes ? nodes[i] : i] = 1;
    Field::walsh(logs);
    for (int i = 0; i < f.q; ++i) logs[i] *= f.kernel[i];
    Field::walsh(logs);
    return logs;
}

struct Interpolant {
    const Instance& code;
    const std::vector<int>& anchors;
    Row weight, values, points;

    Interpolant(const Instance& input, const std::vector<int>& chosen)
        : code(input), anchors(chosen), weight(code.n), values(chosen.size()),
          points(chosen.size()) {
        const auto& f = code.field;
        const auto logs = locator_logs(f, anchors, code.nodes);
        for (int i = 0; i < code.n; ++i) {
            int exponent = int((logs[code.nodes[i]] / f.q) % f.period);
            weight[i] = f.mul(code.multipliers[i], f.exp[exponent]);
        }
        for (size_t j = 0; j < anchors.size(); ++j) points[j] = code.nodes[anchors[j]];
        refresh();
    }

    void refresh() {
        const auto& f = code.field;
        for (size_t j = 0; j < anchors.size(); ++j) {
            int i = anchors[j];
            Symbol a = f.mul(code.algebraic(i, code.word[i]), f.inv(weight[i]));
            values[j] = f.log[a];
        }
    }

    Symbol evaluate(int i) const {
        const auto& f = code.field;
        Symbol sum = 0, x = code.nodes[i];
        for (size_t j = 0; j < points.size(); ++j) {
            sum ^= f.exp[values[j] + f.period - f.log[x ^ points[j]]];
        }
        return f.mul(weight[i], sum);
    }

    Row evaluate_all(const AdditiveGrid& grid) const {
        const auto& f = code.field;
        Row result(f.q);
        if (anchors.empty()) return result;
        for (size_t j = 0; j < points.size(); ++j)
            result[points[j]] = f.exp[values[j]];
        grid.cauchy(result);
        for (int i = 0; i < code.n; ++i)
            result[code.nodes[i]] = f.mul(weight[i], result[code.nodes[i]]);
        return result; // Only non-anchor locations are used.
    }
};

static int crossing(const Instance& code) {
    std::array<int, max_degree + 1> histogram{};
    for (int i = 0; i < code.n; ++i) ++histogram[code.count(i)];
    int total = 0, active = code.n;
    for (int t = 1; t <= code.field.s; ++t) {
        active -= histogram[t - 1];
        total += active;
        if (total <= t * (code.n - code.k)) return t;
    }
    return 0;
}

// Coefficients of the linearized polynomial annihilating the erased
// directions after division by multiplier*G. Extend the span by taking
// L_new(Y) = L(Y)^2 + L(u)*L(Y) at each new independent direction u.
using Linearized = std::array<Symbol, max_degree + 1>;

static Symbol evaluate_linearized(const Field& f, const Linearized& a, int b, Symbol x) {
    Symbol value = 0;
    for (int j = 0; j <= b; ++j) {
        value ^= f.mul(a[j], x);
        x = f.square(x);
    }
    return value;
}

static void extend_annihilator(const Field& f, Linearized& poly, int degree, Symbol image) {
    for (int j = degree + 1; j > 0; --j)
        poly[j] = f.square(poly[j - 1]) ^ f.mul(image, poly[j]);
    poly[0] = f.mul(image, poly[0]);
}

static Linearized annihilator(const Instance& code, int i, Symbol scale) {
    const auto& f = code.field;
    Linearized poly{1};
    int degree = 0;
    for (unsigned bits = code.mask[i]; bits; bits &= bits - 1) {
        Symbol direction = code.algebraic(i, Symbol(1u << first_bit(bits)));
        Symbol image = evaluate_linearized(f, poly, degree, f.mul(scale, direction));
        extend_annihilator(f, poly, degree++, image);
    }
    return poly;
}

struct Component {
    int layer, residue, capacity;
};

// The first columns are discrepancies at unprocessed conditions. The
// remaining columns evaluate P_0 on d further anchors. Both transform
// linearly, and multiplying a row by X-a scales column j by point[j]-a.
struct Projection {
    const Field& f;
    std::vector<Component> components;
    std::vector<Row> rows;
    Row points;
    int count, constant, remaining;

    Projection(const Field& field, int t, int d, int constraints, int outputs)
        : f(field), points(constraints + outputs), count(constraints), remaining(t * d) {
        for (int j = 0; j < t; ++j) {
            int stride = 1 << (t - j - 1);
            for (int a = 0; a < std::min(d, stride); ++a) {
                components.push_back({j, a, 1 + (d - 1 - a) / stride});
            }
        }
        constant = int(components.size());
        rows.resize(constant + 1, Row(points.size()));
    }

    // Affine row is last, so a homogeneous pivot always wins ties at -1.
    // A pivot reaching shifted degree zero cannot occur in a bounded row.
    template<int chunks>
    int eliminate() {
        for (int col = 0; col < count && remaining; ++col) {
            int pivot = -1, best = 0;
            for (int i = 0; i < constant; ++i) {
                if (components[i].capacity > best && rows[i][col]) {
                    pivot = i;
                    best = components[i].capacity;
                }
            }
            if (pivot < 0) {
                if (rows[constant][col]) return inconsistent;
                continue;
            }
            auto& source = rows[pivot];
            Symbol reciprocal = f.inv(source[col]);
            for (int i = 0; i <= constant; ++i) {
                if (i == pivot || (i < constant && !components[i].capacity)) continue;
                auto& target = rows[i];
                if (!target[col]) continue;
                add_multiple<chunks>(f, target.data() + col + 1, source.data() + col + 1,
                                     points.size() - col - 1, f.mul(target[col], reciprocal));
            }
            if (--components[pivot].capacity) {
                for (size_t j = col + 1; j < points.size(); ++j) {
                    source[j] = f.mul(source[j], points[j] ^ points[col]);
                }
            }
            --remaining;
        }
        return remaining ? retry : 0;
    }
};

// Interpolate values on an arbitrary subset of the field, then evaluate everywhere.
static Row extend_values(const AdditiveGrid& grid, const std::vector<int>& points,
                         const Row& values) {
    const auto& f = grid.f;
    const auto logs = locator_logs(f, points, nullptr);
    auto weight = [&](int x) { return f.exp[(logs[x] / f.q) % f.period]; };
    Row all(f.q);
    for (int x : points) all[x] = f.mul(values[x], f.inv(weight(x)));
    grid.cauchy(all);
    for (int x = 0; x < f.q; ++x) all[x] = f.mul(all[x], weight(x));
    for (int x : points) all[x] = values[x];
    return all;
}

// Recover all but the constant of L from W=P(L), where P is the additive
// polynomial with root space U.  The odd part of L is X W'/P'(0).
// Remove it and relabel x -> x^2 to halve the remaining degree bound.
static int lift_subspace(const Instance& code, const Interpolant& fit, const AdditiveGrid& grid,
                         const Row& initial, bool residual, int bound, const Row& basis,
                         const Linearized& poly, const std::vector<int>& selected, Timings& time) {
    const auto& f = code.field;
    const int b = int(basis.size());
    auto scale = [&](int i) { return residual ? fit.weight[i] : code.multipliers[i]; };
    auto base = [&](int i) { return residual ? initial[code.nodes[i]] : Symbol(0); };
    auto observed = [&](int i) {
        return f.mul(code.algebraic(i, code.word[i]) ^ base(i), f.inv(scale(i)));
    };
    std::vector<int> points;
    Row values(f.q);
    for (int i : selected) {
        points.push_back(code.nodes[i]);
        values[code.nodes[i]] = evaluate_linearized(f, poly, b, observed(i));
    }
    Row w = extend_values(grid, points, values);
    Row sum(f.q), labels(f.q), next(f.q);
    for (int x = 0; x < f.q; ++x) labels[x] = Symbol(x);
    const Symbol inv_slope = f.inv(poly[0]);
    for (int size = bound; size > 1; size = (size+1)/2) {
        Row odd = w;
        grid.cauchy(odd);
        for (int x = 0; x < f.q; ++x) {
            odd[x] = f.mul(odd[x], f.mul(Symbol(x), inv_slope));
            next[f.square(Symbol(x))] = w[x] ^ evaluate_linearized(f, poly, b, odd[x]);
        }
        for (int x = 0; x < f.q; ++x) {
            sum[x] ^= odd[labels[x]];
            labels[x] = f.square(labels[x]);
        }
        w.swap(next);
    }
    // Inconsistent data need not give a low-degree result. The FFT
    // basis is degree-graded, so test the tail before accepting a word.
    Row coeff = sum;
    grid.transform<1, true>(coeff.data(), 0, f.q);
    if (std::any_of(coeff.begin()+bound, coeff.end(), [](Symbol v){ return v != 0; }))
        return inconsistent;
    // One observation restricts the constant to offset + U. Stream the
    // known-bit equations on just b binary coefficients (rhs in bit b).
    const int witness = selected.front();
    const Symbol offset = sum[code.nodes[witness]] ^ observed(witness);
    std::array<unsigned, max_degree> pivots{};
    int rank = 0;
    const unsigned rhs = 1u << b;
    for (int i = 0; i < code.n; ++i) {
        if (residual && !code.mask[i]) continue;
        const Symbol value = base(i) ^ f.mul(scale(i), sum[code.nodes[i]] ^ offset);
        code.word[i] = code.physical(i, value);
        std::array<unsigned, max_degree> equations{};
        const unsigned known = (f.q-1) ^ code.mask[i];
        for (int j = 0; j < b; ++j) {
            unsigned bits = code.physical(i, f.mul(scale(i), basis[j])) & known;
            for (; bits; bits &= bits-1) equations[first_bit(bits)] |= 1u << j;
        }
        for (unsigned bits = known; bits; bits &= bits-1) {
            int j = first_bit(bits);
            unsigned row = equations[j] | (((code.word[i] ^ code.received[i]) >> j) & 1u) * rhs;
            while (row & (rhs-1)) {
                int p = first_bit(row);
                if (!pivots[p]) {
                    pivots[p] = row;
                    ++rank;
                    break;
                }
                row ^= pivots[p];
            }
            if (row == rhs) return inconsistent;
        }
    }
    unsigned answer = rhs;
    for (int j = b-1; j >= 0; --j)
        if (__popcnt(answer & pivots[j]) & 1) answer |= 1u << j;
    Symbol constant = combine(answer ^ rhs, basis.data());
    time.finish(1);
    for (int i = 0; i < code.n; ++i) {
        if (residual && !code.mask[i]) continue;
        code.word[i] ^= code.physical(i, f.mul(scale(i), constant));
        if (!code.matches(i)) return inconsistent;
    }
    return b-rank;
}

// Test the span of all missing directions, once on f and once on h.
// Exit early if even a partial span exceeds the interpolation budget.
static int shared_projection(const Instance& code, const Interpolant& fit,
                             const std::vector<int>& rest, const AdditiveGrid& grid,
                             const Row& initial, int d, int* stats, Timings& time) {
    const auto& f = code.field;
    for (bool residual : {false, true}) {
        if (residual && fit.anchors.empty()) break;
        const int bound = residual ? d : code.k;
        const int available = residual ? int(rest.size()) : code.n;
        Row basis;
        Linearized poly{1};
        int required = bound;
        for (int i : rest) {
            Symbol inverse = f.inv(residual ? fit.weight[i] : code.multipliers[i]);
            for (unsigned bits = code.mask[i]; bits; bits &= bits-1) {
                Symbol u = f.mul(inverse, code.algebraic(i, Symbol(1u << first_bit(bits))));
                Symbol image = evaluate_linearized(f, poly, int(basis.size()), u);
                if (!image) continue;
                required = 2*required-1;
                if (required > available) break;
                extend_annihilator(f, poly, int(basis.size()), image);
                basis.push_back(u);
            }
            if (required > available) break;
        }
        if (required > available || basis.empty()) continue;
        std::vector<int> selected;
        if (!residual) selected = fit.anchors;
        const int extra = required - int(selected.size());
        selected.insert(selected.end(), rest.begin(), rest.begin()+extra);
        stats[3] = stats[3] == -1 ? -3 : -4;
        return lift_subspace(code, fit, grid, initial, residual, bound, basis, poly, selected, time);
    }
    return retry;
}

// Even when the global span is large, a frequent direction can suffice.
static int aligned_projection(const Instance& code, const Interpolant& fit,
                              const std::vector<int>& rest, const AdditiveGrid& grid,
                              const Row& initial, int d, int* stats, Timings& time) {
    const auto& f = code.field;
    for (bool residual : {false, true}) {
        if (residual && fit.anchors.empty()) break;
        const int bound = residual ? d : code.k;
        const int needed = 2*bound - 1;
        if (needed > stats[2] + (residual ? 0 : int(fit.anchors.size()))) continue;
        auto scale = [&](int i) { return residual ? fit.weight[i] : code.multipliers[i]; };
        Row directions(code.n), frequency(f.q);
        Symbol u = 0;
        for (int i : rest) {
            if (code.count(i) != 1) continue;
            Symbol v = f.mul(code.algebraic(i, code.mask[i]), f.inv(scale(i)));
            directions[i] = v;
            if (++frequency[v] > frequency[u]) u = v;
        }
        if (!u || frequency[u] + (residual ? 0 : int(fit.anchors.size())) < needed) continue;
        stats[3] = -2;
        std::vector<int> selected;
        if (!residual) selected = fit.anchors;
        for (int i : rest) {
            if (directions[i] == u) selected.push_back(i);
            if (int(selected.size()) == needed) break;
        }
        return lift_subspace(code, fit, grid, initial, residual, bound, {u}, {u,1}, selected, time);
    }
    return shared_projection(code, fit, rest, grid, initial, d, stats, time);
}

static int grid_projected(const Instance& code, const Interpolant& fit,
                          const std::vector<int>& rest, int d, int* stats, Timings& time) {
    const auto& f = code.field;
    AdditiveGrid grid(f);
    Row initial = fit.evaluate_all(grid);
    GridProjection system(grid, d);
    for (int i : rest) {
        if (code.count(i) != 1) continue;
        const Symbol x = code.nodes[i], inverse = f.inv(fit.weight[i]);
        const Symbol u = f.mul(inverse, code.algebraic(i, code.mask[i]));
        const Symbol y = f.mul(inverse, initial[x] ^ code.algebraic(i, code.word[i]));
        system.conditions[f.square(x)] = {u, f.mul(u,x), 1, f.mul(y, y ^ u)};
        ++stats[2];
    }
    stats[3] = -1;
    time.finish(0);
    Row transfer;
    int status = system.solve(transfer);
    time.finish(1);
    if (status == retry)
        return aligned_projection(code, fit, rest, grid, initial, d, stats, time);
    if (status == 1) {
        // A single capacity-one row spans the homogeneous field solutions.
        // The first component polynomial cannot vanish on every singleton:
        // otherwise both it and the square layer would have >= d roots.
        int p = 0;
        while (p < 3 && !system.capacity[p]) ++p;
        if (p == 3) return failure;
        auto layer = [&](int i, int row) {
            const Symbol x = code.nodes[i];
            const auto* r = transfer.data() + GridProjection::width * f.square(x) + 3*row;
            return f.mul(fit.weight[i], r[0] ^ f.mul(x, r[1]));
        };
        for (int i : rest) {
            if (code.count(i) != 1) continue;
            const Symbol direction = layer(i, p);
            if (!direction) continue;
            const Symbol offset = initial[code.nodes[i]] ^ layer(i, 3);
            int valid = 0;
            for (int bit = 0; bit < 2; ++bit) {
                const Symbol allowed = (code.received[i] & ~code.mask[i]) ^ (bit ? code.mask[i] : 0);
                const Symbol lambda = f.mul(offset ^ code.algebraic(i, allowed), f.inv(direction));
                bool ok = true;
                for (int j : rest) {
                    const Symbol value = initial[code.nodes[j]] ^ layer(j, 3)
                                       ^ f.mul(lambda, layer(j, p));
                    const Symbol physical = code.physical(j, value);
                    if ((physical ^ code.received[j]) & ~code.mask[j]) {
                        ok = false;
                        break;
                    }
                    if (!valid) code.word[j] = physical;
                }
                if (ok) ++valid;
            }
            // 0, 1 and 2 compatible words correspond to status -1, 0 and 1.
            return valid - 1;
        }
        return failure; // impossible at a depth-two crossing
    }
    if (status) return status;
    for (int i : rest) {
        const Symbol x = code.nodes[i];
        const Symbol* bottom = transfer.data() + GridProjection::width * f.square(x) + 9;
        Symbol value = initial[x] ^ f.mul(fit.weight[i], bottom[0] ^ f.mul(x, bottom[1]));
        code.word[i] = code.physical(i, value);
        if (!code.matches(i)) return inconsistent;
    }
    return 0;
}

static int projected(const Instance& code, int t, int* stats, Timings& time, bool fft) {
    const auto& f = code.field;
    if (!fft && (!t || t > max_depth)) return retry;
    std::vector<int> anchors, rest;
    int sigma = 0;
    for (int i = 0; i < code.n; ++i) {
        if (!code.mask[i] && int(anchors.size()) < code.k) anchors.push_back(i);
        else {
            rest.push_back(i);
            sigma += std::max(0, t - code.count(i));
        }
    }
    int d = code.k - int(anchors.size());
    stats[1] = d;
    Interpolant fit(code, anchors);
    if (fft && t == 2 && d) return grid_projected(code, fit, rest, d, stats, time);
    if (fft && d && t != 2) {
        AdditiveGrid grid(f);
        Row initial = fit.evaluate_all(grid);
        int status = shared_projection(code, fit, rest, grid, initial, d, stats, time);
        if (status != retry) return status;
    }
    if (!t || t > max_depth) return retry;
    if (!d) {
        Row all;
        if (fft) all = fit.evaluate_all(AdditiveGrid(f));
        time.finish(0);
        for (int i : rest) {
            code.word[i] = code.physical(i, fft ? all[code.nodes[i]] : fit.evaluate(i));
            if (!code.matches(i)) return inconsistent;
        }
        return 0;
    }

    // Only t*d independent conditions are needed to certify uniqueness.
    // Redundant checks may be omitted since we verify the full output.
    int limit = std::min(sigma, t * d + 4);
    // Every candidate P_0 agrees at the intact anchors. Its values at
    // d additional points determine it. Keep only those output columns.
    Projection system(f, t, d, limit, d);
    int col = 0;
    for (int j = 0; j < int(rest.size()); ++j) {
        int i = rest[j];
        int b = code.count(i);
        if (j >= d && (b >= t || col == limit)) continue;
        Linearized powers{code.nodes[i]};
        for (int layer = 1; layer < t; ++layer) powers[layer] = f.square(powers[layer-1]);
        int output = limit + j;
        Symbol initial = fit.evaluate(i);
        if (j < d) {
            system.points[output] = powers[t - 1];
            system.rows[system.constant][output] = initial;
        }
        std::array<Symbol, max_width> monomial{};
        for (int r = 0; r < system.constant; ++r) {
            const auto& component = system.components[r];
            monomial[r] = component.residue ? f.mul(monomial[r-1], powers[component.layer]) : 1;
            if (j < d && !component.layer) {
                system.rows[r][output] = f.mul(fit.weight[i], monomial[r]);
            }
        }
        if (b >= t || col == limit) continue;
        Symbol scale = f.inv(fit.weight[i]);
        Symbol offset = f.mul(scale, initial ^ code.algebraic(i, code.word[i]));
        auto poly = annihilator(code, i, scale);
        Symbol rhs = evaluate_linearized(f, poly, b, offset);
        for (int h = 0; h < t - b && col < limit; ++h, ++col) {
            system.points[col] = powers[t - 1];
            system.rows[system.constant][col] = rhs;
            for (int r = 0; r < system.constant; ++r) {
                int a = system.components[r].layer - h;
                if (0 <= a && a <= b) system.rows[r][col] = f.mul(poly[a], monomial[r]);
            }
            rhs = f.square(rhs);
            for (int a = 0; a <= b; ++a) poly[a] = f.square(poly[a]);
        }
    }
    stats[2] = limit;
    time.finish(0);
    int status;
    if (limit < 32 || f.s <= 4) {
        status = system.eliminate<0>();
    } else {
        code.field.prepare_tables();
        if (f.s <= 8) status = system.eliminate<2>();
        else if (f.s <= 12) status = system.eliminate<3>();
        else status = system.eliminate<4>();
    }
    stats[3] = system.remaining;
    time.finish(1);
    if (status) return status;
    for (int j = 0; j < d; ++j) {
        int i = rest[j];
        code.word[i] = code.physical(i, system.rows[system.constant][limit + j]);
        if (!code.matches(i)) return inconsistent;
    }
    anchors.insert(anchors.end(), rest.begin(), rest.begin() + d);
    Interpolant complete_word(code, anchors);
    for (int j = d; j < int(rest.size()); ++j) {
        int i = rest[j];
        code.word[i] = code.physical(i, complete_word.evaluate(i));
        if (!code.matches(i)) return inconsistent;
    }
    return 0;
}

// Stronger control: choose the k least-erased symbols as an information
// set. Only their missing bits are variables. Every known bit elsewhere
// supplies a binary equation via the Lagrange map from these anchors.
struct Variable {
    int index;
    Symbol bit, coefficient;
};

// Assemble 32 consecutive unknowns at a time in M4RI's [A | b] layout.
// Extract one binary equation per bit plane instead of scattering set bits.
static void write_planes(Word* const* rows, int column, const Symbol* values, int s) {
    auto a = _mm256_load_si256(reinterpret_cast<const __m256i*>(values));
    auto b = _mm256_load_si256(reinterpret_cast<const __m256i*>(values + 16));
    const auto bytes = _mm256_set1_epi16(255);
    auto lo = _mm256_packus_epi16(_mm256_and_si256(a, bytes), _mm256_and_si256(b, bytes));
    auto hi = _mm256_packus_epi16(_mm256_srli_epi16(a, 8), _mm256_srli_epi16(b, 8));
    for (int base = 0; base < s; base += 8) {
        auto v = _mm256_permute4x64_epi64(base ? hi : lo, 0xd8);
        for (int bit = base + 7; bit >= base; --bit) {
            if (bit < s && rows[bit]) {
                Word bits = static_cast<uint32_t>(_mm256_movemask_epi8(v));
                rows[bit][column/64] |= bits << (column % 64);
            }
            v = _mm256_add_epi8(v, v);
        }
    }
}

static int systematic(const Instance& code, int* stats, BinarySolve solver, Timings& time,
                      const RowBuffer* direct, bool fft) {
    const auto& f = code.field;
    std::array<std::vector<int>, max_degree + 1> order;
    for (int i = 0; i < code.n; ++i) order[code.count(i)].push_back(i);
    std::vector<int> anchors, rest;
    for (const auto& group : order) {
        for (int i : group) {
            if (int(anchors.size()) < code.k) anchors.push_back(i);
            else rest.push_back(i);
        }
    }
    Interpolant fit(code, anchors);
    std::vector<Variable> variables;
    for (int i : anchors) {
        for (unsigned m = code.mask[i]; m; m &= m - 1) {
            Symbol bit = Symbol(1u << first_bit(m));
            Symbol coefficient = f.mul(code.algebraic(i, bit), f.inv(fit.weight[i]));
            variables.push_back({i, bit, coefficient});
        }
    }
    int unknown = int(variables.size()), rank = 0;
    stats[4] = unknown;
    std::unique_ptr<AdditiveGrid> grid;
    Row all, locations, exponents;
    if (fft) {
        grid = std::make_unique<AdditiveGrid>(f);
        all = fit.evaluate_all(*grid);
        if (direct) {
            for (const auto& v : variables) {
                locations.push_back(code.nodes[v.index]);
                exponents.push_back(f.log[v.coefficient]);
            }
        }
    }
    if (unknown) {
        int total = 0;
        for (int i : rest) total += f.s - code.count(i);
        int stride = (unknown + 64) / 64;
        std::vector<int> pivots(unknown);
        std::vector<Word> solution(stride);
        // If a prefix already has full column rank, the final evaluation
        // checks the rest. Otherwise solve the full system for the nullity.
        for (int limit = std::min(total, unknown + 8); ; limit = total) {
            if (!limit) break; // all the unselected symbols are completely erased
            int pitch = stride;
            std::vector<Word> storage;
            Word* matrix = nullptr;
            std::unique_ptr<void, void(*)(void*)> owned(nullptr, direct ? direct->release : nullptr);
            if (direct) {
                owned.reset(direct->create(limit, unknown, &matrix, &pitch));
                if (!owned || !matrix || pitch < stride) return failure;
            } else {
                storage.resize(size_t(stride) * limit);
                matrix = storage.data();
            }
            const int rhs_col = direct ? unknown : 0;
            const int start_col = direct ? 0 : 1;
            std::fill(solution.begin(), solution.end(), 0);
            int used = 0;
            for (int i : rest) {
                if (used == limit) break;
                unsigned known = (f.q - 1) ^ code.mask[i];
                if (!known) continue;
                Symbol rhs = code.word[i] ^ code.physical(i, fft ? all[code.nodes[i]] : fit.evaluate(i));
                std::array<Word*, max_degree> rows{};
                unsigned included = 0;
                for (; known && used < limit; known &= known - 1) {
                    int bit = first_bit(known);
                    included |= 1u << bit;
                    rows[bit] = matrix + size_t(used++) * pitch;
                    rows[bit][rhs_col/64] = Word((rhs >> bit) & 1) << (rhs_col % 64);
                }
                if (fft && direct) {
                    const int scale = f.log[fit.weight[i]];
                    const Symbol x = code.nodes[i];
                    for (int j = 0; j < unknown; j += 32) {
                        alignas(32) Symbol values[32]{};
                        const int count = std::min(32, unknown - j);
                        for (int a = 0; a < count; ++a) {
                            int e = scale + exponents[j+a] - f.log[x ^ locations[j+a]];
                            values[a] = f.exp[e < 0 ? e + f.period : e];
                        }
                        if (code.inverse) {
                            for (int a = 0; a < count; ++a)
                                values[a] = code.physical(i, values[a]);
                        }
                        write_planes(rows.data(), j, values, f.s);
                    }
                    continue;
                }
                for (int j = 0; j < unknown; ++j) {
                    const auto& var = variables[j];
                    Symbol diff = code.nodes[i] ^ code.nodes[var.index];
                    Symbol a = f.mul(fit.weight[i], f.mul(var.coefficient, f.inv(diff)));
                    unsigned column = code.physical(i, a) & included;
                    for (; column; column &= column - 1) {
                        rows[first_bit(column)][(j+start_col)/64] |= Word(1) << ((j+start_col) % 64);
                    }
                }
            }
            time.finish(0);
            if (!stats[5]) stats[2] = used; // final matrix size for a requested control
            rank = direct ? direct->solve(owned.get(), solution.data())
                          : solver(matrix, used, unknown, stride, pivots.data(), solution.data());
            time.finish(1);
            if (rank < 0) return rank;
            if (rank == unknown || limit == total) break;
        }
        for (int j = 0; j < unknown; ++j) {
            if ((solution[(j+1)/64] >> ((j+1) % 64)) & 1) {
                code.word[variables[j].index] ^= variables[j].bit;
            }
        }
        fit.refresh();
        if (fft) all = fit.evaluate_all(*grid);
    } else time.finish(0);
    for (int i : rest) {
        code.word[i] = code.physical(i, fft ? all[code.nodes[i]] : fit.evaluate(i));
        if (!code.matches(i)) return inconsistent;
    }
    return unknown - rank;
}

#define API extern "C" __declspec(dllexport)

API int grid_version() { return 1; }

API Field* make_field(int degree, int modulus) {
    if (degree < 1 || degree > max_degree || (modulus >> degree) != 1) return nullptr;
    try { return new Field(degree, modulus); }
    catch (...) { return nullptr; }
}

API void free_field(Field* field) { delete field; }

static int run_completion(Field* field, int n, int k, const Symbol* nodes,
                 const Symbol* multipliers, const Symbol* basis, const Symbol* inverse,
                 const Symbol* received, const Symbol* masks, Symbol* word,
                 int* stats, int control, BinarySolve solver, int64_t* durations,
                 const RowBuffer* direct) {
    if (!field || n > field->q || k <= 0 || k > n) return failure;
    try {
        Timings time(durations);
        Instance code{*field, n, k, nodes, multipliers, basis, inverse, received, masks, word};
        for (int i = 0; i < n; ++i) {
            if (received[i] >= field->q || masks[i] >= field->q) return -4;
            word[i] = received[i] & ~masks[i];
        }
        bool fft = (control & 2) != 0;
        if (!(control & 1)) {
            stats[0] = crossing(code);
            int status = projected(code, stats[0], stats, time, fft);
            time.finish(2);
            if (status != retry) return status;
            stats[5] = 1;
        }
        int result = systematic(code, stats, solver ? solver : solve, time, direct, fft);
        time.finish(2);
        return result;
    } catch (...) {
        return failure;
    }
}

API int complete_ex(Field* field, int n, int k, const Symbol* nodes,
                 const Symbol* multipliers, const Symbol* basis, const Symbol* inverse,
                 const Symbol* received, const Symbol* masks, Symbol* word,
                 int* stats, int control, BinarySolve solver, int64_t* durations) {
    return run_completion(field, n, k, nodes, multipliers, basis, inverse, received, masks,
                          word, stats, control, solver, durations, nullptr);
}

API int complete_direct(Field* field, int n, int k, const Symbol* nodes,
                 const Symbol* multipliers, const Symbol* basis, const Symbol* inverse,
                 const Symbol* received, const Symbol* masks, Symbol* word,
                 int* stats, int control, const RowBuffer* direct, int64_t* durations) {
    if (!direct || !(control & 1)) return failure;
    return run_completion(field, n, k, nodes, multipliers, basis, inverse, received, masks,
                          word, stats, control, nullptr, durations, direct);
}

API int complete(Field* field, int n, int k, const Symbol* nodes,
                 const Symbol* multipliers, const Symbol* basis, const Symbol* inverse,
                 const Symbol* received, const Symbol* masks, Symbol* word,
                 int* stats, int control) {
    return complete_ex(field, n, k, nodes, multipliers, basis, inverse, received, masks,
                       word, stats, control, nullptr, nullptr);
}
