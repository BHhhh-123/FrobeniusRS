#pragma once

// An aligned block of 2^h field labels is a coset of span(1,...,2^(h-1)).
// S_h is its monic subspace polynomial at the origin.  Use the products
// of S_h / S_h(2^h) as the FFT basis, indexed by the binary digits of j.
struct AdditiveGrid {
    const Field& f;
    Row factor;
    std::array<Symbol, max_degree> jump{}, derivative{};

    explicit AdditiveGrid(const Field& field) : f(field), factor(f.q) {
        Row values(f.q);
        for (int x = 0; x < f.q; ++x) values[x] = Symbol(x);
        Symbol slope = 1;
        for (int h = 0; h < f.s; ++h) {
            const int step = 1 << h;
            jump[h] = values[step];
            Symbol inverse = f.inv(jump[h]);
            derivative[h] = f.mul(slope, inverse);
            slope = f.mul(slope, jump[h]);
            for (int base = 0; base < f.q; base += 2 * step) {
                factor[base + step] = f.mul(values[base], inverse);
                // S_(h+1)(x) = S_h(x) * (S_h(x) + S_h(2^h)).
                values[base] = f.mul(values[base], values[base] ^ jump[h]);
            }
        }
    }

    // Each entry is a vector of independent polynomials. The two half
    // cosets have normalized factors c and c+1. Inverse runs bottom up.
    template<int width, bool inverse>
    void transform(Symbol* data, int origin, int length) const {
        for (int step = inverse ? 1 : length / 2; step && step < length;
             step = inverse ? step * 2 : step / 2) {
            for (int base = 0; base < length; base += 2 * step) {
                const Symbol c = factor[origin + base + step];
                const Symbol* products = f.exp.data() + f.log[c];
                Symbol* a = data + base * width;
                Symbol* b = a + step * width;
                if (!c) {
                    for (int j = 0; j < step * width; ++j) b[j] ^= a[j];
                    continue;
                }
                for (int j = 0; j < step * width; ++j) {
                    if constexpr (inverse) b[j] ^= a[j];
                    a[j] ^= products[f.log[b[j]]];
                    if constexpr (!inverse) b[j] ^= a[j];
                }
            }
        }
    }

    // For W the polynomial of degree < q with values a_j, at x_i its
    // derivative is sum_{j!=i} a_j/(x_i+x_j), by Lagrange on X^q+X.
    // Differentiating a basis element deletes one set bit at a time.
    void cauchy(Row& values) const {
        transform<1, true>(values.data(), 0, f.q);
        Row diff(f.q);
        for (int h = 0; h < f.s; ++h) {
            int step = 1 << h;
            const Symbol* products = f.exp.data() + f.log[derivative[h]];
            for (int base = 0; base < f.q; base += 2 * step) {
                for (int j = base; j < base + step; ++j)
                    diff[j] ^= products[f.log[values[j + step]]];
            }
        }
        transform<1, false>(diff.data(), 0, f.q);
        values.swap(diff);
    }
};
