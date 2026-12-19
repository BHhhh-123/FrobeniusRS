#pragma once

// At depth 2 the components are P0_even(Z), P0_odd(Z), P1(Z), 1 with
// Z = x^2. After removing intact nodes each point gives at most one row
// condition. The last column of every transfer is (0,0,0,1)^T, implicit.
struct GridProjection {
    static constexpr int width = 12;
    const AdditiveGrid& grid;
    const Field& f;
    using Column = std::array<Symbol, 4>;
    std::vector<Column> conditions;
    int capacity[3], remaining;
    bool conflict = false;

    GridProjection(const AdditiveGrid& g, int d)
        : grid(g), f(g.f), conditions(f.q), capacity{(d+1)/2, d/2, d}, remaining(2*d) {}

    // Return the only possible nonzero highest coefficient, E_pp, as p.
    // A missing condition or a change of pivot makes that coefficient zero.
    int leaf(int point, Symbol* out) {
        const auto& col = conditions[point];
        std::fill_n(out, width, 0);
        out[0] = out[4] = out[8] = 1;
        if (!remaining) return -1;
        int p = -1, best = 0;
        for (int i = 0; i < 3; ++i) {
            if (capacity[i] > best && col[i]) {
                p = i;
                best = capacity[i];
            }
        }
        if (p < 0) {
            if (col[3]) conflict = true;
            return -1;
        }
        const Symbol reciprocal = f.inv(col[p]);
        for (int i = 0; i < 4; ++i)
            out[3*i + p] ^= f.mul(col[i], reciprocal);
        --capacity[p];
        --remaining;
        return p;
    }

    void extend(const Symbol* src, Symbol* dst, int h, int leading) const {
        int length = 1 << h;
        std::copy_n(src, length * width, dst);
        // Work with T(Z+origin), so the two cosets always start at 0 and
        // length, even for the right-to-left extension (characteristic 2).
        grid.transform<width, true>(dst, 0, length);
        grid.transform<width, false>(dst, length, length);
        // Interpolation on b points only recovers the remainder modulo
        // S_h(Z+origin). At every sibling point this monic divisor has
        // the same value S_h(2^h); restore the degree-b term there.
        if (leading >= 0) {
            for (int j = 0; j < length; ++j)
                dst[width*j + 4*leading] ^= grid.jump[h];
        }
    }

    void apply(const Symbol* a, Column& col) const {
        const Column v = col;
        for (int i = 0; i < 4; ++i) {
            col[i] = f.mul(a[3*i], v[0]) ^ f.mul(a[3*i+1], v[1])
                   ^ f.mul(a[3*i+2], v[2]) ^ (i == 3 ? v[3] : 0);
        }
    }

    void compose(const Symbol* right, Symbol* left) const {
        for (int j = 0; j < 3; ++j) {
            Column col{left[j], left[3+j], left[6+j], left[9+j]};
            apply(right, col);
            for (int i = 0; i < 4; ++i) left[3*i+j] = col[i];
        }
    }

    // out: length matrices; scratch: fewer than 2*length matrices.
    int visit(int origin, int h, Symbol* out, Symbol* scratch) {
        if (!h) return leaf(origin, out);
        const int half = 1 << (h-1), offset = half * width;
        // If the third capacity stays strictly largest throughout a
        // full block, all pivots are 2. Its row is multiplied by the
        // node polynomial; the other rows interpolate their ratios to
        // that row. At the block's own nodes these are just the input
        // ratios, since each later correction vanishes at earlier nodes.
        if (capacity[2] >= 2*half + std::max(capacity[0], capacity[1])) {
            int j = 0;
            while (j < 2*half && conditions[origin+j][2]) ++j;
            if (j == 2*half) {
                for (int i = 0; i < 2*half; ++i)
                    leaf(origin+i, out + i*width);
                return 2;
            }
        }
        int left = visit(origin, h-1, out, scratch);
        extend(out, out + offset, h-1, left);
        for (int j = 0; j < half; ++j)
            apply(out + offset + width*j, conditions[origin + half + j]);
        int right = visit(origin + half, h-1, scratch + offset, scratch + 2*offset);
        extend(scratch + offset, scratch, h-1, right);
        if (h == f.s && remaining != 1) {
            // At the root only the affine row's first two components
            // contribute to a unique P0. Keep all rows for the line case.
            for (int j = 0; j < 2*offset; j += width) {
                const Symbol* r = scratch + j + 9;
                for (int k = j; k < j+2; ++k)
                    out[k+9] ^= f.mul(r[0],out[k]) ^ f.mul(r[1],out[k+3]) ^ f.mul(r[2],out[k+6]);
            }
        } else {
            for (int j = 0; j < 2*offset; j += width)
                compose(scratch + j, out + j);
        }
        return left == right ? left : -1;
    }

    int solve(Row& result) {
        result.resize(width * f.q);
        Row workspace(2 * width * f.q);
        visit(0, f.s, result.data(), workspace.data());
        if (conflict) return inconsistent;
        return remaining > 1 ? retry : remaining;
    }
};
