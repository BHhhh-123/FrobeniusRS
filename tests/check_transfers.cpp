// Independent scalar oracle: update all evaluation points after every pivot.
// Compile this single translation unit with packed.obj (see grid_projection.md).
#include "../src/frobeniusrs/native/projected.cpp"
#include <random>
#include <iostream>

int main() {
    std::mt19937 rng(20261220);
    int blocks = 0, points = 0, constants = 0, conflicts = 0;
    for (auto [s, mod] : {std::pair{2,7}, {3,11}, {4,19}, {5,37}, {6,67}, {7,131}, {8,285}}) {
        Field f(s, mod);
        AdditiveGrid grid(f);
        const int q = f.q;
        auto random_element = [&]() { return Symbol(rng() % q); };
        for (int trial = 0; trial < 72; ++trial) {
            int h = trial % (s+1), b = 1 << h, start = (rng() % (q/b)) * b;
            int d = 1 + rng() % (q/2);
            if (trial < s+1) d = q/2;
            GridProjection system(grid, d);
            for (auto& c : system.conditions) {
                for (auto& v : c) v = random_element();
                if (trial < s+1) c[2] = 1;
                else if (rng()%5 == 0) c = {};
                else if (rng()%9 == 0) c = {0,0,0,1};
            }
            const auto input = system.conditions;
            int cap[3] = {(d+1)/2,d/2,d}, lead = -2;
            bool conflict = false;
            using Matrix = std::array<std::array<Symbol,4>,4>;
            std::vector<Matrix> matrix(q);
            for (auto& M : matrix) for (int j=0;j<4;++j) M[j][j]=1;
            for (int a=start; a<start+b; ++a) {
                std::array<Symbol,4> disc{};
                for (int i=0;i<4;++i) for (int j=0;j<4;++j)
                    disc[i] ^= f.mul(matrix[a][i][j], input[a][j]);
                int p=-1;
                for (int i=0;i<3;++i) if (disc[i] && cap[i]>0 && (p<0 || cap[i]>cap[p])) p=i;
                if (lead == -2) lead=p;
                else if (lead != p) lead=-1;
                if (p<0) {
                    if (disc[3] && (cap[0]+cap[1]+cap[2])) conflict=true;
                    continue;
                }
                --cap[p];
                for (int z=0;z<q;++z) {
                    auto& M=matrix[z];
                    for (int i=0;i<4;++i) if (i!=p) {
                        Symbol factor = f.mul(disc[i],f.inv(disc[p]));
                        for (int j=0;j<4;++j) M[i][j] ^= f.mul(factor,M[p][j]);
                    }
                    for (auto& v : M[p]) v=f.mul(v,Symbol(z^a));
                }
            }
            Row out(12*b), scratch(24*b);
            if (system.visit(start,h,out.data(),scratch.data())!=lead || conflict!=system.conflict
                || !std::equal(cap,cap+3,system.capacity)) return 1;
            ++blocks; constants += lead>=0; conflicts += conflict;
            for (int pass=0;pass<(b==q ? 1 : 2);++pass) {
                if (pass) {
                    system.extend(out.data(),scratch.data(),h,lead);
                    out.swap(scratch);
                }
                for (int z=0;z<b;++z) {
                    const auto& M=matrix[(start ^ (pass*b))+z];
                    const bool affine_only = b==q && system.remaining!=1;
                    for (int i=affine_only ? 3 : 0;i<4;++i) for (int j=0;j<(affine_only ? 2 : 3);++j)
                        if (out[z*12 + i*3+j] != M[i][j]) return 2;
                    ++points;
                }
            }
            Row weights(q);
            for (auto& x : weights) x=random_element();
            Row actual=weights;
            grid.cauchy(actual);
            for (int i=0;i<q;++i) {
                Symbol expected=0;
                for (int j=0;j<q;++j) if (j!=i) expected ^= f.mul(weights[j], f.inv(Symbol(i^j)));
                if (actual[i]!=expected) return 3;
            }
        }
    }
    std::cout << blocks << " blocks, " << points << " point comparisons, " << constants
              << " nonzero leading terms, " << conflicts << " conflicts; all matched.\n";
}
