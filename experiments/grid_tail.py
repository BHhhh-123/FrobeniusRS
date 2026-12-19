"""Exhaust fixed-node directions, using simple dense elimination independent of the grid."""
from collections import Counter
from fractions import Fraction
from itertools import product

from frobeniusrs import BinaryField


def count(modulus, d, m):
    f = BinaryField(modulus)
    q = f.size
    mul = [[f.mul(i,j) for j in range(q)] for i in range(q)]
    inverse = [0] + [f.inverse(i) for i in range(1,q)]
    options = []
    for x in range(m):
        v = [1]
        for j in range(1,d):
            v.append(mul[x][v[-1]])
        options.append([[mul[u][a] for a in v]+[mul[a][a] for a in v] for u in range(1,q)])
    # Scaling all directions together is an invertible column rescaling.
    # Set u_0=1 and enumerate every equivalence class exactly once.
    counts = Counter()
    for rows in product(options[0][:1],*options[1:]):
        pivots = {}
        for v in rows:
            for j in range(2*d):
                if not v[j]:
                    continue
                if j not in pivots:
                    pivots[j] = [mul[inverse[v[j]]][a] for a in v]
                    break
                v = [a ^ mul[v[j]][b] for a,b in zip(v,pivots[j])]
        delta = 2*d-len(pivots)
        if not counts:  # all directions equal to 1
            assert delta == (d+1)//2
        counts[delta] += 1
    assert sum(counts.values()) == (q-1)**(m-1)
    moment = sum((q**j-1)*v for j,v in counts.items())
    assert moment*(q-1)**(m-d) <= (q**d-1)*sum(counts.values())
    for j in range(1,d+1):
        actual = Fraction(sum(v for dim,v in counts.items() if dim>=j),sum(counts.values()))
        bound = Fraction(q**d-1,(q**j-1)*(q-1)**(m-d))
        assert actual<=bound, (q,d,m,j,actual,bound)
    print('q,d,m:', q,d,m,'nullity classes:',dict(sorted(counts.items())))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    for params in [(7,1,2),(7,2,4),(11,2,4),(11,2,5),(11,3,6),(11,3,7)]:
        count(*params)
