"""Ordinary RS codes with fixed nodes, multipliers and physical bases."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median

from compare_m4ri import ProjectedDecoder, paired
from compare_projected import MODULI, _dense_word
from frobeniusrs import BinaryField, GRSCode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=Path('build/grid'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.methods, args.repeats = ['grid', 'planes'], 5
    decoder = ProjectedDecoder(args.build / 'projected.dll', adapter=args.build / 'm4ri_adapter.dll',
                               profile=True)
    seed, n = 519318, 16384
    code = GRSCode(BinaryField(MODULI[n]), n//2, range(n))
    hashes = {name: sha256((args.build / name).read_bytes()).hexdigest()
              for name in ('projected.dll', 'm4ri_adapter.dll', 'm4ri-2.dll')}
    data = dict(n=n, seed=seed, hashes=hashes, columns_ms=['total','setup','solve','recovery'], rows=[])
    for sample in range(5):
        rng = Random(f'rs/{seed}/{sample}')
        word = tuple(_dense_word(code, rng))
        # One intact symbol resolves the ambiguity of adding a constant.
        choices = {'aligned': [0] + [1]*(n-1),
                   'varied': [0] + [1 << rng.randrange(code.field.degree) for _ in range(n-1)]}
        perm = [0] + rng.sample(range(1,n), n-1)
        permuted = GRSCode(code.field, n//2, perm)
        choices['reordered'] = choices['aligned']
        for name in rng.sample(list(choices), len(choices)):
            masks = choices[name]
            current = permuted if name == 'reordered' else code
            sent = tuple(word[x] for x in current.nodes)
            received = [a & ~b for a, b in zip(sent, masks)]
            row = paired(args, decoder, n, seed, sample, inputs=(current,sent,received,masks))
            row['pattern'] = name
            data['rows'].append(row)
            print(sample, name, row['aligned_projection'], row['planes_equations'],
                  *[round(median(x[0] for x in row[m]['warm']),2) for m in args.methods], flush=True)
            args.out.write_text(json.dumps(data, indent=1)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
