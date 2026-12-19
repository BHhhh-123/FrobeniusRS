"""Same codewords, same erased-bit count, different numbers of intact symbols."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median

from compare_m4ri import ProjectedDecoder, instance, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=Path('build/grid'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    decoder = ProjectedDecoder(args.build / 'projected.dll', adapter=args.build / 'm4ri_adapter.dll',
                               profile=True)
    args.methods = ['grid', 'planes']
    args.repeats = 5
    seed, n = 1202017, 16384
    moves = [0, n//8, n//4]
    hashes = {name: sha256((args.build / name).read_bytes()).hexdigest()
              for name in ('projected.dll','m4ri_adapter.dll','m4ri-2.dll')}
    data = dict(n=n, seed=seed, hashes=hashes, columns_ms=['total','setup','solve','recovery'], rows=[])
    for sample in range(7):
        code, word, _, base = instance(n, None, seed, sample, dense=True)
        rng = Random(f'relocate/{seed}/{sample}')
        indices = rng.sample(range(n),n)
        # Nested groups of donors and receivers; keep the original erasure on each receiver.
        extra = [1 << rng.choice([b for b in range(code.field.degree) if (1 << b) != base[i]])
                 for i in indices[n//2:]]
        for moved in rng.sample(moves, len(moves)):
            masks = base.copy()
            for j in range(moved):
                masks[indices[j]] = 0
                masks[indices[n//2+j]] |= extra[j]
            observed = [a & ~b for a,b in zip(word,masks)]
            row = paired(args,decoder,n,seed,sample,inputs=(code,word,observed,masks))
            assert row['missing']==n and row['intact']==moved
            row['doubles'] = sum(m.bit_count()==2 for m in masks)
            data['rows'].append(row)
            print(sample,moved,row['depth'],row['fallback'],*[round(median(x[0] for x in row[m]['warm']),2)
                  for m in args.methods],flush=True)
    args.out.write_text(json.dumps(data,indent=1)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
