"""Recompute paired medians across seeds and validate archived calls (stdlib only)."""
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median

ROOT = Path(__file__).resolve().parent


def check(files, binaries=None):
    groups = defaultdict(list)
    counts = set()
    calls = 0
    for name in files:
        data = json.loads((ROOT / (name+'.json')).read_text())
        opts = data['options']
        if binaries:
            for file, digest in data['hashes'].items():
                assert sha256((binaries/file).read_bytes()).hexdigest() == digest
        for cell in data['cells']:
            n, seed = cell['n'], cell['seed']
            assert seed in opts['seeds'] and n in opts['sizes']
            # The sparse replay predates the --dense option.
            assert 'dense' in opts or name == 'grid_replay'
            label = ('sparse' if not opts.get('dense', False) else
                     'iid' if opts['erasure'] else 'spread'+str(opts['fraction']))
            assert len(cell['rows']) == opts['samples']
            for j, row in enumerate(cell['rows']):
                key = (label, n, seed, j)
                assert key not in counts and row['seed']==seed and row['sample']==j
                counts.add(key)
                order = opts['methods'].copy()
                Random(f'order/{seed}/{j}/{n}').shuffle(order)
                assert order == row['order'] and row['k']*2==n and row['q']==1<<(n-1).bit_length()
                assert row['depth']==2 and row['used_grid'] and not row['grid_fallback']
                assert row['unknown']==row['d']==row['k']-row['intact']
                if opts['erasure'] is None:
                    assert row['missing']==n-row['intact']==round(n*opts['fraction'])
                entry = dict(intact=row['intact'], variables=row['unknown'])
                for method in order:
                    runs = row[method]
                    assert len(runs['warm'])==opts['repeats']
                    for run in [runs['cold'],*runs['warm']]:
                        assert len(run)==4 and all(isfinite(x) and x>=0 for x in run)
                        assert run[0]+1e-8 >= sum(run[1:]) and run[0]>0
                        calls += 1
                    entry[method] = median(run[0] for run in runs['warm'])
                    entry[method+'_cold'] = runs['cold'][0]
                groups[(label,n)].append(entry)
        assert len(data['cells'])==len(opts['seeds'])*len(opts['sizes'])
    print(len(counts),'inputs,',calls,'calls')
    for key, rows in groups.items():
        print(key,len(rows),{col:round(median(r[col] for r in rows),4) for col in rows[0]})
        for method in ('planes','projected'):
            if method not in rows[0]:
                continue
            ratios=[r[method]/r['grid'] for r in rows]
            print(method,'min/median/max',*[round(fn(ratios),4) for fn in (min,median,max)],
                  'wins warm/cold',sum(x>1 for x in ratios),sum(r[method+'_cold']>r['grid_cold'] for r in rows))


def fixed_budget():
    data = json.loads((ROOT/'fixed_budget.json').read_text())
    n, seed = data['n'], data['seed']
    assert (n, seed) == (16384, 1202017)
    groups = defaultdict(list)
    seen = set()
    for r in data['rows']:
        sample, intact = r['sample'], r['intact']
        assert r['seed'] == seed and r['missing'] == n == r['q']
        assert r['depth'] == 2 and r['used_grid'] and not r['grid_fallback']
        assert r['doubles'] == intact and r['unknown'] == r['d'] == n//2-intact
        assert (sample, intact) not in seen
        seen.add((sample, intact))
        order = ['grid', 'planes']
        Random(f'order/{seed}/{sample}/{n}').shuffle(order)
        assert order == r['order']
        for method in order:
            runs = r[method]
            assert len(runs['warm']) == 5
            for t in [runs['cold'], *runs['warm']]:
                assert len(t) == 4 and all(isfinite(x) and x >= 0 for x in t)
                assert t[0] > 0 and t[0]+1e-8 >= sum(t[1:])
        grid, binary = [median(t[0] for t in r[m]['warm']) for m in ('grid','planes')]
        groups[intact].append((grid, binary, binary/grid))
    assert seen == {(j,i) for j in range(7) for i in (0,2048,4096)}
    print('Fixed budget:', len(seen), 'inputs,', 12*len(seen), 'calls')
    for i, rows in sorted(groups.items()):
        print(i, *[round(median(col),4) for col in zip(*rows)], 'wins', sum(r[2]>1 for r in rows))


def fixed_rs():
    data = json.loads((ROOT/'fixed_rs.json').read_text())
    n, seed = data['n'], data['seed']
    assert (n,seed) == (16384,519318)
    seen, groups = set(), defaultdict(list)
    for row in data['rows']:
        name, j = row['pattern'], row['sample']
        assert (name,j) not in seen and row['seed'] == seed
        seen.add((name,j))
        assert row['depth'] == 2 and row['used_grid'] and not row['fallback']
        assert row['aligned_projection'] == (name != 'varied')
        assert row['planes_equations'] == (106496 if name == 'aligned' else 8199)
        assert row['intact'] == 1 and row['missing'] == n-1 and row['unknown'] == n//2-1
        order = ['grid', 'planes']
        Random(f'order/{seed}/{j}/{n}').shuffle(order)
        assert order == row['order']
        for key in order:
            calls = row[key]
            assert len(calls['warm']) == 5
            for t in [calls['cold'],*calls['warm']]:
                assert len(t) == 4 and all(isfinite(x) and x >= 0 for x in t)
                assert t[0] > 0 and t[0]+1e-8 >= sum(t[1:])
        grid, binary = [median(t[0] for t in row[m]['warm']) for m in ('grid','planes')]
        groups[name].append((grid, binary, binary/grid))
    assert seen == {(key,j) for key in ('aligned','reordered','varied') for j in range(5)}
    print('Fixed RS:', len(seen), 'inputs,', 12*len(seen), 'calls')
    for key, rows in sorted(groups.items()):
        print(key, *[round(median(col),4) for col in zip(*rows)], 'wins', sum(r[2]>1 for r in rows))


def memory():
    raw=json.loads((ROOT/'grid_memory.json').read_text())
    assert len(raw)==14 and {(r['method'],r['sample']) for r in raw}=={
        (m,i) for m in ('grid','planes') for i in range(7)}
    for m in ('grid','planes'):
        for metric in ('commit','rss'):
            deltas=[]
            for r in raw:
                if r['method']!=m:
                    continue
                assert r['seed']==31415926 and r['n']==16384
                assert r['after']['peak_'+metric]>r['before']['peak_'+metric]
                deltas.append((r['after']['peak_'+metric]-r['before'][metric])/2**20)
            print(m,metric,median(deltas),'MiB')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    check(['grid_dense','grid_gap','grid_fraction_0.875','grid_fraction_0.75','grid_iid','grid_replay'])
    memory()
    check(['review_spread','review_iid'])
    fixed_budget()
    fixed_rs()
