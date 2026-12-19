"""Run after building the optional Windows DLL from the source checkout."""
from pathlib import Path
from random import Random

from frobeniusrs import BinaryField, GRSCode
from frobeniusrs.projected import ProjectedDecoder


def main():
    dll = Path(__file__).resolve().parents[1] / 'build' / 'grid' / 'projected.dll'
    if not dll.is_file():
        raise SystemExit(r'From the repository root run: cmd /c benchmarks\build_projected.cmd build\grid')
    rng = Random(20261220)
    code = GRSCode(BinaryField(285), 128, range(256), [rng.randrange(1, 256) for _ in range(256)])
    sent = code.encode([rng.randrange(256) for _ in range(code.dimension)])
    masks = [1 << rng.randrange(8) for _ in sent]
    received = [x & ~m for x, m in zip(sent, masks)]
    decoder = ProjectedDecoder(dll)
    result = decoder.decode(code, received, masks, fft=True)
    assert result.recovered_word == sent and result.dimension == 0
    assert result.grid_projection and not result.fallback
    print(f'Recovered all {code.length} symbols. Depth {result.depth}, binary dimension {result.dimension}.')

    # Ordinary RS: two fixed lost bits. 17 = 4*(5-1)+1 is sufficient
    # to determine every nonconstant coefficient of a degree < 5 message.
    fixed = GRSCode(BinaryField(285), 5, range(17))
    sent = fixed.encode([11, 7, 23, 2, 67])
    for masks, expected in [([3]*17, 2), ([1, 2]+[3]*15, 0)]:
        received = [x & ~m for x, m in zip(sent, masks)]
        result = decoder.decode(fixed, received, masks, fft=True)
        assert result.subspace_projection and not result.fallback
        assert result.dimension == expected
        if not expected:
            assert result.recovered_word == sent
        print(f'RS(17,5): compatible words = {1 << result.dimension}.')


if __name__ == '__main__':
    main()
