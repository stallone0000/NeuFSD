"""Report both fixed decoders on every window, with no model selection."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
from random import Random

from decoder import predict, train
from sketch import BYTES, Sketch
from timestamp_windows import MANIFEST, sha256_file


def metrics(real, estimate):
    if not all(math.isfinite(n) for n in estimate.values()):
        raise ValueError('non-finite prediction')
    pred = {k: max(0., v) for k, v in estimate.items() if v > 0}
    errors, masses = [], []
    for k in sorted(real.keys() | pred.keys()):
        a, b = real.get(k, 0), pred.get(k, 0)
        if a + b:
            errors.append(abs(a - b))
            masses.append((a + b) / 2)
    if not masses:
        return dict(wmrd=0., mrd=0.)
    return dict(wmrd=sum(errors) / sum(masses),
                mrd=sum(e/m for e, m in zip(errors, masses)) / len(masses))


def mass(hist):
    return sum(k * n for k, n in hist.items())


def evaluate(keys, model):
    sketch = Sketch()
    for key in keys():
        sketch.insert(key)
    estimates = predict(*sketch.snapshot(), model)
    # Replay separately for scoring only. No exact table exists during insertion.
    truth = Counter(Counter(keys()).values())
    if not truth or any(not math.isclose(mass(h), mass(truth)) for h in estimates.values()):
        raise ValueError('empty window or packet mass mismatch')
    return dict(packets=mass(truth), truth=truth, predictions=estimates,
                scores={name: metrics(truth, h) for name, h in estimates.items()})


def read_keys(path, width, window):
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as source:
        while record := source.read(width):
            if len(record) != width:
                raise ValueError('truncated record')
            digest.update(record)
            count += 1
            yield record[8:].ljust(13, b'\0') if width == 16 else record[:13]
    if count != window['records'] or digest.hexdigest() != window['sha256']:
        raise ValueError('window failed integrity check')


def demo():
    rng = Random(904)
    for _ in range(12000):
        yield rng.randrange(2500).to_bytes(13, 'big')


def run(directory=None):
    model = train()
    result = dict(sketch_bytes=BYTES, python=platform.python_version(),
                  training='synthetic only, seed 742', windows=[])
    if directory is None:
        result.update(mode='synthetic demo, seed 904', windows=[evaluate(demo, model)])
        return result
    manifest = json.loads((directory / MANIFEST).read_text())
    config = manifest['config']
    width = config['output_record_size']
    if width not in (13, 16, 21) or not manifest['windows']:
        raise ValueError('unsupported record format or empty manifest')
    result.update(mode=config['window_mode'], manifest=manifest)
    for i, window in enumerate(manifest['windows']):
        if window['index'] != i or window['file'] != f'dataset_{i:04d}.dat':
            raise ValueError('unexpected window order')
        path = directory / window['file']
        row = evaluate(lambda: read_keys(path, width, window), model)
        result['windows'].append(dict(index=i, partial=window['partial'], **row))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true')
    source.add_argument('--windows', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = run(args.windows)
    report['code_sha256'] = {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    if args.output:
        with args.output.open('x') as out:
            json.dump(report, out, indent=2, allow_nan=False)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
