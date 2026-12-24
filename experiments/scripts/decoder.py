"""Small synthetic-only MLP estimating singleton mass in a cold cell."""
from collections import Counter
from math import exp, log1p, tanh
from random import Random

from sketch import CELLS


def forward(model, size, occupancy):
    weights, output = model
    x = [1., log1p(size), occupancy]
    hidden = [1.] + [tanh(sum(a*b for a, b in zip(row, x))) for row in weights]
    y = 1 / (1 + exp(-sum(a*b for a, b in zip(output, hidden))))
    return x, hidden, y


def train():
    # Simulate independent cold flows hashing into cells. No trace inputs.
    rng = Random(742)
    weights = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(6)]
    output = [0.] * 7
    model = weights, output
    for _ in range(120):
        counts, singles = Counter(), Counter()
        for _ in range(rng.randint(200, 6000)):
            cell = rng.randrange(CELLS)
            size = min(128, int(rng.paretovariate(1.3)))
            counts[cell] += size
            singles[cell] += int(size == 1)
        for cell, size in counts.items():
            if size == 1:
                continue
            x, hidden, y = forward(model, size, len(counts) / CELLS)
            step = .02 * (singles[cell] / size - y)
            for i, row in enumerate(weights, 1):
                delta = step * output[i] * (1 - hidden[i] ** 2)
                for j, value in enumerate(x):
                    row[j] += delta * value
            for i, value in enumerate(hidden):
                output[i] += step * value
    return model


def predict(hot, cold, model):
    direct = hot + cold
    learned = hot.copy()
    occupancy = sum(cold.values()) / CELLS
    for size, count in cold.items():
        if size == 1:
            learned[1] += count
            continue
        # Assign a fraction of packets to singletons and retain the
        # remaining mass at the observed size. Both branches preserve mass.
        fraction = forward(model, size, occupancy)[2]
        learned[1] += count * size * fraction
        learned[size] += count * (1 - fraction)
    return {'direct': direct, 'mlp': learned}
