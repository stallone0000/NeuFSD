"""Fixed-size packet state. Both decoders consume exactly the same snapshot."""
from collections import Counter
from hashlib import blake2b
from struct import Struct

WORD = Struct("<I")
SLOT = Struct("<13sI")
WAYS = 4
BUCKETS = 128
STRIDE = WORD.size + WAYS * SLOT.size
OFFSET = BUCKETS * STRIDE
BYTES = 16 * 1024
CELLS = (BYTES - OFFSET) // WORD.size


def index(key, region, size):
    digest = blake2b(key, digest_size=8, person=region).digest()
    return int.from_bytes(digest, 'little') % size


class Sketch:
    def __init__(self):
        self.data = bytearray(BYTES)

    def fold(self, key, mass):
        pos = OFFSET + WORD.size * index(key, b'cold', CELLS)
        value, = WORD.unpack_from(self.data, pos)
        WORD.pack_into(self.data, pos, value + mass)

    def insert(self, key):
        if len(key) != 13:
            raise ValueError("expected normalized 13-byte key")
        start = STRIDE * index(key, b'hot', BUCKETS)
        minimum = 1 << 32
        for i in range(WAYS):
            pos = start + WORD.size + i * SLOT.size
            old, count = SLOT.unpack_from(self.data, pos)
            if count == 0 or old == key:
                SLOT.pack_into(self.data, pos, key, count + 1)
                return
            if count < minimum:
                minimum, victim, displaced = count, pos, old

        votes = WORD.unpack_from(self.data, start)[0] + 1
        if votes >= 8 * minimum:
            self.fold(displaced, minimum)
            SLOT.pack_into(self.data, victim, key, 1)
            votes = 0
        else:
            self.fold(key, 1)
        WORD.pack_into(self.data, start, votes)

    def snapshot(self):
        hot = Counter()
        for start in range(0, OFFSET, STRIDE):
            for i in range(WAYS):
                _, count = SLOT.unpack_from(self.data, start + WORD.size + i * SLOT.size)
                if count:
                    hot[count] += 1
        cold = Counter(n for n, in WORD.iter_unpack(memoryview(self.data)[OFFSET:]) if n)
        return hot, cold
