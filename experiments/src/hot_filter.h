/* A shared four-way filter routes mass to independent cold counter replicas.
 * Slot layout uses bytes to avoid unaligned integer accesses. */
#define BUCKET_COUNT 128
#define WAYS 4
#define PHI 100
#define LAMBDA 8

typedef struct { uint8_t key[13], count[4]; } Slot;
typedef struct { uint32_t votes; Slot slots[WAYS]; } Bucket;
_Static_assert(sizeof(Bucket) == 72, "Unexpected hot bucket layout");

static uint32_t frequency(const Slot *slot) {
    uint32_t n;
    memcpy(&n, slot->count, sizeof n);
    return n;
}

static void store(Slot *slot, const uint8_t *key, int len, uint32_t n) {
    memcpy(slot->key, key, len);
    memcpy(slot->count, &n, sizeof n);
}

static void fold(const Args *a, uint32_t *cold, const uint8_t *key, uint32_t mass) {
    for (int seed = a->start_seed; seed < a->end_seed; ++seed) {
        uint32_t h = murmur3_x86_32(key, a->key_size, (uint32_t)seed);
        size_t base = (size_t)(seed - a->start_seed) * a->counters;
        cold[base + h % a->counters] += mass;
    }
}

static void insert(const Args *a, Bucket *table, uint32_t *cold, const uint8_t *key) {
    Bucket *b = &table[murmur3_x86_32(key, a->key_size, 0x9e3779b9u) % BUCKET_COUNT];
    Slot *victim = b->slots;
    for (int i = 0; i < WAYS; ++i) {
        Slot *s = &b->slots[i];
        uint32_t n = frequency(s);
        if (!n || !memcmp(s->key, key, a->key_size)) {
            store(s, key, a->key_size, n + 1);
            return;
        }
        if (n < frequency(victim)) victim = s;
    }
    if (++b->votes < (uint64_t)LAMBDA * frequency(victim)) {
        fold(a, cold, key, 1);
        return;
    }
    fold(a, cold, victim->key, frequency(victim));
    store(victim, key, a->key_size, 1);
    b->votes = 0;
}

/* Fold remaining light slots at window close. Keep only observed hot counts. */
static int finish(const Args *a, Bucket *table, uint32_t *cold) {
    FILE *out = fopen(a->hot_output, "w");
    if (!out) return 1;
    for (int i = 0; i < BUCKET_COUNT; ++i) {
        for (int j = 0; j < WAYS; ++j) {
            Slot *s = &table[i].slots[j];
            uint32_t n = frequency(s);
            if (n > PHI) {
                if (fprintf(out, "%u\n", n) < 0) { fclose(out); return 1; }
            } else if (n) fold(a, cold, s->key, n);
        }
    }
    return fclose(out) != 0;
}
