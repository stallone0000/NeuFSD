// Logical TNA reference. The wide atomic bucket requires target-specific
// lowering before it can be used to claim hardware resource or timing data.
struct hot_bucket_t {
    bit<32> k0; bit<32> n0;
    bit<32> k1; bit<32> n1;
    bit<32> k2; bit<32> n2;
    bit<32> k3; bit<32> n3;
    bit<32> votes;
}

control NeuFSDUpdate(in bit<104> tuple_key) {
    Hash<bit<32>>(HashAlgorithm_t.CRC32) fingerprint;
    Hash<bit<13>>(HashAlgorithm_t.CRC16) bucket_hash;
    Hash<bit<NEUFSD_ARRAY_INDEX_LEN>>(HashAlgorithm_t.CRC32) cold_hash;
    bit<32> key;
    bit<32> delta;
    Register<hot_bucket_t, bit<13>>(NEUFSD_BUCKET_NUM, {0,0,0,0,0,0,0,0,0}) hot;
    Register<bit<32>, bit<NEUFSD_ARRAY_INDEX_LEN>>(NEUFSD_ARRAY_SIZE, 0) cold;

    // Return the cold key and packet mass together. Mass zero means no write.
    RegisterAction<hot_bucket_t, bit<13>, bit<64>>(hot) update_hot = {
        void apply(inout hot_bucket_t b, out bit<64> folded) {
            bit<32> smallest = b.n0;
            bit<2> victim = 0;
            folded = 0;
            if (b.n0 == 0 || b.k0 == key) { b.k0 = key; b.n0 = b.n0 + 1; }
            else if (b.n1 == 0 || b.k1 == key) { b.k1 = key; b.n1 = b.n1 + 1; }
            else if (b.n2 == 0 || b.k2 == key) { b.k2 = key; b.n2 = b.n2 + 1; }
            else if (b.n3 == 0 || b.k3 == key) { b.k3 = key; b.n3 = b.n3 + 1; }
            else {
                if (b.n1 < smallest) { smallest = b.n1; victim = 1; }
                if (b.n2 < smallest) { smallest = b.n2; victim = 2; }
                if (b.n3 < smallest) { smallest = b.n3; victim = 3; }
                b.votes = b.votes + 1;
                if ((b.votes >> 3) < smallest) {
                    folded = key ++ 32w1;
                } else {
                    b.votes = 0;
                    if (victim == 0) { folded = b.k0 ++ b.n0; b.k0 = key; b.n0 = 1; }
                    else if (victim == 1) { folded = b.k1 ++ b.n1; b.k1 = key; b.n1 = 1; }
                    else if (victim == 2) { folded = b.k2 ++ b.n2; b.k2 = key; b.n2 = 1; }
                    else { folded = b.k3 ++ b.n3; b.k3 = key; b.n3 = 1; }
                }
            }
        }
    };
    RegisterAction<bit<32>, bit<NEUFSD_ARRAY_INDEX_LEN>, bit<32>>(cold) add_mass = {
        void apply(inout bit<32> value, out bit<32> updated) {
            value = value + delta;
            updated = value;
        }
    };
    apply {
        bit<13> bucket;
        bit<64> folded;
        bit<NEUFSD_ARRAY_INDEX_LEN> idx;
        bit<32> updated;
        key = fingerprint.get({tuple_key});
        bucket = bucket_hash.get({tuple_key});
        folded = update_hot.execute(bucket);
        delta = folded[31:0];
        if (delta != 0) {
            idx = cold_hash.get({folded[63:32]});
            updated = add_mass.execute(idx);
        }
    }
}
