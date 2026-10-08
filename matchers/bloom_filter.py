# matchers/bloom_filter.py
#
# Stdlib-only Bloom filter (no mmh3/bitarray dependency, so it runs anywhere
# Python 3 does) using the double-hashing scheme g_i(x) = (h1(x) + i*h2(x)) mod size.
#
# Two base-hash choices are supported (hash_fn=...):
#   "crc32"  (default; the variant used for all throughput/accuracy results):
#            h1, h2 = zlib.crc32 of "1:"+x and "2:"+x. Fast, BUT CRC32 is affine
#            over GF(2), so crc32("1:"+x) XOR crc32("2:"+x) is a constant for
#            all x of equal length -- h1 and h2 are NOT independent. The size
#            sweep (bloom_sweep.py) shows this can inflate the false-positive
#            rate far above the theoretical bound at some bit-array sizes.
#   "blake2b": h1, h2 = the two 64-bit halves of one BLAKE2b-128 digest of x,
#            i.e. double hashing over two effectively independent hashes
#            (Kirsch-Mitzenmacher).
#   "enhanced": enhanced double hashing (Dillinger & Manolios, FMCAD 2004) over the
#            BLAKE2b halves: g_0 = a, g_{i+1} = g_i + b_i, b_{i+1} = b_i + i (mod size).
#   "independent": no double hashing -- k independent indexes taken from
#            consecutive 64-bit chunks of one BLAKE2b digest (k <= 8). This is
#            the setting the classical (1 - e^{-kN/M})^k analysis assumes.
#
# IMPORTANT FIX vs. the original version of this file:
# The previous `BloomSignatureMatcher.match()` tested whether each KNOWN
# SIGNATURE string was present in the bloom filter (`sig in self.bloom`),
# which is *always true* since every signature was inserted at construction
# time -- it is not a function of the input packet at all. It then fell back
# to an exact Python substring check (`sig in text`) to decide the result.
# That makes the Bloom "engine" behave as a plain exact multi-pattern scan
# with the bloom filter never actually consulted about the packet's content,
# so it could never exhibit the false positives that are Bloom filters'
# defining trade-off -- contradicting the very property this algorithm is
# included in the study to illustrate.
#
# The corrected version below queries the bloom filter about *candidate
# substrings drawn from the packet itself* (a sliding window at each
# registered signature length), which is how a Bloom filter is actually used
# as a pre-filter ahead of exact matching. This lets the filter both detect
# true signatures (no false negatives, by construction) and occasionally
# flag an unrelated window as a false positive due to hash collisions --
# which is then measurable and reported honestly rather than assumed.

import hashlib
import zlib


def _digest(item: str, seed: int) -> int:
    # zlib.crc32 is a fast, deterministic, non-cryptographic hash -- entirely
    # adequate for a Bloom filter's bit-index computation (no adversarial
    # collision resistance is required here) and orders of magnitude faster
    # than a cryptographic hash when scanning hundreds of windows per packet.
    return zlib.crc32(f"{seed}:{item}".encode("utf-8"))


class BloomFilter:
    def __init__(self, size=80000, hash_count=7, hash_fn="crc32"):
        if hash_fn not in ("crc32", "blake2b", "enhanced", "independent"):
            raise ValueError("hash_fn must be 'crc32', 'blake2b', 'enhanced' or 'independent'")
        if hash_fn == "independent" and hash_count > 8:
            raise ValueError("'independent' supports hash_count <= 8")
        self.size = size
        self.hash_count = hash_count
        self.hash_fn = hash_fn
        self.bit_array = bytearray((size + 7) // 8)

    def _base_hashes(self, item):
        if self.hash_fn in ("blake2b", "enhanced"):
            d = hashlib.blake2b(item.encode("utf-8"), digest_size=16).digest()
            return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little")
        return _digest(item, 1), _digest(item, 2)

    def _indexes(self, item):
        if self.hash_fn == "independent":
            d = hashlib.blake2b(item.encode("utf-8"), digest_size=8 * self.hash_count).digest()
            for i in range(self.hash_count):
                yield int.from_bytes(d[8 * i:8 * i + 8], "little") % self.size
            return
        a, b = self._base_hashes(item)
        if self.hash_fn == "enhanced":
            x, y = a % self.size, b % self.size
            for i in range(self.hash_count):
                yield x
                x = (x + y) % self.size
                y = (y + i) % self.size
            return
        h1 = a % self.size
        h2 = (b % (self.size - 1)) + 1
        for i in range(self.hash_count):
            yield (h1 + i * h2) % self.size

    def add(self, item):
        for idx in self._indexes(item):
            self.bit_array[idx // 8] |= (1 << (idx % 8))

    def __contains__(self, item):
        for idx in self._indexes(item):
            if not (self.bit_array[idx // 8] >> (idx % 8)) & 1:
                return False
        return True


class BloomSignatureMatcher:
    """
    Uses the Bloom filter as a real pre-filter over candidate substrings of
    the input packet: for every signature length present in the registered
    signature set, every window of that length in `text` is queried against
    the Bloom filter. A window is only confirmed as a detection if it is
    also an exact registered signature; a window the filter reports as
    "possibly present" that is *not* an actual signature is counted as a
    Bloom false positive (tracked in `fp_windows` / `tested_windows` for
    reporting the empirical false-positive rate).
    """

    def __init__(self, signatures, size=80000, hash_count=7, hash_fn="crc32"):
        self.signatures = list(signatures)
        self.signature_set = set(self.signatures)
        self.lengths = sorted(set(len(s) for s in self.signatures if s))
        self.bloom = BloomFilter(size=size, hash_count=hash_count, hash_fn=hash_fn)
        for sig in self.signatures:
            self.bloom.add(sig)
        self.tested_windows = 0      # windows the filter reported as present
        self.fp_windows = 0          # ... of which were NOT real signatures
        self.queries = 0             # all windows queried against the filter
        self.negative_queries = 0    # queried windows that are NOT signatures

    def match(self, text):
        detected = False
        n = len(text)
        for m in self.lengths:
            if m == 0 or m > n:
                continue
            for i in range(n - m + 1):
                window = text[i:i + m]
                self.queries += 1
                is_sig = window in self.signature_set
                if not is_sig:
                    self.negative_queries += 1
                if window in self.bloom:
                    self.tested_windows += 1
                    if is_sig:
                        detected = True
                    else:
                        self.fp_windows += 1
        return detected

    def memory_bits(self):
        return self.bloom.size
