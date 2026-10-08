# ids/ids_core.py

from matchers.kmp import KMPMatcher
from matchers.rabin_karp import RabinKarpMatcher
from matchers.aho_corasick import AhoCorasick
from matchers.bloom_filter import BloomSignatureMatcher


class IDS:
    def __init__(self, signatures):
        self.signatures = signatures
        self.kmp_engines = {sig: KMPMatcher(sig) for sig in signatures}
        self.rk_engines = {sig: RabinKarpMatcher(sig) for sig in signatures}
        self.ac_engine = AhoCorasick(signatures)
        self.bloom_engine = BloomSignatureMatcher(signatures)

    def detect(self, packet):
        # Bloom → AC → KMP → RK

        if self.bloom_engine.match(packet):
            if self.ac_engine.search(packet):
                return True

            for sig, kmp in self.kmp_engines.items():
                if kmp.search(packet):
                    return True

            for sig, rk in self.rk_engines.items():
                if rk.search(packet):
                    return True

        return False

    def run(self, packets):
        results = []
        for packet in packets:
            detected = self.detect(packet)
            results.append((packet, detected))
        return results
