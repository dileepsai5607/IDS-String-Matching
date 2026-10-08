# matchers/rabin_karp.py

class RabinKarpMatcher:
    def __init__(self, pattern, base=256, mod=10**9 + 7):
        self.pattern = pattern
        self.base = base
        self.mod = mod
        self.pattern_hash = self.hash(pattern)
        self.m = len(pattern)

    def hash(self, s):
        h = 0
        for ch in s:
            h = (h * self.base + ord(ch)) % self.mod
        return h

    def search(self, text):
        n = len(text)
        if n < self.m:
            return False

        text_hash = self.hash(text[:self.m])
        high = pow(self.base, self.m - 1, self.mod)

        for i in range(n - self.m + 1):
            if text_hash == self.pattern_hash:
                if text[i:i+self.m] == self.pattern:
                    return True

            if i < n - self.m:
                text_hash = (text_hash - ord(text[i]) * high) % self.mod
                text_hash = (text_hash * self.base + ord(text[i+self.m])) % self.mod

        return False
