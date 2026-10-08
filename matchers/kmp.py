# matchers/kmp.py

class KMPMatcher:
    def __init__(self, pattern):
        self.pattern = pattern
        self.lps = self.compute_lps(pattern)

    def compute_lps(self, pattern):
        lps = [0] * len(pattern)
        i = 0
        j = 1

        while j < len(pattern):
            if pattern[i] == pattern[j]:
                i += 1
                lps[j] = i
                j += 1
            else:
                if i != 0:
                    i = lps[i - 1]
                else:
                    lps[j] = 0
                    j += 1
        return lps

    def search(self, text):
        i = 0
        j = 0
        while i < len(text):
            if self.pattern[j] == text[i]:
                i += 1
                j += 1

            if j == len(self.pattern):
                return True

            elif i < len(text) and self.pattern[j] != text[i]:
                if j != 0:
                    j = self.lps[j - 1]
                else:
                    i += 1
        return False
