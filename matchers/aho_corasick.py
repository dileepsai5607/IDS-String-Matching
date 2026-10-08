# matchers/aho_corasick.py
#
# Aho-Corasick multi-pattern matcher.
#
# The trie is stored as one dict of children per state, and failure links are
# computed by a single breadth-first pass, so construction is linear in the total
# signature length. (An earlier version stored all edges in one (state, char)-keyed
# dict and rescanned every edge for every dequeued state, which made construction
# quadratic in the number of states and impractical beyond a few hundred signatures.)
from collections import deque


class AhoCorasick:
    def __init__(self, patterns):
        self.goto = [{}]      # goto[state][char] -> next state
        self.fail = [0]
        self.out = [False]    # True if some pattern ends at (or via failure links reaches) this state
        for p in patterns:
            self._add(p)
        self._build_fail_links()

    def _add(self, pattern):
        s = 0
        for ch in pattern:
            nxt = self.goto[s].get(ch)
            if nxt is None:
                nxt = len(self.goto)
                self.goto[s][ch] = nxt
                self.goto.append({})
                self.fail.append(0)
                self.out.append(False)
            s = nxt
        self.out[s] = True

    def _build_fail_links(self):
        q = deque()
        for nxt in self.goto[0].values():
            self.fail[nxt] = 0
            q.append(nxt)
        while q:
            s = q.popleft()
            for ch, nxt in self.goto[s].items():
                q.append(nxt)
                f = self.fail[s]
                while f and ch not in self.goto[f]:
                    f = self.fail[f]
                self.fail[nxt] = self.goto[f].get(ch, 0) if self.goto[f].get(ch, 0) != nxt else 0
                self.out[nxt] = self.out[nxt] or self.out[self.fail[nxt]]

    @property
    def n_states(self):
        return len(self.goto)

    def search(self, text):
        """Return True if any registered pattern occurs in text."""
        goto, fail, out = self.goto, self.fail, self.out
        s = 0
        for ch in text:
            while s and ch not in goto[s]:
                s = fail[s]
            s = goto[s].get(ch, 0)
            if out[s]:
                return True
        return False

    def count_matches(self, text):
        """Scan the whole text (no early exit) and return the number of positions
        at which some registered pattern ends. Used for all-matches cost measurements."""
        goto, fail, out = self.goto, self.fail, self.out
        s = 0
        hits = 0
        for ch in text:
            while s and ch not in goto[s]:
                s = fail[s]
            s = goto[s].get(ch, 0)
            if out[s]:
                hits += 1
        return hits
