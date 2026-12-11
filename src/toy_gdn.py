"""Tiny gated delta rule layer and plain beam search (standard library only).

Toy illustration on synthetic data. Inspired by Yang et al., OneLA: Scaling
Linear-Attention Decoding to Large Beams in Generative Recommendation
(arXiv:2609.12399). The layer, its sizes and the scoring head are this toy's
own choices. The recurrence is the gated delta rule of Gated Delta Networks
(arXiv:2412.06464), one head, no normalization layers.

State convention: S is a d x d list of rows (rows index the value dimension).
One transition with key k, value v, gate alpha and write strength beta is
    S <- alpha * S (I - beta k k^T) + beta v k^T
and the readout for a query q is S q.
"""

import heapq
import math
import random

TAU = 3.0  # logit scale of the toy scoring head


def gauss_matrix(rng, rows, cols, scale):
    """Matrix of independent normal entries, as a list of rows."""
    return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]


def dot(a, b):
    """Inner product of two equal length lists."""
    return sum(x * y for x, y in zip(a, b))


def matvec(m, x):
    """Matrix (list of rows) times vector."""
    return [dot(row, x) for row in m]


def unit(x):
    """Scale a vector to unit length."""
    n = math.sqrt(dot(x, x)) or 1.0
    return [a / n for a in x]


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def step_state(S, k, v, alpha, beta):
    """One gated delta rule transition. Returns a new full d x d state."""
    sk = matvec(S, k)
    return [[alpha * (sij - beta * ski * kj) + beta * vi * kj
             for sij, kj in zip(row, k)]
            for row, ski, vi in zip(S, sk, v)]


class ToyLayer:
    """One recurrent head plus per level SID embeddings and output codebooks."""

    def __init__(self, d, levels, vocab, seed):
        rng = random.Random(seed)
        s = 1.0 / math.sqrt(d)
        self.d = d
        self.wq = gauss_matrix(rng, d, d, s)
        self.wk = gauss_matrix(rng, d, d, s)
        self.wv = gauss_matrix(rng, d, d, s)
        self.wa = [rng.gauss(0.0, s) for _ in range(d)]
        self.wb = [rng.gauss(0.0, s) for _ in range(d)]
        self.emb_in = [gauss_matrix(rng, vocab, d, 1.0) for _ in range(levels)]
        self.emb_out = [gauss_matrix(rng, vocab, d, 1.0) for _ in range(levels)]
        self._cache = {}

    def fields(self, x):
        """Transition fields (q, k, v, alpha, beta) for one input vector."""
        q = unit(matvec(self.wq, x))
        k = unit(matvec(self.wk, x))
        v = matvec(self.wv, x)
        alpha = sigmoid(3.5 + dot(self.wa, x))  # forget gate, mostly 0.9 to 0.99
        beta = sigmoid(dot(self.wb, x))         # write strength in (0, 1)
        return q, k, v, alpha, beta

    def token_fields(self, level, tok):
        """Cached fields for SID token tok at position level."""
        key = (level, tok)
        if key not in self._cache:
            self._cache[key] = self.fields(self.emb_in[level][tok])
        return self._cache[key]

    def log_probs(self, S, q, level):
        """Log softmax over the codebook at this level, scored from the readout S q."""
        o = unit(matvec(S, q))
        z = [TAU * dot(row, o) for row in self.emb_out[level]]
        m = max(z)
        lse = m + math.log(sum(math.exp(t - m) for t in z))
        return [t - lse for t in z]


def prefill(layer, length, seed):
    """Run a synthetic prompt of random input vectors through the recurrence.

    Returns the post prompt state S0 and the query of the last prompt token.
    """
    rng = random.Random(seed)
    d = layer.d
    S = [[0.0] * d for _ in range(d)]
    q = None
    for _ in range(length):
        x = [rng.gauss(0.0, 1.0) for _ in range(d)]
        q, k, v, a, b = layer.fields(x)
        S = step_state(S, k, v, a, b)
    return S, q


def count_live(parent_of, leaves):
    """Number of distinct transition records on the paths of the live beams."""
    seen = set()
    for n in leaves:
        while n >= 0 and n not in seen:
            seen.add(n)
            n = parent_of[n]
    return len(seen)


def beam_search(layer, S0, q0, width, levels):
    """Plain large-beam decode in which every beam owns a full recurrent state.

    At each SID level all beams are scored, the global top `width` candidates
    survive, and each survivor gets its parent's state advanced by one
    transition. The final SID token is never fed back, so there are
    levels - 1 transitions. Returned statistics, one entry per step:
      children, parents      : survivors and distinct parents at each selection
      live_states            : beams holding a state after each transition
      live_nodes             : distinct transition records on live beam paths
      paths                  : final token paths, best first
    """
    beams = [{"score": 0.0, "S": S0, "q": q0, "node": -1, "path": ()}]
    parent_of = []  # record id to parent record id (-1 means the shared prompt state)
    st = {"children": [], "parents": [], "live_states": [], "live_nodes": []}
    for level in range(levels):
        cands = []
        for bi, b in enumerate(beams):
            for tok, lp in enumerate(layer.log_probs(b["S"], b["q"], level)):
                cands.append((b["score"] + lp, bi, tok))
        chosen = heapq.nlargest(width, cands)
        st["children"].append(len(chosen))
        st["parents"].append(len({bi for _, bi, _ in chosen}))
        last = level == levels - 1
        new = []
        for score, bi, tok in chosen:
            p = beams[bi]
            child = {"score": score, "path": p["path"] + (tok,)}
            if not last:
                q, k, v, a, b = layer.token_fields(level, tok)
                child["S"] = step_state(p["S"], k, v, a, b)
                child["q"] = q
                child["node"] = len(parent_of)
                parent_of.append(p["node"])
            new.append(child)
        beams = new
        if not last:
            st["live_states"].append(len(beams))
            st["live_nodes"].append(count_live(parent_of, [b["node"] for b in beams]))
    st["paths"] = [b["path"] for b in beams]
    return st


def replay(layer, S0, tokens):
    """Full state and cumulative gate product after each fed token of one beam."""
    out = []
    S = S0
    g = 1.0
    for level, tok in enumerate(tokens):
        q, k, v, a, b = layer.token_fields(level, tok)
        S = step_state(S, k, v, a, b)
        g *= a
        out.append((S, g))
    return out


def singular_values(A, sweeps=12):
    """Singular values of a small dense matrix by one sided Jacobi rotations."""
    cols = [list(col) for col in zip(*A)]
    n = len(cols)
    for _ in range(sweeps):
        worst = 0.0
        for p in range(n - 1):
            for r in range(p + 1, n):
                up, ur = cols[p], cols[r]
                a = dot(up, up)
                b = dot(ur, ur)
                g = dot(up, ur)
                if a == 0.0 or b == 0.0 or abs(g) <= 1e-15 * math.sqrt(a * b):
                    continue
                worst = max(worst, abs(g) / math.sqrt(a * b))
                zeta = (b - a) / (2.0 * g)
                t = math.copysign(1.0, zeta) / (abs(zeta) + math.sqrt(1.0 + zeta * zeta))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = c * t
                cols[p] = [c * x - s * y for x, y in zip(up, ur)]
                cols[r] = [s * x + c * y for x, y in zip(up, ur)]
        if worst < 1e-13:
            break
    return sorted((math.sqrt(dot(col, col)) for col in cols), reverse=True)
