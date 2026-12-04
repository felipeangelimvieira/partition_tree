"""Brute-force checks for the hull principle behind pair (interaction) splits."""
import itertools
import numpy as np

rng = np.random.default_rng(0)


def nll(p, q): return p * np.log(p / q) if p > 0 and q > 0 else 0.0
def mise(p, q): return p * p / q if p > 0 and q > 0 else 0.0
def hell(p, q): return -2 * np.sqrt(p * q) if p > 0 and q > 0 else 0.0
def js(p, q):
    t = p + q
    a = p * np.log(2 * p / t) if p > 0 else 0.0
    b = q * np.log(2 * q / t) if q > 0 else 0.0
    return 0.5 * (a + b)
def skew(p, q, w=0.3):
    d = w * p + (1 - w) * q
    return p * np.log(p / d) if p > 0 and d > 0 else 0.0

OBJ = dict(nll=nll, mise=mise, hellinger=hell, js=js, skewkl=skew)


def gain(f, L, P):
    return f(*L) + f(P[0] - L[0], P[1] - L[1]) - f(*P)


def mass(atoms, S):
    return (sum(atoms[i][0] for i in S), sum(atoms[i][1] for i in S))


# --- 1. unrestricted subsets of product atoms: ratio sort is exact -------------
for f_name, f in OBJ.items():
    for _ in range(200):
        A = 8
        atoms = [(rng.gamma(0.7) * rng.integers(0, 2), rng.gamma(0.7) + 1e-3) for _ in range(A)]
        P = mass(atoms, range(A))
        brute = max(gain(f, mass(atoms, S), P)
                    for r in range(A + 1) for S in itertools.combinations(range(A), r))
        order = sorted(range(A), key=lambda i: atoms[i][0] / atoms[i][1])
        sort = max(gain(f, mass(atoms, order[:t]), P) for t in range(A + 1))
        assert abs(brute - sort) < 1e-9, (f_name, brute, sort)
print("1. cat x cat: ratio-sorted prefixes attain the subset optimum (5 objectives)")


# --- 2. cat x ord, per-category threshold: exact hull-merge sweep ---------------
def concave_chain(Q, M):
    idx = []
    for t in range(len(Q)):
        while len(idx) >= 2:
            a, b = idx[-2], idx[-1]
            if (M[b] - M[a]) * (Q[t] - Q[a]) <= (M[t] - M[a]) * (Q[b] - Q[a]):
                idx.pop()
            else:
                break
        idx.append(t)
    return idx


def sweep(cats, sign):
    """sign=+1: maximise M - lam Q (upper hull); sign=-1: minimise (lower hull)."""
    events, cur = [], []
    for c, (Q, M) in enumerate(cats):
        chain = concave_chain(Q, sign * M)
        cur.append(chain[0])
        for a, b in zip(chain, chain[1:]):
            dq = Q[b] - Q[a]
            slope = sign * (M[b] - M[a]) / dq if dq > 0 else np.inf
            events.append((-slope, c, b))  # larger slope fires first as lam falls
    events.sort()
    yield [0] * len(cats)
    for _, c, b in events:
        cur[c] = b
        yield list(cur)


for f_name, f in OBJ.items():
    for _ in range(100):
        cats = []
        for _c in range(3):
            n = 4
            m = rng.gamma(0.7, size=n) * rng.integers(0, 2, size=n)
            q = rng.gamma(0.7, size=n) + 1e-3
            cats.append((np.r_[0, np.cumsum(q)], np.r_[0, np.cumsum(m)]))
        P = (sum(M[-1] for Q, M in cats), sum(Q[-1] for Q, M in cats))

        def g(ts):
            return gain(f, (sum(cats[c][1][t] for c, t in enumerate(ts)),
                            sum(cats[c][0][t] for c, t in enumerate(ts))), P)

        brute = max(g(ts) for ts in itertools.product(range(5), repeat=3))
        fast = max(g(ts) for s in (1, -1) for ts in sweep(cats, s))
        assert abs(brute - fast) < 1e-9, (f_name, brute, fast)
print("2. cat x ord: per-category threshold hull sweep is exact")


# --- 3. ord x ord monotone staircase: DP oracle + hull walk is exact ------------
B = 4


def staircase_oracle(m, q, a, b):
    """argmax over lower-left staircases (column heights non-increasing) of
    sum a*m + b*q.  O(B^2)."""
    w = a * m + b * q
    pre = np.c_[np.zeros(B), np.cumsum(w, axis=1)]  # pre[c, h]
    f = pre[B - 1].copy(); arg = [None] * B
    for c in range(B - 2, -1, -1):
        best_prev = np.maximum.accumulate(f)
        where = [int(np.argmax(f[:h + 1])) for h in range(B + 1)]
        arg[c + 1] = where
        f = pre[c] + best_prev
    h = int(np.argmax(f)); hs = [h]
    for c in range(1, B):
        h = arg[c][h]; hs.append(h)
    return hs


def st_mass(m, q, hs):
    return (sum(m[c, :h].sum() for c, h in enumerate(hs)),
            sum(q[c, :h].sum() for c, h in enumerate(hs)))


def hull_walk(oracle, lo, hi, out):
    (m0, q0), (m1, q1) = lo, hi
    a, b = q1 - q0, -(m1 - m0)  # normal to lo->hi
    p = oracle(a, b)
    if a * p[0] + b * p[1] > a * m0 + b * q0 + 1e-12:
        out.append(p)
        hull_walk(oracle, lo, p, out)
        hull_walk(oracle, p, hi, out)


def all_staircases():
    for hs in itertools.product(range(B + 1), repeat=B):
        if all(hs[i] >= hs[i + 1] for i in range(B - 1)):
            yield hs


for f_name, f in OBJ.items():
    for _ in range(60):
        m = rng.gamma(0.7, size=(B, B)) * rng.integers(0, 2, size=(B, B))
        q = rng.gamma(0.7, size=(B, B)) + 1e-3
        P = (m.sum(), q.sum())
        best_brute = -np.inf
        best_fast = -np.inf
        for flip in (False, True):  # the two orientation classes
            mm, qq = (m[:, ::-1], q[:, ::-1]) if flip else (m, q)
            best_brute = max(best_brute, max(gain(f, st_mass(mm, qq, hs), P)
                                             for hs in all_staircases()))
            oracle = lambda a, b: st_mass(mm, qq, staircase_oracle(mm, qq, a, b))
            ends = [oracle(1.0, -1e-9 * k) for k in (1,)] + [oracle(-1.0, 1e-9)]
            verts = list(ends)
            hull_walk(oracle, ends[0], ends[1], verts)
            hull_walk(oracle, ends[1], ends[0], verts)
            best_fast = max(best_fast, max(gain(f, v, P) for v in verts))
        assert abs(best_brute - best_fast) < 1e-9, (f_name, best_brute, best_fast)
print("3. ord x ord: staircase DP oracle + hull walk is exact")


# --- 4. XOR: every marginal split has zero gain, the pair split is maximal ------
n = 4000
x1, x2 = rng.integers(0, 2, n), rng.integers(0, 2, n)
y = x1 ^ x2
# Cell A_Y = {y = 1}, reference p(y=1|x) = 1/2 everywhere
atoms = {(a, b): (float(((x1 == a) & (x2 == b) & (y == 1)).sum()),
                  0.5 * float(((x1 == a) & (x2 == b)).sum())) for a in (0, 1) for b in (0, 1)}
P = (sum(v[0] for v in atoms.values()), sum(v[1] for v in atoms.values()))
marg = [gain(nll, mass(atoms, [k for k in atoms if k[j] == 0]), P) for j in (0, 1)]
order = sorted(atoms, key=lambda k: atoms[k][0] / atoms[k][1])
pair = max(gain(nll, mass(atoms, order[:t]), P) for t in range(5))
print(f"4. XOR: marginal gain/N {marg[0] / n:.1e}, {marg[1] / n:.1e}; pair gain/N = {pair / n:.4f} (ln 2 / 2 = {np.log(2) / 2:.4f})")
assert max(abs(g) for g in marg) / n < 1e-3 and abs(pair / n - np.log(2) / 2) < 1e-2
