#!/usr/bin/env python3
"""Finite checks for transfer and integral determinants of Tate twists.

All arithmetic uses Python integers, rational numbers or pairs representing
Eisenstein integers. No input files, external packages or network are needed.
The infinite logarithm and class field arguments are proved in the paper.
"""
from collections import Counter
from fractions import Fraction
from itertools import product, permutations
from math import gcd

if not __debug__:
    raise RuntimeError("Run without -O. Assertions are the certificates.")


def prod(xs, mul, identity):
    for x in xs:
        identity = mul(identity, x)
    return identity


class Group:
    """Tables for small finite groups, with identity numbered 0."""

    def __init__(self, elts, law):
        self.elts = tuple(elts)
        self.idx = {x: i for i, x in enumerate(elts)}
        self.G = frozenset(range(len(elts)))
        self.one = frozenset([0])
        self.tab = [[self.idx[law(x, y)] for y in elts] for x in elts]
        self.inv = [r.index(0) for r in self.tab]
        t = self.tab
        assert all(t[0][i] == t[i][0] == i and t[self.inv[i]][i] == 0
                   and frozenset(t[i]) == self.G for i in self.G)
        assert all(t[t[i][j]][k] == t[i][t[j][k]]
                   for i in self.G for j in self.G for k in self.G)
        self.conj = [[t[t[a][x]][self.inv[a]] for x in self.G]
                     for a in self.G]
        self.powers = [self.gen([x]) for x in self.G]

    def gen(self, gens, base=None):
        out = set(self.one if base is None else base)
        gens = set(gens) | out
        pending = list(out)
        while pending:
            a = pending.pop()
            for b in gens:
                x = self.tab[a][b]
                if x not in out:
                    out.add(x)
                    pending.append(x)
        return frozenset(out)

    def subgroups(self):
        found = {self.one}
        queue = [self.one]
        while queue:
            H = queue.pop()
            for x in self.G - H:
                L = self.gen([x], H)
                if L not in found:
                    found.add(L)
                    queue.append(L)
        return sorted(found, key=lambda H: (len(H), tuple(sorted(H))))

    def derived(self, H):
        return self.gen(self.tab[self.conj[i][j]][self.inv[j]]
                        for i in H for j in H)

    def normalizer(self, H):
        return frozenset(x for x in self.G
                         if all(self.conj[x][h] in H for h in H))

    def cosets(self, G, H):
        left = set(G)
        rep = {}
        while left:
            x = min(left)
            for y in H:
                xy = self.tab[x][y]
                rep[xy] = x
                left.remove(xy)
        return rep

    def power(self, a, n):
        return prod([a]*n, lambda x, y: self.tab[x][y], 0)


def unitriangular(p, longer=False):
    # In the second model x has order p^2, y and z have order p.
    m = p*p if longer else p
    return Group(list(product(range(m), range(p), range(p))),
                 lambda a, b: ((a[0]+b[0]) % m, (a[1]+b[1]) % p,
                               (a[2]+b[2]+a[0]*b[1]) % p))


def subgroup_checks(P, p):
    # Every H, every order-p subgroup of its normalizer quotient, every
    # transfer value, checked by the coset formula rather than by powering.
    G, t, inv = P.G, P.tab, P.inv
    powers = P.gen(P.power(g, p) for g in G)
    derived = P.derived(G)
    assert powers & derived == P.one
    assert all(P.conj[x][y] == y for x in G for y in powers)
    sub = P.subgroups()
    order_p_sections = 0
    for H in sub:
        Hp = P.derived(H)
        N = P.normalizer(H)
        if H != G:
            assert H < N
        q = P.cosets(H, Hp)
        K = {q[h] for h in H & powers}
        for D in sub:
            if not (H < D <= N and len(D) == p * len(H)):
                continue
            order_p_sections += 1
            reps = P.cosets(D, H)
            tr = {}
            for d in D:
                a = 0
                for s in sorted(set(reps.values())):
                    ds = t[d][s]
                    k = t[inv[reps[ds]]][ds]
                    assert k in H
                    a = t[a][k]
                tr[d] = q[a]
                assert tr[d] in K
                if d not in H:
                    assert tr[d] == q[P.power(d, p)]
            assert all(tr[t[x][y]] == q[t[tr[x]][tr[y]]]
                       for x in D for y in D)
        for g in H - powers:
            if P.powers[g] == H:
                assert N == frozenset(a for a in G if P.conj[a][g] == g)
    # Check only the consequence of (6) over F_p. In the quotient by
    # logarithms, impose E_g = E_(g^p) and E_g = 0 when gc is conjugate
    # to g. Propagate these relations, without computing series terms.
    central_cases = 0
    for c in derived - {0}:
        if len(P.powers[c]) != p or any(P.conj[a][c] != c for a in G):
            continue
        killed = {g for g in G if t[g][c] in {P.conj[a][g] for a in G}}
        if not killed:
            continue
        central_cases += 1
        edges = [(g, P.power(g, p)) for g in G]
        while True:
            extra = {v for x, y in edges if x in killed or y in killed
                     for v in (x, y)}
            if extra <= killed:
                break
            killed |= extra
        assert killed == G
    assert central_cases == p - 1
    expected = {27: (1, 19, 33), 81: (3, 41, 103), 125: (1, 39, 73)}
    power_order, subgroup_count, pair_count = expected[len(G)]
    assert len(derived) == p and len(powers) == power_order
    assert len(sub) == subgroup_count and order_p_sections == pair_count
    print("p-group", len(G), "power subgroup", len(powers), "subgroups",
          len(sub), "index-p transfers", order_p_sections,
          "central elements tested", central_cases)
    return sub


# Exact ring Z[z]/(1+z+z^2), z of order three. Scalars use (a,0).
Z = (0, 0)
I = (1, 0)
z = (0, 1)
pi = (-1, 1)
roots = (I, z, (-1, -1))


def add(a, b):
    return (a[0]+b[0], a[1]+b[1])


def sub(a, b):
    return (a[0]-b[0], a[1]-b[1])


def scale(a, n):
    return (n*a[0], n*a[1])


def times(a, b):
    x, y = a
    u, v = b
    return (x*u-y*v, x*v+y*u-y*v)


def bar(a):
    return (a[0]-a[1], -a[1])


def power(a, n):
    return prod([a]*n, times, I)


def total(items):
    x = y = 0
    for a, b in items:
        x += a
        y += b
    return (x, y)


def dot(x, y):
    return total(times(a, bar(b)) for a, b in zip(x, y))


def det3(M):
    return total(scale(prod((M[i][s[i]] for i in range(3)), times, I),
                       (-1)**sum(s[i] > s[j] for i in range(3) for j in range(i+1, 3)))
                 for s in permutations(range(3)))


def mm(A, B):
    return [[total(times(A[i][k], B[k][j]) for k in range(3))
             for j in range(3)] for i in range(3)]


def mplus(A, B):
    return [[add(x, y) for x, y in zip(a, b)] for a, b in zip(A, B)]


def mscale(A, c):
    return [[times(c, x) for x in a] for a in A]


def det_Z(A):
    # Bareiss, including the exact division check at every step.
    M = [list(r) for r in A]
    n = len(M)
    d = s = 1
    for k in range(n-1):
        row = next(i for i in range(k, n) if M[i][k])
        if row != k:
            M[k], M[row] = M[row], M[k]
            s = -s
        v = M[k][k]
        for i in range(k+1, n):
            for j in range(k+1, n):
                q, r = divmod(M[i][j]*v - M[i][k]*M[k][j], d)
                assert not r
                M[i][j] = q
        d = v
    return s*M[-1][-1]


def heisenberg_reps(P):
    # rho(a,b,c) f(t) = z^(c+bt) f(t+a).
    mats = [[[(roots[(c+b*t) % 3] if j == (t+a) % 3 else Z)
              for j in range(3)] for t in range(3)] for a, b, c in P.elts]
    assert all(mm(mats[g], mats[h]) == mats[P.tab[g][h]]
               for g in P.G for h in P.G)
    assert all(det3(m) == I for m in mats)
    chars = [[roots[(i*a+j*b) % 3] for a, b, c in P.elts]
             for i, j in product(range(3), repeat=2)]
    for f in chars:
        assert all(f[P.tab[g][h]] == times(f[g], f[h]) for g in P.G for h in P.G)
    tr = [total(m[i][i] for i in range(3)) for m in mats]
    chars.extend([tr, [bar(x) for x in tr]])
    assert all(dot(a, b) == ((27, 0) if i == j else Z)
               for i, a in enumerate(chars) for j, b in enumerate(chars))
    assert sum(f[0][0]**2 for f in chars) == 27
    assert all(tr[k] == (scale(roots[c], 3) if a == b == 0 else Z)
               for k, (a, b, c) in enumerate(P.elts))
    assert len({frozenset(P.conj[a][g] for a in P.G) for g in P.G}) == len(chars)
    # Explicit rational algebra map with bases (1,z) on all nontrivial fields.
    reps = [1, 3, 4, 5]
    assert sorted(reps + [next(i for i in range(9) if chars[i] ==
                  [bar(x) for x in chars[j]]) for j in reps]) == list(range(1, 9))
    basis = []
    for g in range(27):
        out = [1]
        for i in reps:
            out.extend(chars[i][g])
        for r in mats[g]:
            for x in r:
                out.extend(x)
        assert len(out) == 27
        basis.append(out)
    index = abs(det_Z(basis))
    assert index > 0
    d = 0
    while index % 3 == 0:
        d += 1
        index //= 3
    assert index == 1 and d == 25
    print("U3(F3) exact algebra map: rank 27, absolute determinant 3^%d" % d)
    return mats, chars


def linear_characters(P, H):
    # Extend partial homomorphisms one elementary coset generator at a time.
    # Invalid maps for noncommuting generators are filtered by the full table.
    t = P.tab
    maps = [{0: 0}]
    while len(maps[0]) < len(H):
        x = min(H - set(maps[0]))
        out = []
        for f in maps:
            for e in range(3):
                a = dict(f)
                for h in f:
                    a[t[x][h]] = (e+f[h]) % 3
                    a[t[x][t[x][h]]] = (2*e+f[h]) % 3
                if all(t[i][j] in a and a[t[i][j]] == (a[i]+a[j]) % 3
                       for i in a for j in a):
                    out.append(a)
        maps = out
    assert len(maps)*len(P.derived(H)) == len(H)
    return [{g: roots[f[g]] for g in H} for f in maps]


def induction_data(P, subgroups, chars):
    # Check each row both by reciprocity and by the induction formula on P.
    all_data = {}
    for H in subgroups:
        q = P.cosets(H, P.derived(H))
        B = sorted(set(q.values()))
        lam = linear_characters(P, H)
        assert all(total(times(f[g], bar(f[h])) for f in lam) ==
                   ((len(B), 0) if g == h else Z) for g in B for h in B)
        mult = []
        for f in lam:
            row = []
            for chi in chars:
                a, b = dot([chi[h] for h in H], [f[h] for h in H])
                assert b == 0 and a >= 0 and a % len(H) == 0
                row.append(a//len(H))
            for g in P.G:
                direct = total(f[P.conj[x][g]] for x in P.G if P.conj[x][g] in H)
                implied = total(scale(chi[g], n*len(H)) for n, chi in zip(row, chars))
                assert direct == implied
            mult.append(row)
        N = P.normalizer(H)
        fixed = [b for b in B if all(q[P.conj[a][b]] == b for a in N)]
        all_data[H] = (B, lam, mult, fixed)
    # All columns of the logarithmic transform (8), with denominators cleared.
    for g in P.G:
        H = P.powers[g]
        B, lam, mult, _ = all_data[H]
        centralizer = sum(row[g] == g for row in P.conj)
        for i, chi in enumerate(chars):
            val = total(scale(bar(f[g]), r[i]) for f, r in zip(lam, mult))
            assert scale(val, centralizer) == scale(chi[P.inv[g]],
                                                    len(B)*(centralizer//len(B)))
    rows = sum(len(v[1]) for v in all_data.values())
    assert rows == 85 and len(chars)*len(P.G) == 297
    print("U3(F3) induction rows checked", rows,
          "log matrix entries", len(chars)*len(P.G))
    return all_data


def mod_ipi(a, m):
    # mod m*(z-1) in Z_3[z], m a power of 3; coordinates in basis 1,z.
    # m*pi has index 3*m^2. In basis 1,pi use mod 3m, m respectively.
    b = a[1] % m
    return ((a[0]+a[1]) % (3*m)-b, b)


def mul_closure(generators, m):
    S = {I}
    pending = [I]
    while pending:
        a = pending.pop()
        for b in generators:
            c = mod_ipi(times(a, b), m)
            if c not in S:
                S.add(c)
                pending.append(c)
    return S


def all_obstruction_classes(P, data, mats):
    # No congruence is built into the computation of any u_H.
    # Work first modulo 9*pi, one 3-adic digit deeper than the proposed test.
    units = {mod_ipi((a, b), 9) for a, b in product(range(27), range(9))
             if (a+b) % 3}
    assert len(units) == 162
    deep = {a for a in units if mod_ipi(a, 3) == I}
    gen = [det3(mplus(mats[0], mscale(M, power(pi, j))))
           for M in mats for j in (1, 2)]
    assert all(mod_ipi(a, 3) == I for a in gen)
    assert mul_closure(gen, 9) == deep and len(deep) == 9
    assert det3(mplus(mats[0], mscale(mats[P.idx[1, 0, 0]], pi))) == add(I, power(pi, 3))
    assert mul_closure([add(I, power(pi, 3)), power((4, 0), 3)], 9) == deep
    cosets = {mod_ipi(t, 3) for t in units if mod_ipi(t, 1) == I}
    assert len(cosets) == 9
    assert cosets == {mod_ipi(scale(roots[i], 4**j), 3)
                      for i, j in product(range(3), repeat=2)}
    assert all(mod_ipi(power(a, 3), 3) == I for a in cosets)
    center = P.derived(P.G)
    counts = Counter()
    for a in sorted(units):
        # t is 1 on all linear representations. t(rho)=a, t(bar rho)=bar a.
        ab = cyc = fixed = True
        for H, (B, lam, mult, fix) in data.items():
            vals = [times(power(a, r[-2]), power(bar(a), r[-1])) for r in mult]
            assert (sum(vals[0]) % 3) != 0
            coeff = {}
            for b in B:
                v = total(times(bar(f[b]), y) for f, y in zip(lam, vals))
                assert v[1] == 0
                coeff[b] = Fraction(v[0], len(B))
            ab &= all(v.denominator == 1 for v in coeff.values())
            if H < P.G:
                fixed &= all(coeff[b] % 3 == 0 for b in fix if b != 0)
            for g in H - {0}:
                if P.powers[g] == H:
                    m = sum(r[g] == g for r in P.conj)//len(H)
                    cyc &= coeff[g] % m == 0
            if a == (4, 0) and H == center:
                assert coeff[P.idx[0, 0, 1]] == -21
            if a == z:
                # The hidden torsion example is a group element on every H.
                chosen = P.idx[0, 0, 1] if len(H) == 9 else 0
                assert coeff[chosen] == 1 and all(v == 0 for b, v in coeff.items()
                                                  if b != chosen)
        assert ab == (mod_ipi(a, 1) == I)
        assert (ab and cyc and fixed) == (a in deep)
        if a == z:
            assert ab and cyc and not fixed
        if a == (4, 0):
            assert ab and not cyc
        counts['ab'] += ab
        counts['cyc'] += ab and cyc
        counts['all'] += ab and cyc and fixed
    assert (counts['ab'], counts['cyc'], counts['all']) == (81, 27, 9)
    print("U3(F3) normalized units mod 9*pi", len(units), "abelian", counts['ab'],
          "with cyclic divisibility", counts['cyc'], "all tests", counts['all'])
    assert len({mod_ipi(a, 3) for a in deep}) == 1


def linear_lifts(P, mats, chars):
    # Every unit of F_3[P/P'] and its coefficient-section lift.
    # Directly check the inverse transform, the determinant of the lift,
    # and the determinant mod pi of its augmentation specialization.
    ids = [P.idx[a, b, 0] for a, b in product(range(3), repeat=2)]
    cols = [[chi[g] for g in ids] for chi in chars[:9]]
    assert all(dot(a, b) == ((9, 0) if i == j else Z)
               for i, a in enumerate(cols) for j, b in enumerate(cols))
    count = 0
    for vals in product(range(3), repeat=9):
        aug = sum(vals) % 3
        if not aug:
            continue
        count += 1
        v = [total(scale(c, d) for c, d in zip(r, vals)) for r in cols]
        assert all(sum(x) % 3 == aug for x in v)
        assert all(total(times(bar(r[j]), a) for r, a in zip(cols, v)) ==
                   (9*vals[j], 0) for j in range(9))
        M = [[total(scale(mats[g][k][l], d) for g, d in zip(ids, vals))
              for l in range(3)] for k in range(3)]
        assert sum(det3(M)) % 3 == pow(aug, 3, 3)
    assert count == 2*3**8
    print("U3(F3) linear units over F_3 and lifts checked", count)

    # Delta=(z-1)Z_3[P]. For a fixed section of P/Z, these are all
    # coefficient representatives in 1+Delta modulo 1+Delta^2.
    # Check that the omitted second layer also has vanishing determinant
    # correction modulo 3*pi by trace, on a full group-ring basis.
    assert all(mod_ipi(times(power(pi, 2), total(M[j][j] for j in range(3))), 3) == Z
               for M in mats)
    first = 0
    for vals in product(range(3), repeat=9):
        M = [[total(scale(mats[g][k][l], d) for g, d in zip(ids, vals))
              for l in range(3)] for k in range(3)]
        assert mod_ipi(det3(mplus(mats[0], mscale(M, pi))), 3) == I
        first += 1
    assert first == 3**9
    print("U3(F3) normalized first-layer representatives checked", first)


def auxiliary_orbits():
    # Concrete finite module experiment. A is the regular F3[C3]-module,
    # and A/(sigma-1)^2 A = B. The fixed line in A dies in B.
    V = list(product(range(3), repeat=3))
    rot = lambda a: (a[2], a[0], a[1])
    project = lambda a: ((a[0]-a[2]) % 3, (a[1]-a[2]) % 3)
    fib = {}
    for a in V:
        fib.setdefault(project(a), set()).add(a)
    assert len(fib) == 9 and all(len(f) == 3 for f in fib.values())
    fixed = 0
    for b, f in fib.items():
        targets = {project(rot(a)) for a in f}
        assert len(targets) == 1
        if b in targets and b != (0, 0):
            fixed += 1
            for a in f:
                assert {a, rot(a), rot(rot(a))} == f
    assert fixed == 2 and all(project(a) == (0, 0) for a in V if a == rot(a))
    # A free C3^2 orbit over a cyclic quotient also tests index nine.
    Y = list(product(range(3), repeat=2))
    actions = {r: [( (i+r[0]) % 3, (j+r[1]) % 3) for i, j in Y] for r in Y}
    # Map the regular permutation module to F_3 by augmentation. Enumerate
    # all 3^9 vectors. Every nonzero fiber is a union of size-nine orbits.
    indices = [[Y.index(x) for x in a] for a in actions.values()]
    bag = set()
    for a in product(range(3), repeat=9):
        if sum(a) % 3 == 0 or a in bag:
            continue
        orbit = {tuple(a[i] for i in t) for t in indices}
        assert len(orbit) == 9 and not bag.intersection(orbit)
        bag.update(orbit)
    assert len(bag) == 2*3**8
    print("auxiliary module fibers checked 27 and 19683 elements")


def marks_test(n, p):
    # Compute the descending fixed-point argument over the rationals.
    G = Group(list(permutations(range(n))), lambda a, b: tuple(a[i] for i in b))
    all_sub = G.subgroups()

    def good(H):
        k = len(H)
        while k % p == 0:
            k //= p
        return any(len(G.powers[x]) == k and H <= G.normalizer(G.powers[x])
                   for x in H)

    reps, seen = [], set()
    for H in reversed(all_sub):
        if H in seen or not good(H):
            continue
        reps.append(H)
        seen.update(frozenset(r[x] for x in H) for r in G.conj)
    marks = [[Fraction(sum(all(r[x] in J for x in H) for r in G.conj), len(J))
              for J in reps] for H in reps]
    coeff = []
    for i, row in enumerate(marks):
        assert row[i] == len(G.normalizer(reps[i]))//len(reps[i])
        assert not any(row[i+1:])
        a = (1-sum(b*c for b, c in zip(row, coeff)))/row[i]
        assert a.denominator % p
        coeff.append(a)
    assert all(sum(a*v for a, v in zip(row, coeff)) == 1 for row in marks)
    for g in G.G:
        assert sum(a*Fraction(sum(r[g] in H for r in G.conj), len(H))
                   for a, H in zip(coeff, reps)) == 1
    print("permutation-character identity S%d, p=%d:" % (n, p), len(reps),
          "marks and", len(G.G), "element values")


def semilinear_test():
    # F27 = F3[t]/(t^3-t-1); scalar-case norm and semilinear trace.
    V = list(product(range(3), repeat=3))
    zero = V[0]
    one = (1, 0, 0)

    def mul(a, b):
        w = [0]*5
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                w[i+j] += x*y
        for k in (4, 3):
            w[k-3] += w[k]
            w[k-2] += w[k]
        return tuple(x % 3 for x in w[:3])

    def sigma(x):
        return mul(x, mul(x, x))

    def plus(a, b, c):
        return tuple((u+v+w) % 3 for u, v, w in zip(a, b, c))

    assert all(sigma(sigma(sigma(x))) == x for x in V)
    assert all(any(mul(a, b) == one for b in V) for a in V[1:])
    assert {mul(x, mul(sigma(x), sigma(sigma(x)))) for x in V[1:]} == {one, (2, 0, 0)}
    assert {plus(x, sigma(x), sigma(sigma(x))) for x in V} == {zero, one, (2, 0, 0)}

    def f(x):
        return (sigma(x[2]), sigma(x[0]), sigma(x[1]))
    triples = list(product(V, repeat=3))
    image = {tuple(plus(a, b, c) for a, b, c in zip(x, f(x), f(f(x)))) for x in triples}
    assert image == {x for x in triples if f(x) == x}
    print("unramified residue norm and semilinear trace checked", len(triples))


def inertia_quotients():
    # C91 acted on by C3 x C3 through (2 mod 7, 3 mod 13).
    # Test the kernel cut, including stabilizers acting nontrivially on N.
    Q = list(product(range(3), repeat=2))
    A = {(i, j): next(r for r in range(91) if r % 7 == pow(2, i, 7)
                       and r % 13 == pow(3, j, 13)) for i, j in Q}
    assert len(set(A.values())) == 9
    assert all((A[a]*A[b]) % 91 == A[(a[0]+b[0]) % 3, (a[1]+b[1]) % 3]
               for a in Q for b in Q)
    mixed = 0
    for k in range(91):
        n = 91//gcd(k, 91)
        N = {j for j in range(91) if k*j % 91 == 0}
        assert N == set(range(0, 91, n))
        stab = {a for a in Q if k*(A[a]-1) % 91 == 0}
        assert all((A[a]-1)*b % 91 in N for a in stab for b in range(91))
        if k and any((A[a]-1)*b % 91 != 0 for a in stab for b in N):
            mixed += 1
        orbit = {k*r % 91 for r in A.values()}
        assert len(orbit)*len(stab) == 9
        frob = [k]
        while 3*frob[-1] % 91 != k:
            frob.append(3*frob[-1] % 91)
        R = {a for a in Q if A[a]*k % 91 in frob}
        assert len(R) == len(stab)*len(orbit.intersection(frob))
        # Multiplicities in the semilinear norm are one per coset.
        exps = Counter(frob.index(A[a]*k % 91) for a in R)
        assert set(exps.values()) == {len(stab)}
        assert all((x+y) % len(frob) in exps for x in exps for y in exps)
        for l in range(91):
            # Character evaluation of e_N via its geometric series.
            assert (all(l*b % 91 == 0 for b in N)) == (l % len(N) == 0)
            if l in frob:
                assert l % len(N) == 0
    assert mixed == 18
    print("C91 inertia quotients checked 91 characters, nontrivial kernel actions", mixed)


def sl3_check():
    # Determinants by the six permutations. Sylow divisibility is checked
    # both by counting all matrices and by producing the subgroups.
    def mul(a, b):
        return tuple(sum(a[3*i+k]*b[3*k+j] for k in range(3)) % 3
                     for i in range(3) for j in range(3))

    def det(a):
        return ((a[0]*a[4]*a[8]+a[1]*a[5]*a[6]+a[2]*a[3]*a[7])
                -(a[0]*a[5]*a[7]+a[1]*a[3]*a[8]+a[2]*a[4]*a[6])) % 3
    E = (1,0,0,0,1,0,0,0,1)
    G = {a for a in product(range(3), repeat=9) if det(a) == 1}
    assert len(G) == 5616 == (2**4)*(3**3)*13
    P = {(1,a,c,0,1,b,0,0,1) for a,b,c in product(range(3), repeat=3)}
    assert len(P) == 27 and P <= G
    assert all(mul(x, y) in P for x in P for y in P)
    assert all(mul(x, mul(x, x)) == E for x in P)
    assert any(mul(a, b) != mul(b, a) for a in P for b in P)
    # Companion action of t in F27.
    T = (0,0,1,1,0,1,0,1,0)
    cyc = {E}
    a = T
    while a not in cyc:
        cyc.add(a)
        a = mul(a, T)
    assert a == E and len(cyc) == 13 and cyc <= G
    print("SL3(F3) exhaustive determinant count", len(G), "odd Sylows 27 and 13")


def main():
    P = unitriangular(3)
    subgroups = subgroup_checks(P, 3)
    mats, chars = heisenberg_reps(P)
    data = induction_data(P, subgroups, chars)
    all_obstruction_classes(P, data, mats)
    linear_lifts(P, mats, chars)
    subgroup_checks(unitriangular(5), 5)
    subgroup_checks(unitriangular(3, True), 3)
    auxiliary_orbits()
    marks_test(3, 3)
    marks_test(4, 3)
    semilinear_test()
    inertia_quotients()
    sl3_check()
    print("PASS")


if __name__ == "__main__":
    main()
