"""
cubism_math — exact mathematics of ModForm supports in the hypercube Q_R,
implemented on the human proteoform catalogue (proteoforms.csv).

Layers
  1. Catalogue -> supports   one support per ISOFORM (own coordinate frame)
  2. Exact invariants        every quantity is a function of S alone
  3. Theorem checks          identities/implications that must hold for every S
  4. Statistical layer       margin-preserving null (the only randomised part)
  5. Selection rules         examples chosen as extremes of stated invariants
  6. Provenance              PFR identifiers and Star ratings behind each structure

States are bitmasks over an ordered list of coordinates (bit i = coordinate i).
"""
from math import comb, factorial
from itertools import combinations
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Catalogue -> supports
# ---------------------------------------------------------------------------

def parse_ptms(s):
    """'RESID:55@3|RESID:76@8' -> [(3, '55'), (8, '76')]; non-RESID tokens are skipped."""
    if pd.isna(s) or not str(s).strip():
        return []
    out = []
    for tok in str(s).split("|"):
        tok = tok.strip()
        if tok.startswith("RESID:") and "@" in tok:
            code, pos = tok[6:].split("@", 1)
            try:
                out.append((int(pos), code))
            except ValueError:
                pass
    return out


def load_catalogue(csv_path, exclude_nterm=True):
    """
    One row per catalogue entry with its state in its ISOFORM coordinate frame.

    PTM positions are offsets into the proteoform sequence; adding 'Start' maps
    them onto the isoform sequence. Supports are keyed by 'Isoform Accession',
    so isoforms with different sequences (e.g. N-terminal extensions) never share
    a coordinate frame. exclude_nterm drops isoform coordinates 0 and 1
    (initiator Met / N-terminal processing).
    """
    df = pd.read_csv(csv_path)
    rows = []
    for _, r in df.iterrows():
        iso, seq = r["Isoform Accession"], r["Isoform Sequence"]
        if pd.isna(iso) or pd.isna(seq):
            continue
        off = int(r["Start"]) if pd.notna(r["Start"]) else 0
        mods = [(p + off, c) for p, c in parse_ptms(r["PTMs"]) if 0 <= p + off < len(seq)]
        if exclude_nterm:
            mods = [(p, c) for p, c in mods if p > 1]
        rows.append(dict(isoform=iso, entry=r["Entry Accession"], desc=str(r["Entry Description"]),
                         seq=seq, PFR=r["PFR"], Star=r["Star"],
                         state=tuple(sorted({p for p, _ in mods})), mods=tuple(sorted(mods))))
    return pd.DataFrame(rows)


def residue_agreement(cat):
    """For each RESID code, fraction of uses on its most common residue (frame check)."""
    by = defaultdict(Counter)
    for _, r in cat.iterrows():
        for p, c in r["mods"]:
            by[c][r["seq"][p]] += 1
    tot = sum(sum(v.values()) for v in by.values())
    agree = sum(max(v.values()) for v in by.values())
    table = pd.DataFrame([(c, v.most_common(1)[0][0], sum(v.values()), max(v.values()) / sum(v.values()))
                          for c, v in by.items()], columns=["RESID", "residue", "n", "agreement"])
    return agree / tot, table.sort_values("n", ascending=False)


def site_label(seq, desc, c):
    """Histones: mature numbering (Met removed); otherwise UniProt numbering."""
    return f"{seq[c]}{c if 'Histone' in desc else c + 1}"


def build_supports(cat, min_states=3):
    """dict isoform -> dict(masks, coords, labels, desc, entry, rows) for supports with >= min_states states."""
    out = {}
    for iso, g in cat.groupby("isoform"):
        states = list(dict.fromkeys(g["state"]))
        if len(states) < min_states:
            continue
        coords = sorted({c for s in states for c in s})
        if len(coords) < 2:
            continue
        idx = {c: i for i, c in enumerate(coords)}
        masks = sorted({sum(1 << idx[c] for c in s) for s in states})
        seq, desc = g["seq"].iloc[0], g["desc"].iloc[0]
        out[iso] = dict(masks=masks, coords=coords, labels=[site_label(seq, desc, c) for c in coords],
                        desc=desc, entry=g["entry"].iloc[0], rows=g)
    return out


def state_name(x, labels):
    return "∅" if x == 0 else "{" + ",".join(labels[i] for i in range(len(labels)) if x >> i & 1) + "}"


# ---------------------------------------------------------------------------
# 2. Exact invariants
# ---------------------------------------------------------------------------

pc = lambda x: bin(x).count("1")


def grade_counts(S):
    g = Counter(pc(x) for x in S)
    return [g.get(k, 0) for k in range(max(g) + 1)]


def faces(S, n):
    """All complete faces in S: dict m -> list of (base x, free-direction mask T)."""
    Sset = set(S)
    F = {0: [(x, 0) for x in sorted(Sset)]}
    cur, m = set(F[0]), 0
    while cur:
        nxt = set()
        for x, T in cur:
            for j in range(T.bit_length(), n):
                b = 1 << j
                if not x & b and (x | b, T) in cur:
                    nxt.add((x, T | b))
        m += 1
        if nxt:
            F[m] = sorted(nxt)
        cur = nxt
    return F


def cube_polynomial(S, n):
    """[c_0, c_1, ...]: number of complete m-faces contained in S."""
    F = faces(S, n)
    return [len(F[m]) for m in sorted(F)]


def face_bound(S):
    """Coefficients of P_S(1+t): [t^m] = sum_k p_k C(k, m) (m-faces whose top vertex lies in S)."""
    p = grade_counts(S)
    return [sum(p[k] * comb(k, m) for k in range(len(p))) for m in range(len(p))]


def down_closure(S):
    """↓S: union of the intervals [0, x], x in S."""
    out = set()
    for x in set(S):
        y = x
        while True:
            out.add(y)
            if y == 0:
                break
            y = (y - 1) & x
    return out


def daisy_core(S):
    """D(S) = {x in S : [0, x] ⊆ S} (the down-closed core; D(S) ⊆ S ⊆ ↓S)."""
    Sset = set(S)
    return {x for x in Sset if down_closure([x]) <= Sset}


def _gf2_rank(rows):
    piv, r = {}, 0
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v; r += 1; break
    return r


def betti(S, n):
    """Betti numbers of the cubical complex K(S) over GF(2), Euler characteristic, face counts."""
    F = faces(S, n)
    top = max(F)
    idx = {m: {f: i for i, f in enumerate(F[m])} for m in F}
    rk = {}
    for m in range(1, top + 1):
        rows = []
        for x, T in F[m]:
            v, t = 0, T
            while t:
                b = t & -t; t ^= b; Tm = T ^ b
                v |= 1 << idx[m - 1][(x, Tm)]
                v |= 1 << idx[m - 1][(x | b, Tm)]
            rows.append(v)
        rk[m] = _gf2_rank(rows)
    c = [len(F[m]) for m in range(top + 1)]
    b = [c[m] - rk.get(m, 0) - rk.get(m + 1, 0) for m in range(top + 1)]
    chi = sum((-1) ** m * c[m] for m in range(top + 1))
    return b, chi, c


def _proj(S, block):
    m = sum(1 << i for i in block)
    return {x & m for x in S}


def factorise(S, n, max_block=16):
    """
    Finest Cartesian factorisation of S over site blocks: S = S_A x S_B iff |S| = |π_A S||π_B S|.
    Returns (blocks, factor_sizes, exhaustive) — exhaustive=False if a block was too large to split.
    """
    S = set(S)
    out, stack, exhaustive = [], [list(range(n))], True
    while stack:
        b = stack.pop()
        if len(b) < 2:
            out.append(b); continue
        if len(b) > max_block:
            out.append(b); exhaustive = False; continue
        SB, found = _proj(S, b), None
        for r in range(len(b) - 1):
            for comb_ in combinations(b[1:], r):
                A = [b[0], *comb_]; B = [i for i in b if i not in A]
                if len(_proj(SB, A)) * len(_proj(SB, B)) == len(SB):
                    found = (A, B); break
            if found:
                break
        if found:
            stack += list(found)
        else:
            out.append(b)
    # drop blocks of coordinates that never vary (constant over S)
    sizes = [len(_proj(S, b)) for b in out]
    keep = [(b, s) for b, s in zip(out, sizes) if s > 1]
    return [b for b, _ in keep], [s for _, s in keep], exhaustive


def distances(S, n):
    """Hamming matrix H, graph distance matrix D in G[S], adjacency A."""
    from scipy.sparse.csgraph import shortest_path
    X = np.array([[(x >> i) & 1 for i in range(n)] for x in S], dtype=np.int32)
    g = X.sum(1)
    H = g[:, None] + g[None, :] - 2 * (X @ X.T)
    A = (H == 1).astype(np.int8)
    D = shortest_path(A, unweighted=True, directed=False)
    return H, D, A, X


def invariants(S, n):
    """Every exact invariant of the support S ⊆ Q_n used in the paper."""
    from scipy.sparse.csgraph import connected_components
    S = sorted(set(S))
    N = len(S)
    H, D, A, X = distances(S, n)
    iu = np.triu_indices(N, 1)
    dS, dH = D[iu], H[iu]
    conn = np.isfinite(dS)
    ncomp, lab = connected_components(A, directed=False)
    always = X.all(0); varying = X.any(0) & ~always
    hull_dim = int(varying.sum())
    cp = cube_polynomial(S, n)
    b, chi, _ = betti(S, n)
    blocks, sizes, exhaustive = factorise(S, n)
    down, core = down_closure(S), daisy_core(S)
    f = X.sum(0)
    return dict(
        N=N, R=n, grades=grade_counts(S), hull_dim=hull_dim,
        occupancy=N / 2 ** hull_dim,
        n_components=int(ncomp), giant_frac=np.bincount(lab).max() / N,
        edges=int(A.sum() // 2),
        isometric=bool(conn.all() and np.all(dS == dH)),
        geodesic_pair_frac=float(np.mean(conn & (dS == dH))) if len(dS) else np.nan,
        mean_tau=float(np.mean(dS[conn] / dH[conn])) if conn.any() else np.nan,
        convex=(N == 2 ** hull_dim),                       # convex sets of Q_n are exactly its faces
        downward_closed=(len(down) == N),
        daisy_core=len(core), down_closure=len(down),
        cube_poly=cp, face_bound=face_bound(S), top_face=len(cp) - 1,
        betti=b, chi=chi,
        factor_sizes=sizes, factor_blocks=blocks, factor_exhaustive=exhaustive,
        total_dist=int(H[iu].sum()), total_dist_margins=int(sum(fi * (N - fi) for fi in f)),
        min_dS_minus_dH=float(np.min(dS[conn] - dH[conn])) if conn.any() else 0.0,
    )


# ---------------------------------------------------------------------------
# 3. Theorem checks (each must be True for every support)
# ---------------------------------------------------------------------------

def theorem_checks(S, n, inv=None):
    inv = inv or invariants(S, n)
    fb = inv["face_bound"]
    cp = inv["cube_poly"] + [0] * (len(fb) - len(inv["cube_poly"]))
    b = inv["betti"]
    contractible = b[0] == 1 and all(v == 0 for v in b[1:])
    prod = 1
    for s in inv["factor_sizes"]:
        prod *= s
    return {
        "T1  total distance = Σ f_i(N−f_i)": inv["total_dist"] == inv["total_dist_margins"],
        "T2  d_S ≥ d_H for all connected pairs": inv["min_dS_minus_dH"] >= 0,
        "T3  Σ grade counts = N": sum(inv["grades"]) == inv["N"],
        "T4  c_m(S) ≤ [t^m] P_S(1+t) for all m": all(c <= f for c, f in zip(cp, fb)),
        "T5  equality in T4 ⇔ downward closed": (cp == fb) == inv["downward_closed"],
        "T6  χ = C_S(−1) = Σ(−1)^m β_m": inv["chi"] == sum((-1) ** m * c for m, c in enumerate(cp)) == sum((-1) ** m * v for m, v in enumerate(b)),
        "T7  convex ⇒ isometric ⇒ connected": (not inv["convex"] or inv["isometric"]) and (not inv["isometric"] or inv["n_components"] == 1),
        "T8  downward closed ⇒ isometric and contractible": not inv["downward_closed"] or (inv["isometric"] and contractible),
        "T9  D(S) ⊆ S ⊆ ↓S, with D(S)=S ⇔ ↓S=S ⇔ downward closed": inv["daisy_core"] <= inv["N"] <= inv["down_closure"] and ((inv["daisy_core"] == inv["N"]) == (inv["down_closure"] == inv["N"]) == inv["downward_closed"]),
        "T10 β_0 = number of components": b[0] == inv["n_components"],
        "T11 |S| = Π |π_block S| (factorisation)": (not inv["factor_exhaustive"]) or prod == inv["N"],
    }


# ---------------------------------------------------------------------------
# 4. Statistical layer: margin-preserving (curveball) null
# ---------------------------------------------------------------------------

def _curveball(rows, rng, n_trades):
    n = len(rows)
    present = {frozenset(r) for r in rows}
    for _ in range(n_trades):
        a, b = rng.choice(n, size=2, replace=False)
        A, B = rows[a] - rows[b], rows[b] - rows[a]
        if not A or not B:
            continue
        pool = list(A | B); rng.shuffle(pool)
        common = rows[a] & rows[b]
        na, nb = common | set(pool[:len(A)]), common | set(pool[len(A):])
        fa, fb, oa, ob = frozenset(na), frozenset(nb), frozenset(rows[a]), frozenset(rows[b])
        if fa == fb or (fa in present and fa not in (oa, ob)) or (fb in present and fb not in (oa, ob)):
            continue
        present -= {oa, ob}; present |= {fa, fb}
        rows[a], rows[b] = na, nb
    return rows


def null_squares(S, n, n_perm=200, seed=0):
    """Complete squares c_2 under supports with identical state grades and site frequencies."""
    rng = np.random.default_rng(seed)
    rows = [{i for i in range(n) if x >> i & 1} for x in sorted(set(S))]
    N = len(rows)
    rows = _curveball(rows, rng, 20 * N)
    vals = []
    for _ in range(n_perm):
        rows = _curveball(rows, rng, 5 * N)
        Sn = [sum(1 << i for i in r) for r in rows]
        cp = cube_polynomial(Sn, n)
        vals.append(cp[2] if len(cp) > 2 else 0)
    return np.array(vals)


# ---------------------------------------------------------------------------
# 5. Census and rule-based selection
# ---------------------------------------------------------------------------

def census(sup, verbose=True):
    """Exact invariants + theorem checks for every support. Returns (census DataFrame, checks DataFrame)."""
    recs, chks = [], []
    for k, (iso, d) in enumerate(sup.items()):
        inv = invariants(d["masks"], len(d["coords"]))
        th = theorem_checks(d["masks"], len(d["coords"]), inv)
        recs.append(dict(isoform=iso, entry=d["entry"], desc=d["desc"], sites=" ".join(d["labels"]),
                         **{k2: v for k2, v in inv.items() if k2 not in ("factor_blocks",)}))
        chks.append(dict(isoform=iso, **th))
        if verbose and (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(sup)} supports")
    return pd.DataFrame(recs), pd.DataFrame(chks)


def select_examples(cen, sup):
    """Examples defined as extremes of stated invariants (reproducible, not chosen by eye)."""
    sel = []
    top = cen["top_face"].max()
    for _, r in cen[cen.top_face >= 4].sort_values(["top_face", "N"], ascending=False).iterrows():
        sel.append(("largest complete face (c_m, max m)", r.isoform, f"c_{r.top_face} = {r.cube_poly[r.top_face]}"))
    nontriv = cen[(cen.factor_sizes.apply(len) > 1) & (cen.N > 2 ** cen.factor_sizes.apply(len))]
    for _, r in nontriv.iterrows():
        sel.append(("non-trivial Cartesian factorisation", r.isoform, "|S| = " + "×".join(map(str, r.factor_sizes))))
    groups = cen.groupby("sites")
    for sites, g in groups:
        if len(g) >= 3 and g.entry.nunique() >= 3:
            for _, r in g.iterrows():
                sel.append(("shared coordinate set across ≥3 proteins", r.isoform, sites))
    bmax = cen.betti.apply(lambda b: b[1] if len(b) > 1 else 0)
    for _, r in cen[bmax == bmax.max()].iterrows():
        sel.append(("largest β_1 (independent cycles)", r.isoform, f"β = {r.betti}"))
    for flag in ("isometric", "downward_closed"):
        sub = cen[cen[flag]]
        r = sub.sort_values("N", ascending=False).iloc[0]
        sel.append((f"largest {flag.replace('_', ' ')} support", r.isoform, f"N = {r.N}"))
    out = pd.DataFrame(sel, columns=["rule", "isoform", "value"])
    return out.merge(cen[["isoform", "desc", "N", "R"]], on="isoform")


# ---------------------------------------------------------------------------
# 6. Provenance
# ---------------------------------------------------------------------------

def provenance(sup, iso, states=None):
    """PFR identifiers and Star ratings for the catalogue rows behind a support (or a subset of its states)."""
    d = sup[iso]
    idx = {c: i for i, c in enumerate(d["coords"])}
    g = d["rows"].copy()
    g["mask"] = g["state"].apply(lambda s: sum(1 << idx[c] for c in s))
    if states is not None:
        g = g[g["mask"].isin(set(states))]
    g["state_name"] = g["mask"].apply(lambda x: state_name(x, d["labels"]))
    return g[["state_name", "PFR", "Star"]].sort_values("state_name")


def face_states(x, T):
    """All vertices of the face (base x, free directions T)."""
    bits = [1 << i for i in range(T.bit_length()) if T >> i & 1]
    return [x | sum(b for b, s in zip(bits, sub) if s) for sub in np.ndindex(*([2] * len(bits)))]


# ---------------------------------------------------------------------------
# 7. Single-protein report (the seed of the app)
# ---------------------------------------------------------------------------

def find(sup, query):
    """Isoforms matching a UniProt accession ('P63241') or isoform accession ('P63241-1')."""
    q = query.strip().upper()
    return [iso for iso, d in sup.items() if iso.upper() == q or d["entry"].upper() == q]


def report(sup, query, draw=True):
    hits = find(sup, query)
    if not hits:
        print(f"{query}: no support with ≥3 states in the catalogue")
        return None
    out = {}
    for iso in hits:
        d = sup[iso]; S, n, L = d["masks"], len(d["coords"]), d["labels"]
        inv = invariants(S, n); th = theorem_checks(S, n, inv)
        F = faces(S, n)
        print(f"\n=== {iso}  {d['desc']}")
        print(f"coordinates (R = {n}): {' '.join(L)}")
        print(f"N = {inv['N']} states | grade counts {inv['grades']} | hull dim {inv['hull_dim']} "
              f"| occupancy of hull {inv['occupancy']:.3%}")
        print(f"components {inv['n_components']} | isometric {inv['isometric']} | geodesic pairs "
              f"{inv['geodesic_pair_frac']:.2f} | convex {inv['convex']} | downward closed {inv['downward_closed']}")
        print(f"|D(S)| = {inv['daisy_core']}  ≤  |S| = {inv['N']}  ≤  |↓S| = {inv['down_closure']}")
        print(f"cube polynomial C_S(t) coefficients {inv['cube_poly']}   (bound P_S(1+t): {inv['face_bound']})")
        print(f"Betti {inv['betti']}  χ = {inv['chi']}")
        print(f"factorisation |S| = {' × '.join(map(str, inv['factor_sizes']))}"
              + ("" if inv["factor_exhaustive"] else " (search capped)"))
        if inv["top_face"] >= 2:
            print(f"top complete faces (dim {inv['top_face']}):")
            for x, T in F[inv["top_face"]][:8]:
                print(f"   base {state_name(x, L)}  free {state_name(T, L)}")
        bad = [k for k, v in th.items() if not v]
        print("theorem checks:", "all pass" if not bad else f"FAIL {bad}")
        if draw:
            plot_support(S, n, L, title=f"{iso} {d['desc'][:40]}")
        out[iso] = inv
    return out


def plot_support(S, n, labels, title="", ax=None, max_label=40):
    """G[S] drawn by grade; complete squares shaded."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    S = sorted(set(S)); Sset = set(S)
    by = defaultdict(list)
    for x in S:
        by[pc(x)].append(x)
    pos = {}
    for k in sorted(by):                       # order each grade by barycentre of lower neighbours
        row = by[k]
        if k > 0:
            def bary(x):
                nb = [pos[x ^ (1 << i)][0] for i in range(n) if x >> i & 1 and (x ^ (1 << i)) in pos]
                return np.mean(nb) if nb else 0
            row = sorted(row, key=bary)
        w = max(len(r) for r in by.values())
        for j, x in enumerate(row):
            pos[x] = ((j - (len(row) - 1) / 2) * (w / max(len(row), 1)) ** 0.5, k)
    if ax is None:
        fig, ax = plt.subplots(figsize=(min(14, 3 + 0.35 * max(len(r) for r in by.values())), 1.4 + 1.1 * len(by)))
    for x, T in faces(S, n).get(2, []):
        b = [1 << i for i in range(n) if T >> i & 1]
        ax.add_patch(Polygon([pos[v] for v in (x, x | b[0], x | b[0] | b[1], x | b[1])], fc="#9FE1CB", ec="none", alpha=0.5, zorder=0))
    for x in S:
        for i in range(n):
            y = x | (1 << i)
            if y != x and y in Sset:
                ax.plot(*zip(pos[x], pos[y]), color="#2C2C2A", lw=0.8, zorder=1)
    for x in S:
        ax.scatter(*pos[x], s=30, color="#534AB7", zorder=3)
        if len(S) <= max_label:
            ax.annotate(state_name(x, labels).replace("{", "").replace("}", ""), pos[x], fontsize=6,
                        xytext=(0, 5), textcoords="offset points", ha="center", zorder=4)
    ax.set_yticks(sorted(by)); ax.set_ylabel("grade k")
    ax.set_xticks([]); ax.set_title(title, fontsize=9)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    return ax
