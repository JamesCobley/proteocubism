"""Figure 1: the space of possible ModForms is a recursive hypercube (R=4).
Run after the existing Cubism plotting setup (palette, panel(), save()).
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from math import comb, factorial
from itertools import combinations, permutations

R = 4
V = list(range(2 ** R))
pc = lambda x: int(x).bit_count()
lab = lambda x: ''.join(str(i + 1) for i in range(R) if x >> i & 1) or '∅'
E = [(x, x | (1 << i)) for x in V for i in range(R) if not x >> i & 1]

# Exact validation of the modal object.
cnt = [comb(R, k) for k in range(R + 1)]
assert len(E) == R * 2 ** (R - 1)
assert [sum(pc(x) == k for x in V) for k in range(R + 1)] == cnt
assert sum(cnt) == len(V)

# Independently enumerate coordinate faces using a bottom vertex and free mask.
face_counts = []
for m in range(R + 1):
    faces_m = set()
    for J in combinations(range(R), m):
        T = sum(1 << i for i in J)
        for x in V:
            if x & T == 0:
                faces_m.add((x, T))
    face_counts.append(len(faces_m))
assert face_counts == [2 ** (R - m) * comb(R, m) for m in range(R + 1)]
assert face_counts == [16, 32, 24, 8, 1]
assert face_counts[1] == len(E)


def layout(R, V):
    rows = {k: sorted([x for x in V if pc(x) == k],
                      key=lambda x: [i for i in range(R) if x >> i & 1])
            for k in range(R + 1)}
    return {x: np.array([(j - (len(r) - 1) / 2) * 1.0, k * 1.35])
            for k, r in rows.items() for j, x in enumerate(r)}


P = layout(R, V)


def draw(ax, vcol=None, ecol=None, elw=None, fs=6.2, vs=190,
         labels=True, edge_alpha=None):
    for a, b in E:
        e = (a, b)
        c = (ecol or {}).get(e, GRYL)
        w = (elw or {}).get(e, 0.7)
        if w == 0:
            continue
        alpha = (edge_alpha or {}).get(e, 1.0)
        ax.plot(*zip(P[a], P[b]), color=c, lw=w, alpha=alpha,
                zorder=2 if c != GRYL else 1)
    for x in V:
        c = (vcol or {}).get(x, PUR)
        ax.scatter(*P[x], s=vs, c=c, edgecolors='white',
                   linewidths=0.6, zorder=3)
        if labels:
            ax.text(*P[x], lab(x), ha='center', va='center',
                    fontsize=fs if len(lab(x)) < 4 else fs * 0.82,
                    color='white', zorder=4)
    ax.set_xlim(-4.1, 3.6)
    ax.set_ylim(-0.7, R * 1.35 + 0.7)
    ax.axis('off')


# Retain the original two rows and append a compact fourth panel.
fig = plt.figure(figsize=(7.2, 9.5))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1.78, 0.65],
                      hspace=0.55, wspace=0.32)

# a: graded architecture
ax = fig.add_subplot(gs[0, 0])
draw(ax, ecol={}, elw={e: 0.0 for e in E})
for k in range(R + 1):
    ax.text(-4.05, k * 1.35, f'k={k}', fontsize=6.5, color=GRY, va='center')
ax.set_title('Graded architecture', fontsize=9)
panel(ax, 'a', x=-0.12, y=1.06)

axb = fig.add_subplot(gs[0, 1])
axb.barh(range(R + 1), cnt, color=PUR, height=0.55)
for k, c in enumerate(cnt):
    # Keep long binomial labels inside the longer bars to avoid panel b.
    inside = c >= 4
    axb.text(c - 0.15 if inside else c + 0.15, k,
             rf'$\binom{{{R}}}{{{k}}}={c}$', va='center',
             ha='right' if inside else 'left', fontsize=6.8,
             color='white' if inside else INK)
axb.set_yticks(range(R + 1), [f'k={k}' for k in range(R + 1)])
axb.set_xlim(0, 7)
axb.set_xticks([0, 2, 4, 6])
axb.set_xlabel('ModForms per grade')
axb.set_title(rf'$2^{R}={2**R}$;  $(1+t)^{R}$', fontsize=9)

# b: hypercube, native interval and geodesics
ax = fig.add_subplot(gs[0, 2])
x0, x1 = 0b0001, 0b0111
D = x0 ^ x1
changed = [i for i in range(R) if D >> i & 1]
d = len(changed)
# General interval formula, valid even when the endpoints are incomparable.
interval = {x for x in V if pc(x0 ^ x) + pc(x ^ x1) == d}
assert interval == {x0 ^ s for s in V if (s & ~D) == 0}
assert len(interval) == 2 ** d
paths = set()
for perm in permutations(changed):
    path = [x0]
    for i in perm:
        path.append(path[-1] ^ (1 << i))
    assert path[-1] == x1
    paths.add(tuple(path))
assert len(paths) == factorial(d)
assert set().union(*(set(p) for p in paths)) == interval

ec = {e: COR for e in E if e[0] in interval and e[1] in interval}
assert len(ec) == d * 2 ** (d - 1)
vc = {x: (INK if x in (x0, x1) else COR) for x in interval}
draw(ax, vcol={**{x: PURL for x in V}, **vc},
     ecol={**{e: PUR for e in E}, **ec},
     elw={**{e: 0.7 for e in E}, **{e: 1.8 for e in ec}},
     edge_alpha={e: 1.0 if e in ec else 0.22 for e in E})
ax.set_title(r'$Q_4$: Hamming-1 adjacency', fontsize=9)
panel(ax, 'b', x=-0.16, y=1.06)
ax.text(0.5, -0.04,
        r'$\{1\}$ to $\{1,2,3\}$: $d_H=2$, interval $Q_2$' '\n'
        r'$2^2=4$ ModForms; $2!=2$ geodesics',
        transform=ax.transAxes, ha='center', va='top', fontsize=6.4, color=COR)

# c: recursion as conventional cubes, graded graph and matrix.
# Both graph drawings encode the same 16 vertices and 32 edges.
rec = gs[1, :].subgridspec(2, 3, height_ratios=[0.9, 1],
                            hspace=0.36, wspace=0.30)
ax = fig.add_subplot(rec[0, :])
# Oblique projection of each Q3; the fourth coordinate translates the copy.
# Coordinates are for display only; adjacency is determined by E.
P_cube = {}
for x in V:
    a, b, c, fourth = [(x >> i) & 1 for i in range(4)]
    P_cube[x] = np.array([a*1.35 + c*0.58 + fourth*4.4,
                           b*1.35 + c*0.58 + fourth*0.65])
matching = [(a, b) for a, b in E if a ^ b == 1 << (R-1)]
assert len(matching) == 8
assert len({x for e in matching for x in e}) == 16
for fourth in (0, 1):
    block = [x for x in V if (x >> 3) == fourth]
    block_edges = [(a,b) for a,b in E if a in block and b in block]
    assert len(block) == 8 and len(block_edges) == 12
# Matching edges behind the constituent cube edges.
for a,b in matching:
    ax.plot(*zip(P_cube[a], P_cube[b]), color=COR, lw=1.25,
            linestyle=(0,(4,2)), alpha=0.8, zorder=1)
for a,b in E:
    if (a,b) in matching:
        continue
    ax.plot(*zip(P_cube[a], P_cube[b]), color=TEAL if a >> 3 else PUR,
            lw=1.55, zorder=2)
for x in V:
    ax.scatter(*P_cube[x], s=185, color=TEAL if x >> 3 else PUR,
               edgecolors='white', linewidths=0.6, zorder=3)
    ax.text(*P_cube[x], lab(x), ha='center', va='center', color='white',
            fontsize=6.2 if len(lab(x)) < 4 else 5.1, zorder=4)
ax.set_xlim(-0.42, 6.75)
ax.set_ylim(-0.85, 3.02)
ax.set_aspect(0.80, adjustable='box')
ax.axis('off')
# Use a Unicode Cartesian-product square outside mathtext for font compatibility.
ax.set_title('Exact Cartesian recursion: '+r'$Q_4=Q_3$'+' □ '+r'$K_2$', fontsize=9, pad=3)
panel(ax, 'c', x=-0.25, y=1.06)
for fourth in (0,1):
    ax.text(0.965+4.4*fourth, -0.30, rf'$Q_3$: site 4 = {fourth}' + '\n8 ModForms',
            ha='center', va='top', fontsize=7, color=TEAL if fourth else PUR)
ax.text(3.165, 2.72, '8 matching edges', ha='center', va='center',
        fontsize=7, color=COR)

ax = fig.add_subplot(rec[1, 0:2])
vc = {x: (PUR if not x >> (R - 1) & 1 else TEAL) for x in V}
ec, lw = {}, {}
for a, b in E:
    if a ^ b == 1 << (R - 1):
        ec[(a, b)], lw[(a, b)] = COR, 1.6
    elif not a >> (R - 1) & 1:
        ec[(a, b)], lw[(a, b)] = PUR, 0.8
    else:
        ec[(a, b)], lw[(a, b)] = TEAL, 0.8
matching = [(a, b) for a, b in E if a ^ b == 1 << (R - 1)]
assert len(matching) == 2 ** (R - 1)
assert len({x for e in matching for x in e}) == len(V)
draw(ax, vcol=vc, ecol=ec, elw=lw)
ax.set_title('Equivalent graded representation', fontsize=8.5, pad=4)
ax.text(0.5, -0.06,
        'purple: site 4 unmodified    teal: site 4 modified\n'
        'coral: the 8 matching edges',
        transform=ax.transAxes, ha='center', va='top', fontsize=6.4, color=INK)

ax = fig.add_subplot(rec[1, 2])
order = sorted(V)
A = np.array([[int(pc(a ^ b) == 1) for b in order] for a in order])
n3 = 2 ** (R - 1)
A3 = np.array([[int(pc(a ^ b) == 1) for b in range(n3)] for a in range(n3)])
I8 = np.eye(n3, dtype=int)
assert np.array_equal(A, np.block([[A3, I8], [I8, A3]]))
assert np.array_equal(A, A.T) and np.all(A.sum(axis=1) == R)
assert A.sum() // 2 == len(E)
cm = matplotlib.colors.ListedColormap(['white', PUR, TEAL, COR])
M = A.copy()
M[n3:, n3:] *= 2
M[:n3, n3:] *= 3
M[n3:, :n3] *= 3
ax.imshow(M, cmap=cm, vmin=0, vmax=3, interpolation='nearest')
ax.axhline(n3 - 0.5, color=INK, lw=1)
ax.axvline(n3 - 0.5, color=INK, lw=1)
for s in ax.spines.values():
    s.set_visible(True)
    s.set_linewidth(0.6)
ax.set_xticks([])
ax.set_yticks([])
ax.set_title(r'$A_4=\left(\genfrac{}{}{0}{}{A_3\quad I_8}{I_8\quad A_3}\right)$', fontsize=9)

# d: face polynomial; retain the original horizontal-bar visual vocabulary.
ax = fig.add_subplot(gs[2, 0:2])
ax.barh(range(R + 1), face_counts, color=PUR, height=0.55)
ax.set_yticks(range(R + 1), ['m=0  Vertices', 'm=1  Edges', 'm=2  Squares',
                            'm=3  Cubes', 'm=4  4-cube'], fontsize=6.5)
for m, c in enumerate(face_counts):
    ax.text(c + 0.5, m, str(c), va='center', fontsize=6.8, color=INK)
ax.set_xlim(0, 36)
ax.set_xticks([0, 8, 16, 24, 32])
ax.set_xlabel('Complete coordinate faces')
ax.set_title(r'Dimensional composition of $Q_4$', fontsize=9)
panel(ax, 'd', x=0.0, y=1.10)

ax = fig.add_subplot(gs[2, 2])
ax.axis('off')
ax.text(0.5, 0.90, r'$c_m(Q_R)=2^{R-m}\binom{R}{m}$',
        transform=ax.transAxes, ha='center', fontsize=9, color=INK)
ax.text(0.5, 0.65, r'$C_{Q_4}(t)=(2+t)^4$',
        transform=ax.transAxes, ha='center', fontsize=9, color=INK)
ax.text(0.5, 0.43, r'$=16+32t+24t^2$',
        transform=ax.transAxes, ha='center', fontsize=8, color=INK)
ax.text(0.5, 0.25, r'$+8t^3+t^4$',
        transform=ax.transAxes, ha='center', fontsize=8, color=INK)

ax.text(0.5, 0.02, '8 cube faces in total;\n2 in the site-4 decomposition',
        transform=ax.transAxes, ha='center', va='top', fontsize=6.5, color=INK)

save(fig, 'possible_space')
