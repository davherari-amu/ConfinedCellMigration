# Description {{{
"""
Curves of the stored VTK frames, for the shape error of the convergence study (shape_error.py).
    ordered_curve       P2 nodes of a closed curve, walked in order
    densify             samples of the quadratic geometry of every element
    min_dist_to_curve   minimum distance from points to a closed polyline
Same functions as in the convergence study of the article that introduced the model.
"""
# }}}

# Libraries {{{
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
# }}}

M_DENSIFY = 48       # samples per element of the fine curve

def ordered_curve(path):
    """
    P2 nodes walked around the closed curve: [v0, m0, v1, m1, ..., v0].
    Needed only to rebuild the quadratic geometry element by element.
    """
    m = pv.read(path)
    pts = np.ascontiguousarray(m.points[:, :2], dtype=float)
    cells = m.cells.reshape(-1, 4)          # [3, v_a, v_b, v_mid] per VTK_LAGRANGE_CURVE
    adj, mid = {}, {}
    for c in cells:
        a, b, mc = int(c[1]), int(c[2]), int(c[3])
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
        mid[(a, b)] = mc
        mid[(b, a)] = mc
    start = next(iter(adj))
    order, prev, cur = [], -1, start
    while True:
        nxt = [n for n in adj[cur] if n != prev][0]
        order += [cur, mid[(cur, nxt)]]
        prev, cur = cur, nxt
        if cur == start:
            break
    p = pts[order]
    return np.vstack([p, p[0]])


def densify(p, M=M_DENSIFY):
    """
    Sample the quadratic geometry of every element.
    P2 shape functions on xi in [-1, 1] with nodes at -1 (a), 0 (mid), +1 (b).
    """
    out = []
    for i in range(0, len(p) - 1, 2):
        a, mnode, b = p[i], p[i + 1], p[i + 2]
        xi = np.linspace(-1.0, 1.0, M, endpoint=False)
        out.append((xi * (xi - 1) / 2)[:, None] * a
                   + (xi * (xi + 1) / 2)[:, None] * b
                   + (1 - xi ** 2)[:, None] * mnode)
    o = np.vstack(out)
    return np.vstack([o, o[:1]])


def min_dist_to_curve(P, Q):
    """
    Minimum distance from each point of P to the closed polyline Q (Q[-1] == Q[0]).
    KD-tree locates the nearest sample, then exact point-to-segment distances are
    taken over the neighbouring segments. Matches brute force to machine precision
    (see --selftest).
    """
    S = Q[:-1]
    n = len(S)
    _, idx = cKDTree(S).query(P, k=1)
    best = np.full(len(P), np.inf)
    for off in (-2, -1, 0, 1):
        i0 = (idx + off) % n
        A = S[i0]
        B = S[(i0 + 1) % n]
        AB = B - A
        L2 = (AB ** 2).sum(-1)
        L2[L2 == 0] = 1e-300
        t = ((P - A) * AB).sum(-1) / L2
        np.clip(t, 0.0, 1.0, out=t)
        proj = A + t[:, None] * AB
        best = np.minimum(best, np.linalg.norm(P - proj, axis=1))
    return best
