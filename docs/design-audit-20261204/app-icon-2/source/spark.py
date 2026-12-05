"""An original four-point spark: four concave circular-arc sides meeting at
four tips, each tip rounded with a fillet. Symmetric about both axes."""
import math


def _arc_via(c, r, a0, a1, via, steps):
    # go from a0 to a1 the way that passes through angle `via`
    def norm(a):
        return a % (2 * math.pi)
    span = norm(a1 - a0)
    if norm(via - a0) > span:
        span -= 2 * math.pi
    return [(c[0] + r * math.cos(a0 + span * i / steps), c[1] + r * math.sin(a0 + span * i / steps)) for i in range(steps + 1)]


def spark_points(tip, concave=1.25, fillet=0.08, sy=1.0, cx=0.0, cy=0.0, steps=90):
    """tip: tip radius (to the outside of the rounded tip); concave: side-circle
    centre distance as a multiple of tip (>1; nearer 1 = thinner arms);
    fillet: tip rounding radius as a fraction of tip; sy: vertical stretch."""
    rr = fillet * tip
    # Solve for A (the sharp tip radius) so the rounded tip reaches `tip`.
    def geometry(A):
        R0 = concave * A
        rho = math.hypot(R0, R0 - A)
        yf = R0 - math.sqrt((rho + rr) ** 2 - R0 ** 2)
        return R0, rho, yf
    lo, hi = tip * 0.5, tip * 2
    for _ in range(60):
        A = (lo + hi) / 2
        _, _, yf = geometry(A)
        lo, hi = (A, hi) if yf + rr < tip else (lo, A)
    R0, rho, yf = geometry(A)
    dirs = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    Q = [(R0 * (dirs[k][0] + dirs[(k + 1) % 4][0]), R0 * (dirs[k][1] + dirs[(k + 1) % 4][1])) for k in range(4)]
    F = [(yf * d[0], yf * d[1]) for d in dirs]

    def touch(q, f):
        dx, dy = f[0] - q[0], f[1] - q[1]
        L = math.hypot(dx, dy)
        return (q[0] + rho * dx / L, q[1] + rho * dy / L)

    pts = []
    for k in range(4):
        f, qp, qn = F[k], Q[k - 1], Q[k]
        t0, t1 = touch(qp, f), touch(qn, f)
        a0 = math.atan2(t0[1] - f[1], t0[0] - f[0])
        a1 = math.atan2(t1[1] - f[1], t1[0] - f[0])
        pts += _arc_via(f, rr, a0, a1, math.atan2(dirs[k][1], dirs[k][0]), max(8, steps // 4))
        fn = F[(k + 1) % 4]
        u0, u1 = touch(qn, f), touch(qn, fn)
        b0 = math.atan2(u0[1] - qn[1], u0[0] - qn[0])
        b1 = math.atan2(u1[1] - qn[1], u1[0] - qn[0])
        pts += _arc_via(qn, rho, b0, b1, math.atan2(-qn[1], -qn[0]), steps)[1:-1]
    return [(cx + x, cy + y * sy) for x, y in pts]
