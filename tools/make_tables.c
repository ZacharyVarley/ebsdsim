/* Physics tables of the free atoms Z = 1 to 98, computed from first principles. Writes src/sim/atoms.bin.

   Run from the repository root (15 s on 5 threads; any third argument prints the sums of every shell):
     zig run -OReleaseFast -lc tools/make_tables.c -- src/sim/atoms.bin [threads] [verbose]

   1. The atom. Filled levels of the Dirac equation in the average field of all electrons, with Slater's exchange (Slater, Phys. Rev. 81, 1951, 385) and
      Latter's -1/r at large distance (Latter, Phys. Rev. 99, 1955, 510). The nucleus is a uniformly charged ball. He has its exact exchange, H none.
   2. Elastic scattering of fast electrons. Dirac partial waves in the field of nucleus and electrons (method as in Salvat, Jablonski and Powell, Comput.
      Phys. Commun. 165, 2005, 157) with the exchange potential of Furness and McCarthy (J. Phys. B 6, 1973, 2280). Large angular momenta: phase shifts
      along straight lines, scaled to join the computed ones. No polarization of the atom, no absorption. The electron density for this part comes from
      .8 times Slater's exchange. That gives the mean square radii of Ar, Kr and Xe in Hartree-Fock theory within 3%. With all of it they are 8% too small.
   3. Absorption. Dipole transitions from every level to the empty levels (lines) and to the continuum, all in the same potential (full exchange: the
      levels then lie near the measured ones). Every shell is scaled to its exact sum: its electrons minus the jumps into levels that are already full.
      All shells together then count Z electrons. Far above the edges the strength falls as 1 / E^(3.5 + l).

   All equations are solved with the fourth-order Magnus method on grids that are uniform in t = ln(r / r0) + (r - r0) / a. Atomic units inside.

   File, little endian, no padding:
     u32 magic 0x31544145, nZ, nE, nA, nG, nL
     f32[nE] electron energies (eV), f32[nA] mu = sin^2(angle / 2), f32[nG + 1] edges of the absorption grid (eV), f32[nZ] free: outer s and p electrons
     nZ times: f32 lo, f32 hi, u16[nE][nA] q. ln(cross section per solid angle in nm^2/sr) = lo + (hi - lo) q / 65535
     nZ times: f32[nG] core, f32[nG] tail: electrons absorbed in every STEP of the grid by the inner shells and by the outer s and p electrons
     nZ times: f32[nL][2] lines of the inner shells: energy (eV), electrons. Unused ones are zero
   Read the cross sections with a cubic through the logarithms, in the index of the angle and in ln(energy): the total is then right to .02% and the
   transport cross section to .1%. */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
#define CL 137.035999177              /* speed of light */
#define HARTREE 27.211386246
#define A0 .0529177210544             /* nm */
enum { NZ = 98, NE = 20, NA = 96, NLOW = 300, NHIGH = 140, NG = NLOW + NHIGH, NL = 36 };
enum { NMAX = 8000, SUBMAX = 40, NEPS = 400, LMAX = 2000 };
static const double E_LOW = 450, E_HIGH = 33000, LINES = 100;    /* lines above LINES (eV) go into the grid step that holds them */
static const double GAUSS = .28867513459481288;                  /* sqrt(3) / 6 */

static int verbose;
static double energies[NE], mus[NA], edges[NG + 1];
static float out_free[NZ], out_lo[NZ], out_hi[NZ], out_core[NZ][NG], out_tail[NZ][NG], out_lines[NZ][NL][2];
static uint16_t out_q[NZ][NE][NA];

/* ---------------------------------------------------------------- grids */

typedef struct { int n; double r0, a, dt, r[NMAX], rt[NMAX], rg[2][NMAX], rtg[2][NMAX]; } Grid;   /* r, dr/dt at the nodes and the two Gauss points */
static Grid wide, fine;                                           /* for bound states, for fast electrons */

static double grid_t(const Grid *g, double r) { return log(r / g->r0) + (r - g->r0) / g->a; }

static double grid_r(const Grid *g, double t) {
    double x = fmin(t, log(g->a / g->r0) + 1);                    /* Newton in ln r */
    x = fmin(x + log(g->r0), log(g->r0) + t);
    for (int i = 0; i < 60; i++) {
        double r = exp(x), d = (x - log(g->r0) + (r - g->r0) / g->a - t) / (1 + r / g->a);
        x -= d;
        if (fabs(d) < 1e-14) break;
    }
    return exp(x);
}

static void grid_make(Grid *g, double r0, double a, double dt, double rmax) {
    g->r0 = r0, g->a = a, g->dt = dt;
    g->n = (int)(grid_t(g, rmax) / dt) + 1;
    if (g->n > NMAX) { fprintf(stderr, "grid too long: %d\n", g->n); exit(1); }
    for (int i = 0; i < g->n; i++) {
        double r = grid_r(g, i * dt);
        g->r[i] = r, g->rt[i] = r / (1 + r / a);
        for (int k = 0; k < 2; k++) {
            r = grid_r(g, (i + .5 + (k ? GAUSS : -GAUSS)) * dt);
            g->rg[k][i] = r, g->rtg[k][i] = r / (1 + r / a);
        }
    }
}

/* cubic through four nodes of a function that is uniform in t */
static double cubic(const double *f, int n, double x) {
    int i = (int)x - 1;
    i = i < 0 ? 0 : i > n - 4 ? n - 4 : i;
    double u = x - i;
    return -f[i] * (u - 1) * (u - 2) * (u - 3) / 6 + f[i + 1] * u * (u - 2) * (u - 3) / 2 - f[i + 2] * u * (u - 1) * (u - 3) / 2 + f[i + 3] * u * (u - 1) * (u - 2) / 6;
}

/* s[i] = integral of f from node i to the end, f given per unit of t */
static void from_outside(const double *f, int n, double dt, double *s) {
    s[n - 1] = 0;
    for (int i = n - 2; i >= 0; i--) {
        double a = i > 0 ? f[i - 1] : f[i], b = i < n - 2 ? f[i + 2] : f[i + 1];
        s[i] = s[i + 1] + dt * (13 * (f[i] + f[i + 1]) - a - b) / 24;
    }
}

/* ---------------------------------------------------------------- radial Dirac equation */

typedef struct { double m[4]; } Step;

/* the matrices that carry (G, F) from node i to i + 1, for i0 <= i < i1. vg: potential at the Gauss points */
static void steps(const Grid *g, double *const vg[2], double e, int kappa, int i0, int i1, Step *s) {
    double h = g->dt, w = sqrt(3) / 12 * h * h;
    for (int i = i0; i < i1; i++) {
        double a[2], b[2], d[2];
        for (int k = 0; k < 2; k++) {
            double rt = g->rtg[k][i], v = vg[k][i];
            a[k] = -kappa * rt / g->rg[k][i], b[k] = rt * (e - v + 2 * CL * CL) / CL, d[k] = -rt * (e - v) / CL;
        }
        double p = h / 2 * (a[0] + a[1]) + w * (b[1] * d[0] - b[0] * d[1]);
        double q = h / 2 * (b[0] + b[1]) + 2 * w * (a[1] * b[0] - a[0] * b[1]);
        double t = h / 2 * (d[0] + d[1]) + 2 * w * (a[0] * d[1] - a[1] * d[0]);
        double x = p * p + q * t, c, u;
        if (fabs(x) < .1) c = 1 + x / 2 * (1 + x / 12 * (1 + x / 30 * (1 + x / 56))), u = 1 + x / 6 * (1 + x / 20 * (1 + x / 42 * (1 + x / 72)));
        else if (x > 0) x = sqrt(x), c = cosh(x), u = sinh(x) / x;
        else x = sqrt(-x), c = cos(x), u = sin(x) / x;
        s[i].m[0] = c + u * p, s[i].m[1] = u * q, s[i].m[2] = u * t, s[i].m[3] = c - u * p;
    }
}

/* F / G of the solution that grows with r */
static double growing(double e, double v, double r, int kappa) {
    double k = kappa / r, l = sqrt(fmax(k * k - (e - v) * (e - v + 2 * CL * CL) / (CL * CL), 0));
    return kappa < 0 ? -(e - v) / CL / (l - k) : (l + k) * CL / (e - v + 2 * CL * CL);
}

typedef struct {
    double *v, *vg[2], *G, *F;                                    /* potential of the atom on the wide grid */
    Step *s;
} Field;

/* Level with the given number of nodes. e: guess in, energy out. G, F normalized. Returns 0 if it lies above `top` */
static int level(const Field *f, int kappa, int nodes, double *e, double top, double *G, double *F) {
    const Grid *g = &wide;
    int n = g->n;
    double lo = -1e5, hi = top, x = *e < hi ? *e : hi;
    for (int it = 0; it < 200; it++) {
        int m = -1, end;
        for (int i = n - 2; i > 0; i--)
            if (f->v[i] + kappa * (kappa + 1) / (2 * g->r[i] * g->r[i]) < x) { m = i; break; }
        if (m < 5) {                                              /* below the bottom of the well */
            lo = x, x = .5 * (x + hi);
            if (hi - lo < 1e-9 * fabs(lo)) return 0;
            continue;
        }
        if (m > n - 20) m = n - 20;
        double sum = 0;
        for (end = m; end < n - 1 && sum < 40; end++)
            sum += g->dt * g->rt[end] * sqrt(fmax(2 * (f->v[end] - x) + kappa * (kappa + 1) / (g->r[end] * g->r[end]), 0));
        steps(g, f->vg, x, kappa, 0, end, f->s);
        G[0] = 1e-20, F[0] = G[0] * growing(x, f->v[0], g->r[0], kappa);
        int count = 0;
        for (int i = 0; i < m; i++) {
            const double *s = f->s[i].m;
            G[i + 1] = s[0] * G[i] + s[1] * F[i], F[i + 1] = s[2] * G[i] + s[3] * F[i];
            count += (G[i + 1] < 0) != (G[i] < 0);
        }
        if (count != nodes) {
            if (count > nodes) hi = x; else lo = x;
            if (count < nodes && top - x < 1e-9) return 0;
            x = lo < -9e4 ? 2 * x - .1 : .5 * (lo + hi);
            continue;
        }
        double gm = G[m], fm = F[m], k = kappa / g->r[end], l = sqrt(fmax(k * k - (x - f->v[end]) * (x - f->v[end] + 2 * CL * CL) / (CL * CL), 0));
        G[end] = 1e-20, F[end] = G[end] * (k - l) * CL / (x - f->v[end] + 2 * CL * CL);
        for (int i = end - 1; i >= m; i--) {
            const double *s = f->s[i].m;
            G[i] = s[3] * G[i + 1] - s[1] * F[i + 1], F[i] = -s[2] * G[i + 1] + s[0] * F[i + 1];
        }
        double q = gm / G[m], fi = F[m] * q;
        for (int i = m; i <= end; i++) G[i] *= q, F[i] *= q;
        F[m] = .5 * (fm + fi);
        for (int i = end + 1; i < n; i++) G[i] = F[i] = 0;
        double norm = 0;
        for (int i = 0; i <= end; i++) norm += (G[i] * G[i] + F[i] * F[i]) * g->rt[i];
        norm *= g->dt;
        double d = CL * gm * (fm - fi) / norm, y = x + d;
        if (d > 0) lo = x; else hi = x;
        if (fabs(d) < 1e-9 * (fabs(x) + .01)) {
            norm = 1 / sqrt(norm);
            for (int i = 0; i <= end; i++) G[i] *= norm, F[i] *= norm;
            *e = x;
            return 1;
        }
        if (y >= hi || y <= lo) y = lo < -9e4 ? 2 * x - .1 : .5 * (lo + hi);
        x = y;
        if (top - lo < 1e-9) return 0;
    }
    return 0;
}

/* ---------------------------------------------------------------- the atom */

typedef struct { int n, l, kappa, outer; double occ, e; double *G, *F; } Shell;
typedef struct { int Z, shells; double R; Shell sh[SUBMAX]; double *D, *vst; Field f; } Atom;    /* D: electrons per a0, vst: field of the neutral atom times r */

static const struct { int Z; const char *c; } CHANGED[] = {       /* where the usual filling order fails. Pd as in the metal */
    {24, "3d5 4s1"}, {29, "3d10 4s1"}, {41, "4d4 5s1"}, {42, "4d5 5s1"}, {44, "4d7 5s1"}, {45, "4d8 5s1"}, {46, "4d9 5s1"}, {47, "4d10 5s1"},
    {57, "4f0 5d1"}, {58, "4f1 5d1"}, {64, "4f7 5d1"}, {78, "5d9 6s1"}, {79, "5d10 6s1"}, {89, "5f0 6d1"}, {91, "5f2 6d1"}, {92, "5f3 6d1"},
    {93, "5f4 6d1"}, {96, "5f7 6d1"}, {97, "5f8 6d1"}};

static void configuration(Atom *a) {
    int occ[9][4] = {0}, left = a->Z, top = 0;
    for (int s = 1; s < 9; s++)
        for (int l = 3; l >= 0; l--)
            if (s - l > l) {
                int o = left < 4 * l + 2 ? left : 4 * l + 2;
                occ[s - l][l] = o, left -= o;
            }
    for (unsigned i = 0; i < sizeof CHANGED / sizeof *CHANGED; i++)
        if (CHANGED[i].Z == a->Z)
            for (const char *p = CHANGED[i].c; p; p = strchr(p, ' ') ? strchr(p, ' ') + 1 : 0) occ[p[0] - '0'][strchr("spdf", p[1]) - "spdf"] = atoi(p + 2);
    for (int n = 1; n < 9; n++) for (int l = 0; l < 4; l++) if (occ[n][l]) top = n;
    a->shells = 0;
    for (int n = 1; n < 9; n++)
        for (int l = 0; l < 4; l++)
            for (int k = l ? 0 : 1; k < 2 && occ[n][l]; k++) {
                Shell *s = &a->sh[a->shells++];
                s->n = n, s->l = l, s->kappa = k ? -l - 1 : l, s->outer = n == top && l < 2;
                s->occ = occ[n][l] * 2. * abs(s->kappa) / (4 * l + 2);
                s->e = -.5 * a->Z * a->Z / (double)(n * n) * (n == 1 ? 1 : .5) - .1;
            }
}

static double nucleus(const Atom *a, double r) { return r < a->R ? -a->Z * r / (2 * a->R) * (3 - r * r / (a->R * a->R)) : -a->Z; }    /* times r */

static void gauss_values(const Grid *from, const double *rv, const Grid *to, double *const vg[2]) {
    for (int k = 0; k < 2; k++)
        for (int i = 0; i < to->n; i++) {
            double x = from == to ? i + .5 + (k ? GAUSS : -GAUSS) : grid_t(from, to->rg[k][i]) / from->dt;
            vg[k][i] = cubic(rv, from->n, x) / to->rg[k][i];
        }
}

/* exchange: times the free electron value of Slater. mem: 4 NMAX */
static int atom_solve(Atom *a, double exchange, double *mem) {
    const Grid *g = &wide;
    int n = g->n, Z = a->Z;
    double A = 2 * Z;
    for (int i = 0; i < 100; i++) A = Z * (1.98 + .0155 * pow(A, 2. / 3));                    /* the stable nucleus */
    a->R = Z == 1 ? 1e-5 : 1.2e-6 * pow(A, 1. / 3) / A0;
    double *u1 = mem, *u2 = mem + NMAX, *w = mem + 2 * NMAX, *rv = mem + 3 * NMAX, mix = .3, last = 1e99, change = 0;
    configuration(a);
    for (int i = 0; i < n; i++) {
        double r = g->r[i];
        rv[i] = nucleus(a, r) / Z * (1 + (Z - 1) * exp(-.9 * r * cbrt(Z)));
    }
    int it;
    for (it = 0; it < 400; it++) {
        for (int i = 0; i < n; i++) a->f.v[i] = rv[i] / g->r[i], a->D[i] = 0;
        gauss_values(g, rv, g, a->f.vg);
        for (int k = 0; k < a->shells; k++) {
            Shell *s = &a->sh[k];
            if (!level(&a->f, s->kappa, s->n - s->l - 1, &s->e, -1e-4, s->G, s->F)) { fprintf(stderr, "Z = %d: no level %d %d\n", Z, s->n, s->kappa); return 0; }
            for (int i = 0; i < n; i++) a->D[i] += s->occ * (s->G[i] * s->G[i] + s->F[i] * s->F[i]);
        }
        if (it && change < 1e-6) break;
        for (int i = 0; i < n; i++) w[i] = a->D[i] * g->rt[i];
        from_outside(w, n, g->dt, u1);
        for (int i = 0; i < n; i++) w[i] /= g->r[i];
        from_outside(w, n, g->dt, u2);
        double q = Z / u1[0];
        change = 0;
        for (int i = 0; i < n; i++) {
            double r = g->r[i], hartree = Z - q * u1[i] + q * r * u2[i];
            a->vst[i] = nucleus(a, r) + hartree;
            double v = a->vst[i] - 1.5 * exchange * r * cbrt(3 / PI * a->D[i] / (4 * PI * r * r)), c = r < a->R ? nucleus(a, r) / Z : -1;
            if (Z == 1 || (Z > 2 && v > c)) v = c;
            if (Z == 2) v = nucleus(a, r) + hartree / 2;          /* two electrons: the exact exchange */
            double d = v - rv[i];
            if (fabs(d) > change) change = fabs(d);
            w[i] = d;
        }
        if (Z == 1) { change = 0; continue; }
        if (change > 1.02 * last) mix = fmax(.6 * mix, .03);
        last = change;
        for (int i = 0; i < n; i++) rv[i] += mix * w[i];
    }
    if (verbose) {
        double x = 0;
        for (int i = 0; i < n; i++) x += a->D[i] * g->r[i] * g->r[i] * g->rt[i] * g->dt;
        printf("Z %d exchange %.4f: sum of r^2 %.4f, %d rounds\n", Z, exchange, x, it);
    }
    if (it == 400) fprintf(stderr, "Z = %d: field not converged, %.1e\n", Z, change);
    return 1;
}

/* ---------------------------------------------------------------- elastic scattering */

/* spherical Bessel functions times x, of order l and l' */
static void bessel(double x, int l, double *j, double *y) {
    double j0 = sin(x), j1 = sin(x) / x - cos(x), y0 = -cos(x), y1 = -cos(x) / x - sin(x);
    if (l == 0) { *j = j0, *y = y0; return; }
    for (int i = 1; i < l; i++) {
        double t = (2 * i + 1) / x * j1 - j0;
        j0 = j1, j1 = t, t = (2 * i + 1) / x * y1 - y0, y0 = y1, y1 = t;
    }
    *j = j1, *y = y1;
}

static void elastic(Atom *a, double *mem) {
    const Grid *g = &fine;
    double *vg[2] = {mem, mem + NMAX}, *dg[2] = {mem + 2 * NMAX, mem + 3 * NMAX}, *v0[2] = {mem + 4 * NMAX, mem + 5 * NMAX};
    double *line = mem + 6 * NMAX, *delta = mem + 7 * NMAX;       /* delta[2 l + (0: spin up, 1: spin down)] */
    gauss_values(&wide, a->vst, g, v0);
    gauss_values(&wide, a->D, g, dg);                             /* D / r */
    int end = g->n - 1;
    while (end > 100 && fabs(v0[1][end - 1]) * g->rg[1][end - 1] < 1e-7) end--;
    double logs[NE][NA], lo = 1e99, hi = -1e99;
    for (int ie = 0; ie < NE; ie++) {
        double e = energies[ie] / HARTREE, k = sqrt(e * (e + 2 * CL * CL)) / CL, eta = CL * k / (e + 2 * CL * CL);
        for (int j = 0; j < 2; j++)
            for (int i = 0; i < end; i++) {
                double r = g->rg[j][i], x = e - v0[j][i];
                double y = dg[j][i] / r;                          /* 4 pi times the density */
                vg[j][i] = v0[j][i] - .5 * (y > 0 ? y / (x + sqrt(x * x + y)) : 0);
            }
        double rm = g->r[end], x = k * rm, ratio[2] = {1, 1};
        int l, joined = 0;
        for (l = 0; l < LMAX - 1; l++) {
            double b = (l + .5) / k, straight = 0;
            if (b > .97 * rm) break;
            /* phase shift along a straight line at distance b */
            int i0 = (int)(grid_t(g, b) / g->dt);
            for (int i = i0 < 0 ? 0 : i0; i < end; i++) {         /* exact for a potential that is linear in the path within a step */
                double r1 = g->r[i + 1], r0 = fmax(g->r[i], b);
                if (r1 <= b) continue;
                straight += (sqrt((r1 - b) * (r1 + b)) - sqrt((r0 - b) * (r0 + b))) * .5 * (vg[0][i] + vg[1][i]);
            }
            line[l] = -(e + CL * CL) / (CL * CL * k) * straight;
            if (joined) { delta[2 * l] = ratio[0] * line[l], delta[2 * l + 1] = ratio[1] * line[l]; continue; }
            double start = b * exp(-25 / (l + 1.)), worst = 0;
            int s0 = (int)(grid_t(g, start) / g->dt);
            if (s0 < 0) s0 = 0;
            for (int down = 0; down < 2; down++) {
                int kappa = down ? l : -l - 1;
                if (!kappa) { delta[1] = 0; continue; }
                double G = 1, F = growing(e, cubic(vg[0], end, s0), g->r[s0], kappa);
                steps(g, vg, e, kappa, s0, end, a->f.s);
                for (int i = s0; i < end; i++) {
                    const double *s = a->f.s[i].m;
                    double t = s[0] * G + s[1] * F;
                    F = s[2] * G + s[3] * F, G = t;
                }
                double j, y, j1, y1;
                bessel(x, l, &j, &y), bessel(x, kappa > 0 ? l - 1 : l + 1, &j1, &y1);
                F /= eta;
                if (kappa < 0) j1 = -j1, y1 = -y1;
                double d = atan((F * j - G * j1) / (F * y - G * y1));
                delta[2 * l + down] = d;
                ratio[down] = d / line[l];
                worst = fmax(worst, fabs(ratio[down] - 1));
            }
            if (l > 10 && worst < 3e-4) joined = 1;
        }
        int lmax = l;
        double check = 0;
        for (l = 0; l < lmax; l++) check += 4 * PI / (k * k) * ((l + 1) * pow(sin(delta[2 * l]), 2) + l * pow(sin(delta[2 * l + 1]), 2));
        for (int ia = 0; ia < NA; ia++) {
            double c = 1 - 2 * mus[ia], sn = 2 * sqrt(mus[ia] * (1 - mus[ia])), p0 = 1, p1 = c, q0 = 0, q1 = sn, fr = 0, fi = 0, gr = 0, gi = 0;
            for (l = 0; l < lmax; l++) {
                double su = sin(delta[2 * l]), sd = sin(delta[2 * l + 1]), cu = su * cos(delta[2 * l]), cd = sd * cos(delta[2 * l + 1]);
                /* (exp(2 i d) - 1) / 2 i = sin d cos d + i sin^2 d */
                fr += p0 * ((l + 1) * cu + l * cd), fi += p0 * ((l + 1) * su * su + l * sd * sd);
                gr += q0 * (cd - cu), gi += q0 * (sd * sd - su * su);
                double t = ((2 * l + 3) * c * p1 - (l + 1) * p0) / (l + 2);
                p0 = p1, p1 = t;
                t = ((2 * l + 3) * c * q1 - (l + 2) * q0) / (l + 1);
                q0 = q1, q1 = t;
            }
            logs[ie][ia] = log((fr * fr + fi * fi + gr * gr + gi * gi) / (k * k) * A0 * A0);
            lo = fmin(lo, logs[ie][ia]), hi = fmax(hi, logs[ie][ia]);
        }
        if (verbose) printf("Z %d E %.0f lmax %d total from phases %.6e nm^2\n", a->Z, energies[ie], lmax, check * A0 * A0);
    }
    out_lo[a->Z - 1] = lo, out_hi[a->Z - 1] = hi;
    for (int ie = 0; ie < NE; ie++) for (int ia = 0; ia < NA; ia++) out_q[a->Z - 1][ie][ia] = (uint16_t)lrint(65535 * (logs[ie][ia] - lo) / (hi - lo));
}

/* ---------------------------------------------------------------- absorption */

typedef struct { double e, s; } Line;
static int by_energy(const void *a, const void *b) { double d = ((const Line *)a)->e - ((const Line *)b)->e; return (d > 0) - (d < 0); }

static double overlap(const Shell *s, const double *G, const double *F) {
    double x = 0;
    for (int i = 0; i < wide.n; i++) x += (s->G[i] * G[i] + s->F[i] * F[i]) * wide.r[i] * wide.rt[i];
    return x * wide.dt;
}

/* share of the angle in the transition kappa -> to, summed over the final directions */
static double angular(int kappa, int to) {
    double j = abs(kappa) - .5, q = abs(to) - .5;
    if (to == -kappa) return .25 / (j * (j + 1));
    return q > j ? (j + .5) * (j + 1.5) / ((2 * j + 1) * (j + 1)) : (j - .5) * (j + .5) / (j * (2 * j + 1));
}

static void absorption(Atom *a, double *mem) {
    enum { KM = 6 };                                              /* final kappa from -5 to 5 */
    const Grid *g = &wide;
    int Z = a->Z, n = g->n, lines = 0, last[SUBMAX];
    double *G = mem, *F = mem + NMAX, eps[NEPS], sums[SUBMAX], top[2 * KM + 1], edge0[SUBMAX];
    static _Thread_local double R[SUBMAX][3][NEPS], found[SUBMAX];
    static _Thread_local Line line[4000];
    double core[NG] = {0}, tail[NG] = {0};
    for (int i = 0; i < NEPS; i++) eps[i] = .02 / HARTREE * exp(i * log(1e6 / .02) / (NEPS - 1));
    int to[SUBMAX][3];
    for (int k = 0; k < a->shells; k++) {
        Shell *s = &a->sh[k];
        int m = abs(s->kappa), sg = s->kappa > 0 ? 1 : -1;
        to[k][0] = -s->kappa, to[k][1] = sg * (m + 1), to[k][2] = sg * (m - 1);
        sums[k] = s->occ, found[k] = 0, edge0[k] = -s->e;
        for (last[k] = n - 1; last[k] > 0 && fabs(s->G[last[k]]) < 1e-7; last[k]--) {}
    }
    /* empty and full levels */
    for (int q = -5; q <= 5; q++) {
        if (!q) continue;
        int l = q > 0 ? q : -q - 1;
        double e = -.5 * Z * Z - 1, limit = -.5 / (9.6 * 9.6);
        top[q + KM] = -1;
        if (l > 4) continue;
        for (int nodes = 0; nodes < 20; nodes++) {
            double full = 0;
            int same = -1;
            for (int k = 0; k < a->shells; k++) if (a->sh[k].kappa == q && a->sh[k].n == nodes + l + 1) same = k, full = a->sh[k].occ / (2. * abs(q));
            if (same >= 0) memcpy(G, a->sh[same].G, n * sizeof *G), memcpy(F, a->sh[same].F, n * sizeof *F), e = a->sh[same].e;
            else {
                if (nodes == 0) e = -.6 / ((l + 1) * (l + 1));
                if (!level(&a->f, q, nodes, &e, limit, G, F)) break;
            }
            top[q + KM] = e;
            for (int k = 0; k < a->shells; k++)
                for (int c = 0; c < 3; c++)
                    if (to[k][c] == q) {
                        double x = overlap(&a->sh[k], G, F), w = e - a->sh[k].e, s = 2. / 3 * w * a->sh[k].occ * angular(a->sh[k].kappa, q) * x * x;
                        sums[k] -= s * full;
                        if (full < 1 && w > 0) {
                            found[k] += s * (1 - full);
                            if (!a->sh[k].outer) line[lines++] = (Line){fmax(w * HARTREE, 1), s * (1 - full)};
                        }
                    }
            e *= .6;
        }
    }
    /* continuum: amplitudes R(energy) of every channel */
    memset(R, 0, sizeof R);
    for (int q = -5; q <= 5; q++) {
        int l = q > 0 ? q : -q - 1;
        if (!q || l > 4) continue;
        for (int i = 0; i < NEPS; i++) {
            int need = 0;
            for (int k = 0; k < a->shells; k++)
                for (int c = 0; c < 3; c++)
                    if (to[k][c] == q && eps[i] < 80 * edge0[k] && last[k] > need) need = last[k];
            if (!need) continue;
            double e = eps[i], amp = 0;
            int end = need;                                       /* go on until the wave length changes slowly */
            for (; end < n - 20; end++) {
                double r = g->r[end], k2 = 2 * (e - a->f.v[end]) - q * (q + 1) / (r * r);
                if (k2 > 0 && fabs((-1 / (r * r) + q * (q + 1) / (r * r * r)) / (k2 * sqrt(k2))) < 3e-3) break;
            }
            steps(g, a->f.vg, e, q, 0, end + 10, a->f.s);
            G[0] = 1e-20, F[0] = G[0] * growing(e, a->f.v[0], g->r[0], q);
            for (int j = 0; j < end + 10; j++) {
                const double *s = a->f.s[j].m;
                G[j + 1] = s[0] * G[j] + s[1] * F[j], F[j + 1] = s[2] * G[j] + s[3] * F[j];
            }
            for (int j = end; j < end + 10; j++) {                /* amplitude far out, for unit density of states */
                double r = g->r[j], x[2];
                for (int d = 0; d < 2; d++) {
                    double rr = r * (1 + d * 1e-4), v = -1 / rr;
                    x[d] = sqrt((e - v) * (e - v + 2 * CL * CL) / (CL * CL) - q * (q + 1) / (rr * rr));
                }
                double v = a->f.v[j], slope = -(x[1] - x[0]) / (1e-4 * r) / (2 * x[0]);
                double dG = -q / r * G[j] + (e - v + 2 * CL * CL) / CL * F[j], u = (dG - slope * G[j]) / x[0];
                amp += (G[j] * G[j] + u * u) * x[0] * CL * CL * PI / (e - v + 2 * CL * CL) / 10;
            }
            amp = 1 / sqrt(amp);
            for (int j = 0; j <= end; j++) G[j] *= amp, F[j] *= amp;
            for (int k = 0; k < a->shells; k++)
                for (int c = 0; c < 3; c++)
                    if (to[k][c] == q && e < 80 * edge0[k]) {
                        double x = 0;
                        for (int j = 0; j <= last[k]; j++) x += (a->sh[k].G[j] * G[j] + a->sh[k].F[j] * F[j]) * g->r[j] * g->rt[j];
                        R[k][c][i] = x * g->dt * pow(e + edge0[k], (4.5 + a->sh[k].l) / 2);      /* tends to a constant at high energies */
                    }
        }
    }
    double free_ = 0, dl = log(1e6 / .02) / (NEPS - 1);
    for (int k = 0; k < a->shells; k++) {
        Shell *s = &a->sh[k];
        double got[NG] = {0}, total = 0, b = edge0[k];
        int m = 0;
        while (m < NEPS && eps[m] < 80 * b) m++;
        for (int c = 0; c < 3; c++) {
            int q = to[k][c], l = q > 0 ? q : -q - 1;
            if (!q || l > 4) continue;
            double t = top[q + KM] < -.5 / 100. ? top[q + KM] : -.5 / 100., nq = 1 / sqrt(-2 * t) + .5, from = b - .5 / (nq * nq);   /* the lines join the continuum */
            for (int i = 0; i < NG; i++) {
                double x0 = fmax(edges[i] / HARTREE, from), x1 = edges[i + 1] / HARTREE;
                if (x1 <= x0) continue;
                /* steps that grow with the distance from the edge, where resonances sit */
                double y0 = log(x0 - from + .02), dy = log(x1 - from + .02) - y0;
                int parts = 1 + (int)(dy / .04);
                for (int p = 0; p < parts; p++) {
                    double d = exp(y0 + dy * (p + .5) / parts), w = d - .02 + from, e = fmax(w - b, eps[0]), x = log(e / eps[0]) / dl;
                    double M = x >= m - 1 ? R[k][c][m - 1] : cubic(R[k][c], m, x);
                    got[i] += d * dy / parts * 2. / 3 * w * s->occ * angular(s->kappa, q) * M * M * pow(w, -4.5 - s->l);
                }
            }
        }
        for (int i = 0; i < NG; i++) total += got[i];
        double want = sums[k] - found[k], scale = want / total;
        if (verbose) printf("Z %d %d%c%+d occ %.2f edge %.1f eV: full %.3f lines %.3f continuum %.3f wanted %.3f, scale %.3f\n", Z, s->n, "spdf"[s->l], s->kappa,
                                      s->occ, b * HARTREE, s->occ - sums[k], found[k], total, want, scale);
        if (s->outer) free_ += sums[k];
        for (int i = 0; i < NG; i++) (s->outer ? tail : core)[i] += scale * got[i];
    }
    /* lines: high ones into the grid, close ones together */
    qsort(line, lines, sizeof *line, by_energy);
    while (lines && line[lines - 1].e > LINES) {
        Line x = line[--lines];
        int i = 0;
        while (i < NG - 1 && edges[i + 1] <= x.e) i++;
        core[i] += x.s;
    }
    for (;;) {
        int best = -1;
        double least = 1e99;
        for (int i = 0; i + 1 < lines; i++) {
            double d = line[i + 1].e - line[i].e, c = line[i].s * line[i + 1].s / (line[i].s + line[i + 1].s) * d * d;
            if (d < .05) c = 0;
            if (c < least) least = c, best = i;
        }
        if (best < 0 || (lines <= NL && least > 0)) break;
        Line *x = line + best;
        x->e = (x->e * x->s + x[1].e * x[1].s) / (x->s + x[1].s), x->s += x[1].s;
        memmove(x + 1, x + 2, (--lines - best - 1) * sizeof *x);
    }
    out_free[Z - 1] = free_;
    for (int i = 0; i < NG; i++) out_core[Z - 1][i] = core[i], out_tail[Z - 1][i] = tail[i];
    double sl = 0, sc = 0, st = 0;
    for (int i = 0; i < lines; i++) out_lines[Z - 1][i][0] = line[i].e, out_lines[Z - 1][i][1] = line[i].s, sl += line[i].s;
    for (int i = 0; i < NG; i++) sc += core[i], st += tail[i];
    printf("%d free %.2f (continuum %.2f), lines %.2f (%d), others %.2f, together %.3f\n", Z, free_, st, sl, lines, sc, free_ + sl + sc);
    fflush(stdout);
}

/* ---------------------------------------------------------------- all atoms */

static int left = NZ;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void *work(void *unused) {
    (void)unused;
    double *mem = calloc((size_t)NMAX * (20 + 2 * SUBMAX), sizeof *mem);
    Atom *a = calloc(1, sizeof *a);
    a->D = mem, a->vst = mem + NMAX, a->f.v = mem + 2 * NMAX, a->f.vg[0] = mem + 3 * NMAX, a->f.vg[1] = mem + 4 * NMAX;
    a->f.s = malloc(NMAX * sizeof(Step));
    for (int k = 0; k < SUBMAX; k++) a->sh[k].G = mem + (20 + 2 * k) * NMAX, a->sh[k].F = mem + (21 + 2 * k) * NMAX;
    for (;;) {
        pthread_mutex_lock(&lock);
        a->Z = left > 0 ? left-- : 0;                             /* the long ones first */
        pthread_mutex_unlock(&lock);
        if (!a->Z) return 0;
        if (!atom_solve(a, .8, mem + 5 * NMAX)) exit(1);
        elastic(a, mem + 5 * NMAX);
        if (!atom_solve(a, 1, mem + 5 * NMAX)) exit(1);
        absorption(a, mem + 5 * NMAX);
    }
}

int main(int argc, char **argv) {
    int threads = argc > 2 ? atoi(argv[2]) : 5;
    verbose = argc > 3;
    grid_make(&wide, 1e-6, 20, .01, 300);
    grid_make(&fine, 1e-6, 1.2, .006, 25);
    for (int i = 0; i < NE; i++) energies[i] = E_LOW * pow(E_HIGH / E_LOW, i / (NE - 1.));
    /* angles: equal steps of ln(1 + angle / .05 degrees) + angle / 40 degrees */
    double span = log(1 + 180 / .05) + 180 / 40.;
    for (int i = 0; i < NA; i++) {
        double x = span * i / (NA - 1), lo = 0, hi = 180;
        for (int k = 0; k < 80; k++) { double m = (lo + hi) / 2; if (log(1 + m / .05) + m / 40 < x) lo = m; else hi = m; }
        mus[i] = pow(sin((lo + hi) / 2 * PI / 360), 2);
    }
    mus[0] = 0, mus[NA - 1] = 1;
    for (int i = 0; i <= NLOW; i++) edges[i] = .05 + .4 * i;
    for (int i = 1; i <= NHIGH; i++) edges[NLOW + i] = edges[NLOW] * pow(1e6 / edges[NLOW], (double)i / NHIGH);
    pthread_t t[64];
    for (int i = 0; i < threads; i++) pthread_create(&t[i], 0, work, 0);
    for (int i = 0; i < threads; i++) pthread_join(t[i], 0);
    FILE *f = fopen(argc > 1 ? argv[1] : "atoms.bin", "wb");
    if (!f) { perror("output"); return 1; }
    uint32_t head[6] = {0x31544145, NZ, NE, NA, NG, NL};
    fwrite(head, 4, 6, f);
    for (int i = 0; i < NE; i++) { float x = energies[i]; fwrite(&x, 4, 1, f); }
    for (int i = 0; i < NA; i++) { float x = mus[i]; fwrite(&x, 4, 1, f); }
    for (int i = 0; i <= NG; i++) { float x = edges[i]; fwrite(&x, 4, 1, f); }
    fwrite(out_free, 4, NZ, f);
    for (int z = 0; z < NZ; z++) fwrite(&out_lo[z], 4, 1, f), fwrite(&out_hi[z], 4, 1, f), fwrite(out_q[z], sizeof out_q[z], 1, f);
    for (int z = 0; z < NZ; z++) fwrite(out_core[z], sizeof out_core[z], 1, f), fwrite(out_tail[z], sizeof out_tail[z], 1, f);
    fwrite(out_lines, sizeof out_lines, 1, f);
    return fclose(f);
}
