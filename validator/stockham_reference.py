#!/usr/bin/env python3
"""
the loom — stockham reference
=============================

first technical gate of the webgl2 port: a numpy model of the exact
fft the fragment shaders will run. every index computation here is
written the way the shader will write it — integer texel math on a
tiled 2d texture — so that when the glsl exists, it has a ground
truth to match texel-for-texel.

stockham radix-2, gather form. for output coordinate c in [0, N),
pass with output subtransform size s (s = 2, 4, ..., N):

    t = c mod s
    e = floor(c / s) * (s / 2) + (t mod (s / 2))
    out[c] = in[e] + W * in[e + N/2],   W = exp(sign * 2*pi*i * t / s)

sign = -1 forward, +1 inverse. input natural order, output natural
order, no bit reversal — reads ping-pong, writes stay put. exactly
what a fragment shader wants.

normalization convention (the shader's law): inverse passes never
scale. the 1/N^3 lives inside the poisson green multiply. a
standalone inverse must apply 1/N^3 externally.

tiling (production 128^3 -> 2048 x 1024 RG32F = re, im):

    u = x + N * (z mod Tx)          x = u mod N
    v = y + N * (z div Tx)          y = v mod N
                                    z = (v div N) * Tx + (u div N)

methodology: this file passes before any glsl is written.
"""

import numpy as np
import loom_validator as lv


# ------------------------------------------------------------- 1d stockham
def stockham_pass_last_axis(a, s, sign):
    """one gather-form pass along the last axis of (..., N) complex."""
    N = a.shape[-1]
    c = np.arange(N)
    t = c % s
    e = (c // s) * (s // 2) + (t % (s // 2))
    w = np.exp(sign * 2j * np.pi * t / s)
    return a[..., e] + w * a[..., e + N // 2]


def fft1d(x, sign):
    """unscaled stockham fft along the last axis. sign=-1 fwd, +1 inv."""
    a = np.asarray(x, dtype=np.complex128).copy()
    N = a.shape[-1]
    s = 2
    while s <= N:
        a = stockham_pass_last_axis(a, s, sign)
        s *= 2
    return a


# ----------------------------------------------------------- texture layout
class Layout:
    """the tiled 2d texture: one z-slice per N x N tile, Tx tiles across."""

    def __init__(self, N, Tx):
        assert N % Tx == 0 and (N & (N - 1)) == 0
        self.N, self.Tx = N, Tx
        self.Ty = N // Tx
        self.W, self.H = N * Tx, N * self.Ty
        U, V = np.meshgrid(np.arange(self.W), np.arange(self.H))
        self.U, self.V = U, V                      # (H, W) texel coords
        self.X = U % N                             # per-texel cell coords
        self.Y = V % N
        self.Z = (V // N) * Tx + (U // N)

    def uv_of(self, X, Y, Z):
        """the shader's addressing: cell coords -> texel coords."""
        return X + self.N * (Z % self.Tx), Y + self.N * (Z // self.Tx)

    def pack(self, vol):
        return np.ascontiguousarray(vol[self.X, self.Y, self.Z])

    def unpack(self, tex):
        vol = np.empty((self.N,) * 3, tex.dtype)
        vol[self.X, self.Y, self.Z] = tex
        return vol


def tex_pass(tex, lay, axis, s, sign, ctype=np.complex128):
    """one stockham pass along one 3d axis, executed as the fragment
    shader will: for every texel, recover (x,y,z), butterfly the
    active coordinate, map both sources back to texels, gather."""
    N = lay.N
    C = (lay.X, lay.Y, lay.Z)[axis]
    t = C % s
    e = (C // s) * (s // 2) + (t % (s // 2))
    e2 = e + N // 2
    if axis == 0:
        u1, v1 = lay.uv_of(e,  lay.Y, lay.Z)
        u2, v2 = lay.uv_of(e2, lay.Y, lay.Z)
    elif axis == 1:
        u1, v1 = lay.uv_of(lay.X, e,  lay.Z)
        u2, v2 = lay.uv_of(lay.X, e2, lay.Z)
    else:
        u1, v1 = lay.uv_of(lay.X, lay.Y, e)
        u2, v2 = lay.uv_of(lay.X, lay.Y, e2)
    w = np.exp(sign * 2j * np.pi * t / s).astype(ctype)
    return tex[v1, u1] + w * tex[v2, u2]


def fft3d_tex(tex, lay, sign, ctype=np.complex128):
    """full 3d fft on the tiled texture: log2(N) passes per axis."""
    tex = tex.astype(ctype)
    for axis in (0, 1, 2):
        s = 2
        while s <= lay.N:
            tex = tex_pass(tex, lay, axis, s, sign, ctype)
            s *= 2
    return tex


# ------------------------------------------------------- poisson on texture
def green_tex(lay, cosmo, a, L, dtype=np.float64):
    """per-texel green function, inverse-fft norm folded in:
    G(k) = -(3/2) Om / (a k^2) / N^3, G(0) = 0."""
    N = lay.N
    kf = 2.0 * np.pi / L

    def mode(c):
        return np.where(c < N // 2, c, c - N)

    k2 = (kf * mode(lay.X))**2 + (kf * mode(lay.Y))**2 \
        + (kf * mode(lay.Z))**2
    G = np.zeros(k2.shape, dtype)
    nz = k2 > 0
    G[nz] = (-1.5 * cosmo.Om / a) / k2[nz] / float(N)**3
    return G


def poisson_tex(delta_vol, lay, cosmo, a, L, ctype=np.complex128):
    """delta -> phi entirely on the texture path."""
    G = green_tex(lay, cosmo, a, L,
                  np.float32 if ctype == np.complex64 else np.float64)
    dhat = fft3d_tex(lay.pack(delta_vol.astype(ctype)), lay, -1, ctype)
    phit = fft3d_tex(dhat * G, lay, +1, ctype)
    return lay.unpack(phit).real


def pm_accel_texfft(pos, a, cosmo, grid, lay):
    """the validator's force pipeline with the fft swapped for the
    texture path. must match lv.pm_accel to float64 tolerance."""
    pairs = lv.cic_geometry(pos, grid.Ng, grid.L)
    rho = lv.deposit(pairs, grid.Ng)
    delta = rho / rho.mean() - 1.0
    phi = poisson_tex(delta, lay, cosmo, a, grid.L)
    h2 = 2.0 * grid.cell
    acc = np.zeros_like(pos)
    for j in range(3):
        gf = ((np.roll(phi, 1, axis=j) - np.roll(phi, -1, axis=j))
              / h2).ravel()
        for idx, w in pairs:
            acc[:, j] += w * gf[idx]
    return acc


# -------------------------------------------------------------------- checks
def rel(a, b):
    return float(np.linalg.norm(np.ravel(a - b)) /
                 max(np.linalg.norm(np.ravel(b)), 1e-300))


def main():
    rng = np.random.default_rng(108)
    ck = lv.Checks()

    # 1d correctness
    d = np.zeros(16, complex); d[0] = 1.0
    ck.add("impulse -> flat spectrum", rel(fft1d(d, -1), np.ones(16)) < 1e-14)
    o = np.ones(16, complex)
    ex = np.zeros(16, complex); ex[0] = 16.0
    ck.add("dc -> single bin", rel(fft1d(o, -1), ex) < 1e-14)
    for N in (8, 128, 256):
        x = rng.standard_normal(N) + 1j * rng.standard_normal(N)
        ck.add(f"1d matches numpy fft, N = {N}",
               rel(fft1d(x, -1), np.fft.fft(x)) < 1e-12,
               f"rel = {rel(fft1d(x, -1), np.fft.fft(x)):.2e}")
    x = rng.standard_normal(128) + 1j * rng.standard_normal(128)
    ck.add("1d inverse round-trip",
           rel(fft1d(fft1d(x, -1), +1) / 128.0, x) < 1e-13)
    xb = rng.standard_normal((5, 64)) + 1j * rng.standard_normal((5, 64))
    ck.add("batched lines transform independently",
           rel(fft1d(xb, -1), np.fft.fft(xb, axis=-1)) < 1e-12)

    # layout
    lay16 = Layout(16, 4)
    vol = rng.standard_normal((16, 16, 16))
    ck.add("pack/unpack identity", np.array_equal(
        lay16.unpack(lay16.pack(vol)), vol))
    flat = (lay16.V * lay16.W + lay16.U).ravel()
    ck.add("uv <-> xyz bijection covers every texel once",
           np.array_equal(np.sort(flat), np.arange(lay16.H * lay16.W)))

    # tiled 3d fft
    ck.add("tiled 3d fft matches fftn (16^3, real in)",
           rel(lay16.unpack(fft3d_tex(lay16.pack(
               vol.astype(complex)), lay16, -1)), np.fft.fftn(vol)) < 1e-12)
    volc = vol + 1j * rng.standard_normal((16, 16, 16))
    ck.add("tiled 3d fft matches fftn (16^3, complex in)",
           rel(lay16.unpack(fft3d_tex(lay16.pack(volc), lay16, -1)),
               np.fft.fftn(volc)) < 1e-12)
    lay32 = Layout(32, 8)
    v32 = rng.standard_normal((32, 32, 32))
    ck.add("tiled 3d fft matches fftn (32^3)",
           rel(lay32.unpack(fft3d_tex(lay32.pack(
               v32.astype(complex)), lay32, -1)), np.fft.fftn(v32)) < 1e-12)
    rt = lay32.unpack(fft3d_tex(fft3d_tex(lay32.pack(v32.astype(complex)),
                                          lay32, -1), lay32, +1)) / 32.0**3
    ck.add("tiled inverse round-trip (32^3)", rel(rt.real, v32) < 1e-12)
    t1 = fft3d_tex(lay16.pack(volc), lay16, -1)
    t2 = lay16.pack(volc).astype(np.complex128)
    for axis in (2, 0, 1):
        s = 2
        while s <= 16:
            t2 = tex_pass(t2, lay16, axis, s, -1)
            s *= 2
    ck.add("axis order does not matter", rel(t1, t2) < 1e-12)

    # poisson on the texture path
    cosmo = lv.Cosmology()
    L, a = 250.0, 0.5
    delta = vol - vol.mean()
    grid16 = lv.Grid(16, L)
    dh = np.fft.rfftn(delta)
    ph = (-1.5 * cosmo.Om / a) * dh / grid16.k2s
    ph[0, 0, 0] = 0.0
    phi_ref = np.fft.irfftn(ph, s=(16, 16, 16), axes=(0, 1, 2))
    phi_tex = poisson_tex(delta, lay16, cosmo, a, L)
    ck.add("poisson phi matches spectral reference",
           rel(phi_tex, phi_ref) < 1e-12,
           f"rel = {rel(phi_tex, phi_ref):.2e}")
    ck.add("poisson zero-mode removed",
           abs(phi_tex.mean()) / phi_tex.std() < 1e-12)

    # end to end force
    pos = rng.uniform(0.0, L, (512, 3))
    acc_ref = lv.pm_accel(pos, a, cosmo, grid16)[0]
    acc_tex = pm_accel_texfft(pos, a, cosmo, grid16, lay16)
    ck.add("full pm force via texture fft matches validator",
           rel(acc_tex, acc_ref) < 1e-11,
           f"rel = {rel(acc_tex, acc_ref):.2e}")

    # float32 budget — this sets the gpu tolerance for the fixtures
    f32 = lay32.unpack(fft3d_tex(lay32.pack(v32.astype(np.complex64)),
                                 lay32, -1, np.complex64))
    e_fft = rel(f32, np.fft.fftn(v32))
    ck.add("float32 fft error within budget", e_fft < 1e-4,
           f"rel = {e_fft:.2e} (32^3)")
    d32 = v32 - v32.mean()
    g32 = lv.Grid(32, L)
    dh = np.fft.rfftn(d32)
    ph = (-1.5 * cosmo.Om / a) * dh / g32.k2s
    ph[0, 0, 0] = 0.0
    phi_ref32 = np.fft.irfftn(ph, s=(32, 32, 32), axes=(0, 1, 2))
    e_poi = rel(poisson_tex(d32, lay32, cosmo, a, L, np.complex64),
                phi_ref32)
    ck.add("float32 poisson error within budget", e_poi < 5e-4,
           f"rel = {e_poi:.2e} (32^3)")

    lines = ["the loom — stockham reference report", "-" * 64]
    lines += ck.report_lines()
    lines.append("")
    lines.append(f"float32 budgets -> fixture tolerances: "
                 f"fft {e_fft:.1e}, poisson {e_poi:.1e}")
    verdict = (f"verdict: {ck.npass}/{len(ck.rows)} checks pass"
               + (" — cleared to write glsl"
                  if ck.npass == len(ck.rows) else " — NOT cleared"))
    lines.append(verdict)
    report = "\n".join(lines)
    with open("stockham_report.txt", "w") as fh:
        fh.write(report + "\n")
    print(report, flush=True)
    print("== DONE ==", flush=True)


if __name__ == "__main__":
    main()
