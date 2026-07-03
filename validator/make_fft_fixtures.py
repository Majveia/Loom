#!/usr/bin/env python3
"""
the loom — fft/texture fixtures
===============================

companion to make_fixtures.py. that file emits the cosmological
background fixtures (white-noise field, kdk coefficients, growth
tables, acceptance numbers). this file emits the fft-path fixtures:
golden intermediate arrays the fragment shaders must reproduce,
texel-for-texel, at a shader-sized grid (N = 32).

each fixture is one checkpoint in the gpu pipeline; the shader reads
the same input and must match the output to the float32 tolerance in
the manifest. numbers here come from stockham_reference.py, which is
validated pass-for-pass against loom_validator.py.

stages:
  f00  ic delta field       (deposit target)
  f01  packed texture       (layout check, re/im planes)
  f02  fft after 1 x-pass    (single butterfly)
  f03  fft forward, full     (all passes, all axes, natural order)
  f04  poisson phi           (green multiply + inverse)
  f05  pm force, one step    (full pipeline; the gpu's real job)
"""

import json, os
import numpy as np
import loom_validator as lv
import stockham_reference as sr

OUT = "/mnt/user-data/outputs/loom/fixtures"
N, Tx, L, SEED, A_TEST = 32, 8, 250.0, 108, 0.5


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cosmo = lv.Cosmology()
    grid = lv.Grid(N, L)
    lay = sr.Layout(N, Tx)
    man = {"grid": N, "tiles_x": Tx, "tex_w": lay.W, "tex_h": lay.H,
           "box_mpc_h": L, "a_test": A_TEST, "seed": SEED,
           "layout": "u = x + N*(z%Tx); v = y + N*(z//Tx)",
           "fft": "stockham radix-2 gather, unscaled; 1/N^3 folded in green",
           "butterfly": "t=c%s; e=(c//s)*(s//2)+(t%(s//2)); "
                        "out[c]=in[e]+W*in[e+N/2]; W=exp(sign*2pi*i*t/s)",
           "fixtures": []}

    def save(tag, arr, tol, note):
        arr = np.ascontiguousarray(arr.astype(np.float32))
        np.save(os.path.join(OUT, f"{tag}.npy"), arr)
        man["fixtures"].append(dict(tag=tag, file=f"{tag}.npy",
                                    shape=list(arr.shape), rel_tol=tol,
                                    note=note))
        print(f"  {tag}.npy  {str(arr.shape):18s} tol {tol:.0e}  {note}")

    a_i = 1.0 / 51.0
    pos, _, _ = lv.make_ics(cosmo, grid, a_i, SEED)
    rho = lv.deposit(lv.cic_geometry(pos, N, L), N)
    delta = rho / rho.mean() - 1.0
    save("f00_delta_ic", delta, 1e-4,
         "cic density contrast at z=50; deposit target")

    fld = rng.standard_normal((N, N, N)); fld -= fld.mean()
    packed = lay.pack(fld.astype(np.complex128))
    save("f01_packed", np.stack([packed.real, packed.imag], -1), 1e-6,
         "field packed to tiled texture (re, im planes)")

    p1 = sr.tex_pass(packed.astype(np.complex128), lay, 0, 2, -1)
    save("f02_xpass_s2", np.stack([p1.real, p1.imag], -1), 1e-5,
         "one stockham butterfly: axis 0, s=2, forward")

    fwd_f32 = lay.unpack(sr.fft3d_tex(lay.pack(fld.astype(np.complex64)),
                                      lay, -1, np.complex64))
    tol03 = sr.rel(fwd_f32, np.fft.fftn(fld)) * 5 + 1e-6
    fwd = lay.unpack(sr.fft3d_tex(packed, lay, -1))
    save("f03_fft_fwd", np.stack([fwd.real, fwd.imag], -1), tol03,
         "full forward transform, all axes, natural order")

    phi = sr.poisson_tex(delta, lay, cosmo, A_TEST, L)
    save("f04_phi", phi, 5e-4, f"potential at a={A_TEST} via texture path")

    ppos = rng.uniform(0.0, L, (1024, 3)).astype(np.float64)
    np.save(os.path.join(OUT, "f05_pos_in.npy"), ppos.astype(np.float32))
    man["fixtures"].append(dict(tag="f05_pos_in", file="f05_pos_in.npy",
                                shape=[1024, 3], rel_tol=0.0,
                                note="particle positions for stage f05"))
    acc = sr.pm_accel_texfft(ppos, A_TEST, cosmo, grid, lay)
    save("f05_acc_out", acc, 1e-3,
         "cic->fft->poisson->grad->cic acceleration; in f05_pos_in.npy")

    acc_val = lv.pm_accel(ppos, A_TEST, cosmo, grid)[0]
    man["self_check"] = dict(
        force_rel_vs_validator=float(sr.rel(acc, acc_val)),
        fft_float32_rel=float(sr.rel(fwd_f32, np.fft.fftn(fld))))
    with open(os.path.join(OUT, "fft_manifest.json"), "w") as fh:
        json.dump(man, fh, indent=2)
    print(f"\nself-check: texture force vs validator = "
          f"{man['self_check']['force_rel_vs_validator']:.2e}")
    print(f"wrote {len(man['fixtures'])} fft fixtures + fft_manifest.json")
    print("== DONE ==")


if __name__ == "__main__":
    main()
