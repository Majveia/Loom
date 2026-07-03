#!/usr/bin/env python3
"""
the loom — fixture smoke test
=============================

a small, self-contained check that the shipped handoff fixtures are
internally consistent and that numpy works in this environment. it does
NOT need loom_validator.py (the full gate harness does); it exists so the
session-start hook has something real to validate — proof the web session
can import numpy and read the fixtures before any GLSL is written.

run: python3 tests/test_fixtures.py    (exit 0 = all pass)
"""

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIX = ROOT / "fixtures"


def check(cond, label):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
    if not cond:
        raise AssertionError(label)


def test_expected_json():
    d = json.loads((FIX / "expected.json").read_text())
    for key in ("params", "ic", "acceptance", "schedule",
                "cosmo_tables", "plin_shells"):
        check(key in d, f"expected.json has '{key}'")

    p = d["params"]
    check(p["Ng"] == 128 and p["seed"] == 108, "params: 128^3, seed 108")
    check(p["nsteps"] == 200, "params: 200 integrator steps")

    sched = d["schedule"]
    n = p["nsteps"]
    # avals are the n+1 step boundaries; the coefficients are per-step (n).
    check(len(sched["avals"]) == n + 1, f"schedule.avals has {n + 1} bounds")
    for arr in ("kick_half_1", "kick_half_2", "drift"):
        check(len(sched[arr]) == n, f"schedule.{arr} has {n} entries")

    a = np.asarray(sched["avals"], dtype=np.float64)
    check(bool(np.all(np.diff(a) > 0)), "schedule.avals strictly increasing")
    check(abs(a[0] - p["a_init"]) < 1e-12, "schedule starts at a_init")
    check(abs(a[-1] - 1.0) < 1e-9, "schedule ends at a = 1")

    check(abs(d["ic"]["D_i"] - 0.024960402) < 1e-6, "ic: D(z=50) ~ 0.02496")


def test_fft_manifest():
    m = json.loads((FIX / "fft_manifest.json").read_text())
    check(m["grid"] == 32 and m["tiles_x"] == 8, "manifest: N=32, Tx=8")
    check(m["tex_w"] == 256 and m["tex_h"] == 128, "manifest: 256x128 texture")
    fx = m["fixtures"]
    check(len(fx) == 7, "manifest lists 7 fft-path fixtures")
    check(all(f["rel_tol"] >= 0.0 for f in fx), "all tolerances non-negative")
    sc = m["self_check"]
    check(sc["force_rel_vs_validator"] < 1e-12,
          "self-check: texture force matches validator (f64)")
    check(sc["fft_float32_rel"] < 1e-4,
          "self-check: float32 fft within budget")


def test_numpy_fft_roundtrip():
    rng = np.random.default_rng(108)
    x = rng.standard_normal((8, 8, 8)) + 1j * rng.standard_normal((8, 8, 8))
    rt = np.fft.ifftn(np.fft.fftn(x))
    rel = np.linalg.norm(rt - x) / np.linalg.norm(x)
    check(rel < 1e-12, f"numpy fftn round-trip (rel = {rel:.1e})")


def main():
    print("the loom — fixture smoke test")
    print("-" * 40)
    test_expected_json()
    test_fft_manifest()
    test_numpy_fft_roundtrip()
    print("-" * 40)
    print("verdict: all fixture smoke checks pass")


if __name__ == "__main__":
    main()
