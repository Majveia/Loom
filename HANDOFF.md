# the loom — HANDOFF.md

technical brief for the webgl2 port. the CPU validator
(`validator/loom_validator.py`, 34/34) is the authoritative spec; this
document is its map. read top to bottom once before writing code.

> **status — two gates cleared before any GLSL.**
> gate 1 (physics): `loom_validator.py`, 34/34 at 128³.
> gate 2 (the FFT): `validator/stockham_reference.py`, **19/19** — a
> NumPy model of the *exact* Stockham transform the shaders will run
> (gather form, tiled texture, GLSL-style texel index math). the full
> PM force through the texture path matches the validator at 4×10⁻¹⁶;
> float32 error at 32³ is 1.4×10⁻⁷, ~1000× inside budget.
>
> because of gate 2, the FFT/texture path now has **golden fixtures**:
> `fixtures/f0*.npy` + `fft_manifest.json`, one array per pipeline stage
> (deposit → pack → one butterfly → full FFT → Poisson → force), each
> with a float32 tolerance. the shaders are verified against these,
> stage by stage, in order. §6 says which fixture proves which gate.
>
> the canonical butterfly is in `stockham_reference.py:tex_pass` — port
> that. (the `Ns`/`b`/`r` sketch in §3 below is an earlier notation for
> the same radix-2 transform; where they differ, the reference wins.)

---

## 1. physics spec (the port must match this exactly)

**units.** comoving lengths in Mpc/h. time unit 1/H0, i.e. H0 = 1.
canonical momentum p = a² dx/dt. all positions live in [0, L), L = 250.

**equations of motion** (a is the integration variable):

```
dx/da   =  p / (a³ E(a))            E(a) = sqrt(Ωm/a³ + ΩΛ)
dp/da   = −∇Φ / (a E(a))
∇²Φ     =  (3/2) Ωm δ / a           (comoving poisson, H0=1)
```

**cosmology.** planck 2018: Ωm 0.3111, ΩΛ 0.6889, h 0.6766, Ωb 0.049,
ns 0.9665, σ8 0.8102, T_cmb 2.7255. growth factor
D(a) ∝ E(a) ∫₀ᵃ da′/(a′E)³ normalized D(1)=1; growth rate f = dlnD/dlna.
D(z=50) = 0.024960, f(z=50) = 0.999996. tables in
`fixtures/expected.json:cosmo_tables` — consume, don't re-derive, during
bring-up.

**power spectrum.** eisenstein–hu 1998 zero-baryon shape fit (see
`Cosmology.T_nw` — the exact constants matter), P(k) = A kⁿˢ T(k)²,
A fixed by σ8 through the top-hat integral. linear P at the measurement
shells is exported in `expected.json:plin_shells`.

**initial conditions** (z = 50, a_i = 1/51, seed 108):

1. white noise w ~ N(0,1) per cell, 128³. the exact field is
   `fixtures/white_128_seed108.bin` (float32, C-order [i][j][k]).
2. δ̂₀ = FFT(w) · sqrt(P(k)/V_cell), DC mode zeroed. this is the z=0
   linear field in numpy's unnormalized-forward convention
   (⟨|FFT(w)|²⟩ = N³; measured P = V·|δ̂|²/N⁶).
3. zel'dovich: Ψ̂ = i k/k² · δ̂₀ (so ∇·Ψ = −δ₀). three inverse FFTs.
4. particles at lattice corners q; x = (q + D_i Ψ) mod L;
   p = a_i² E(a_i) f(a_i) D_i · Ψ.
   per-axis Ψ rms = 5.395 Mpc/h; max |D_i Ψ| = 0.71 < cell 1.953.

**pm force step** (one evaluation per KDK step):

1. CIC deposit of unit-mass particles → ρ; δ = ρ/ρ̄ − 1.
2. forward FFT; Φ̂ = −(1.5 Ωm/a) δ̂ / k², DC zeroed. k² is the *exact*
   spectral k² from integer modes (kf·m, m signed fftfreq-style), not a
   finite-difference green's function.
3. inverse FFT → φ; force by **central finite difference in real space**:
   accⱼ = (φ[i−1] − φ[i+1]) / (2·cell) along each axis, periodic wrap.
   do NOT use spectral ik differentiation — the validated force kernel is
   spectral-poisson × FD-gradient, effective −i·sin(k·cell)/cell.
4. CIC gather of acc at particle positions using the **identical
   geometry** (same 8 cells, same weights) as the deposit. same-kernel
   scatter/gather + antisymmetric difference = exact momentum
   conservation (2×10⁻¹⁵ over 200 steps in f64).

**integrator.** KDK leapfrog, 200 steps log-spaced in a from 1/51 to 1
(Δln a = 0.0197), a_mid = sqrt(a₀a₁). coefficients are integrals, not
point evaluations:

```
kick½  : ∫ da/(a E)    over [a₀, a_mid] and [a_mid, a₁]
drift  : ∫ da/(a³ E)   over [a₀, a₁]
```

all 200×3 coefficients precomputed in float64:
`expected.json:schedule.{avals, kick_half_1, kick_half_2, drift}`.
consume directly; never integrate in-shader. positions wrap mod L after
each drift. force is evaluated once per step (at the drifted position);
the second half-kick's acc is reused as the next step's first half-kick.

**measurement** (for the in-browser check harness): δ̂ from deposited ρ,
deconvolve CIC by dividing the field by ∏ᵢ sinc²(π nᵢ/N); shell index =
round(|k|/kf); average |δ̂|²·V/N⁶ with hermitian weights if using a real
transform (full complex FFT on GPU → all modes weight 1, DC excluded).

---

## 2. acceptance targets

from the validated 128³ run (all in `expected.json:acceptance`):

| gate quantity | value |
|---|---|
| growth amplitude √⟨P(a)/P(a_i)⟩, k ≤ 0.08, at z = 20.1 / 10 / 5 / 2 / 1 / 0.5 / 0 | 2.416 / 4.607 / 8.426 / 16.431 / 23.868 / 29.724 / 38.367 |
| linear-theory D(a)/D(a_i) at same z | 2.422 / 4.633 / 8.508 / 16.719 / 24.469 / 30.677 / 40.063 |
| IC spectrum vs D_i²·P_lin, band mean, k ≤ 0.3 | 0.9793 |
| nonlinear boost over linear, k ∈ [0.15, 0.48], z=0 | ×1.54 |
| max 1+δ at z = 0 | 439 |

float32 + fixture ICs: expect the growth column within ~2% at z ≥ 5,
~4% by z = 0; momentum conservation ~1e-5 (additive-blend order is
nondeterministic); same-mode ratios cancel realization variance, so
these are tight, honest targets. with in-shader RNG instead of the
fixture, per-mode comparison is invalid — use statistical tolerances
(band means ±5%, growth ratios unchanged since they self-cancel).

---

## 3. webgl2 architecture

**required extensions**: `EXT_color_buffer_float` (render to 32F),
`EXT_float_blend` (additive blend into 32F — the deposit pass).
fallback if float-blend is missing (older mobile): deposit into RGBA16F
(max density ~440 with sub-unity weights is far inside fp16 range;
precision loss acceptable at the 64³ mobile tier).

**grid packing.** 128³ complex field in one RG32F texture, 128 z-slices
tiled 16×8 → **2048×1024**. addressing:

```
cell (i,j,k)  →  texel u = (k % 16)·128 + i,  v = (k ⁄ 16)·128 + j
texel (u,v)   →  i = u % 128, j = v % 128, k = (v ⁄ 128)·16 + (u ⁄ 128)
```

FFT along x and y stays inside a tile; along z it gathers across tiles —
pure index math either way. FD-gradient neighbors wrap: ±1 in x/y wraps
inside the tile, ±1 in z is the adjacent tile with k wrapping 127↔0.

**particle textures.** 2,097,152 particles = exactly one 2048×1024
texture. three RGBA32F ping-pong pairs: position (xyz), momentum (xyz),
acceleration (xyz). MRT (`drawBuffers`) lets the kick pass write momentum
and cached acceleration together.

**pass graph per step** (~47 passes):

1. **kick½** — fragment pass over particle textures; mom += acc·K₁.
2. **drift** — pos = fract((pos + mom·Dr)/L)·L.
3. **deposit** — gl.POINTS, Np vertices × 8 instances
   (gl_InstanceID = CIC offset). vertex shader: texelFetch position by
   gl_VertexID, compute cell + fractional weights, apply instance
   offset (wrapped), emit point at the target cell's tiled texel center
   (`ndc = ((texel+0.5)/size)·2−1`, gl_PointSize = 1), pass weight;
   fragment writes weight with additive blending. → ρ texture.
4. **forward FFT** — 7 stockham passes × 3 axes = 21.
5. **poisson** — one pass: Φ̂ = −(1.5Ωm/a)/k² · δ̂, DC texel → 0.
   (compute δ̂ from ρ̂ in this pass: δ̂ = ρ̂/ρ̄ with DC handling — or
   normalize during deposit; match the validator: δ = ρ/mean(ρ) − 1,
   whose FFT is ρ̂/ρ̄ with DC zeroed. fold the inverse-FFT 1/N³ here.)
6. **inverse FFT** — 21 passes, conjugate twiddles.
7. **gradient** — one pass over the φ texture → RGB force texture via
   central differences with tiled wrap.
8. **kick½ + cache acc** — sample force with 8 texelFetches × CIC
   weights (recomputed identically from position); mom += acc·K₂;
   MRT-write (mom, acc).

**stockham radix-2, gather form** (per-fragment, output index o along
the active axis, length N = 128, stage t = 0…6, Ns = 2ᵗ):

```
r = o mod Ns
b = (o / Ns) mod 2            // butterfly sign
j = (o / (2·Ns))·Ns + r       // first input index
w = exp(−2πi · r / (2·Ns))    // conjugate for inverse
out = X[j] + (b ? −1 : +1) · w · X[j + N/2]
```

natural-order output after 7 stages, no bit-reversal, no butterfly
texture — indices are computed in-shader from o. unit-test this against
a JS reference DFT before anything touches 3D (gate 1).

**IC generation on GPU**: upload white.bin → forward FFT → multiply
sqrt(P(k)/V_cell) (P via a 1D LUT texture or the EH formula in-shader;
LUT is safer) → three inverse FFTs with the ik/k² factor → init particle
textures. production build may swap the fixture for a hash RNG
(pcg3d + box–muller) — then statistical validation only.

**JS owns float64**: E, D, f, kick/drift coefficients, t(a) for the Gyr
caption (t(a) = (9.778/h Gyr)·∫₀ᵃ da′/(a′E); age ≈ 13.8 Gyr at a=1).

**budget.** ~47 passes over 2048×1024 ≈ 10⁸ texel writes + 16.8M point
vertices per step → expect 1–3 steps/frame on desktop. full 200-step
fast-forward in a few seconds; that is the intro. mobile tier: 64³
(512×512 tiles 8×8), 120 steps, same code paths.

---

## 4. gotchas (each of these cost something once)

- signed integer modes: m = idx < N/2 ? idx : idx − N; k = kf·m. the DC
  texel is zeroed in *both* the IC shaping and the poisson pass.
- ρ̄ is mean over cells (= Np/Ng³ = 1 here, but compute it — don't bake).
- the deposit's 8 instance-offsets each need their *own* weight
  (product of per-axis f or 1−f); weight varies per instance, computed
  in the vertex shader.
- positions must stay in [0, L): `fract(pos/L)·L`, never `mod` on
  negatives.
- coefficients like a_i²·E·f·D multiply f32 state but are computed in
  f64 JS and passed as uniforms.
- fp32 FFT of 128³: relative error ~1e-5 — fine. loosen the momentum
  check to 1e-5, keep everything else.
- the validator's `--resume --maxwall` slicing exists because
  long-running processes get killed in sandboxes; the same
  checkpoint idea returns in the piece as scrubber state (see §5).
- numpy used rfftn (hermitian half-spectrum); GPU does full complex —
  mathematically identical, but measurement weights differ (no ×2
  hermitian weighting on full spectra).

## 5. the piece (next session's creative pass — direction, not law)

- **scrubber**: dragging z forward steps the integrator; dragging
  backward restores the nearest earlier cached checkpoint and
  fast-forwards. checkpoint = pos+mom texture pair at snapshot epochs.
  memory forces a choice: ~8 checkpoints × 32MB×2 at f32 (512MB, too
  much) vs fp16 *displacement-from-lattice* storage (±16 Mpc/h range,
  ~0.01 Mpc/h worst-case quantization — acceptable) vs fewer f32
  checkpoints. decide during build; principle is fixed: always
  re-integrate, never blend frames.
- **rendering**: two candidates — (a) 3D additive point cloud, orbit +
  zoom per reliquary interaction, warm ramp on velocity or local
  density; (b) the validator's slab projection as a living 2D engraving.
  (a) is the stronger candidate; (b) is the guaranteed-parity fallback
  and the light-mode treatment either way (`web_z0_light.png` is the
  target). comoving frame is the honest frame: the web sharpens rather
  than flees.
- **captions**: z, lookback Gyr, box scale — real numbers, lowercase.
  ✻ persists. intro word-cascade over the fast-forward, chrome fades,
  the universe remains.

## 6. gates (in order; one commit each)

each gate now has a golden fixture to hit — bring them up in this
order, matching the named array within its manifest tolerance. this is
what gate 2 bought: an objective target for every stage, so "does the
shader work" is a numeric comparison, not a judgment call.

1. **1D + single butterfly** — one Stockham pass on the texture matches
   `f02_xpass_s2.npy` (tol 1e-5). also fwd·inv round trip on random
   vectors. the reference: `stockham_reference.py:tex_pass`.
2. **full 3D FFT** — forward transform on the tiled texture matches
   `f03_fft_fwd.npy` (tol ~2e-6). round-trip to 1e-5.
3. **Poisson** — the Green multiply + inverse matches `f04_phi.npy`
   (tol 5e-4). (plane-wave analytic check still welcome as a sanity net.)
4. **deposit + gather** — `f00_delta_ic.npy` (tol 1e-4) proves the
   deposit; unperturbed lattice feels zero force (rms ratio < 1e-6).
5. **full force pipeline** — the whole chain on the fixed particle set
   `f05_pos_in.npy` matches `f05_acc_out.npy` (tol 1e-3). *this is the
   real one* — if it passes, deposit→FFT→Poisson→grad→gather is correct
   end to end. then fixture ICs: IC spectrum band ratio vs D_i²P_lin
   within 3% of 0.9793.
6. **full evolution** — seed from `white_128_seed108.bin`, run z=50→0
   with the `expected.json:schedule` coefficients. growth table within
   tolerance (§2), boost > 1.3, δ_max in [300, 600], momentum < 1e-5.
   render slab parity vs `web_z0.png` by eye.
7. **only now: the piece.** reliquary treatment, scrubber, intro, themes.

gates 1–5 have CPU-side ground truth already generated and checked;
the GPU's job is to reproduce it in float32. gate 6 is the physics
reassembled live. the dev harness prints gates 1–6 as a numbered
PASS/FAIL table at `?dev=1`, in the voice of `validator/report.txt`.

---

*the validator took the universe from mottled noise to 439× overdense
knots with momentum conserved to fifteen decimal places. the shader's
only job is to be worthy of that.*
