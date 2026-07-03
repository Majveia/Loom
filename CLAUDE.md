# the loom — CLAUDE.md

## what this is

a browser-based ΛCDM cosmological n-body simulation: the cosmic web grown
live from real Planck 2018 initial conditions. gaussian random field →
zel'dovich displacement at z = 50 → particle-mesh gravity in comoving
coordinates → kick-drift-kick through thirteen billion years. the primary
control is a time scrubber dragging redshift from smooth beginning to now.

**nothing is drawn. everything is grown.**

this is a piece in the reliquary series (majveia). it is also a real
simulation — the physics is validated, and stays validated.

## current state

two gates cleared, both the same way — modeled in numpy, inspected,
checked against theory, *before* any GPU code.

- **gate 1 — physics.** `validator/loom_validator.py`, the CPU ground
  truth. numpy particle-mesh pipeline, **34/34 structural checks passing**
  at 128³ / 2,097,152 particles / 250 mpc/h / 200 steps. see
  `validator/report.txt`.
- **gate 2 — the FFT.** `validator/stockham_reference.py` models the
  *exact* transform the shaders will run: Stockham radix-2, gather form,
  on the tiled 2D texture layout, every texel index computed as GLSL
  will compute it. **19/19 checks passing**; the full PM force through
  the texture path matches the validator at 4×10⁻¹⁶, and float32 error
  at 32³ is 1.4×10⁻⁷ (≈1000× inside budget). see
  `validator/stockham_report.txt`. this is the proof the shader math is
  correct before the shader exists.
- `fixtures/` — two layers of machine-readable handoff:
  - background: `white_128_seed108.bin` (the exact white-noise field),
    `expected.json` (acceptance numbers, KDK coefficients, cosmology
    tables, linear P(k) shells).
  - FFT path: `f0*.npy` + `fft_manifest.json` — golden intermediate
    arrays at every pipeline stage (deposit → pack → one butterfly →
    full FFT → Poisson → force), each with a float32 tolerance. the
    shaders must match these texel-for-texel, brought up in order.
- reference renders in `validator/` — `the_weave.png` (montage z 50→0),
  `web_z0.png` (dark parity target), `web_z0_light.png` (light-mode
  engraving target), `growth_check.png`, `pk_evolution.png`.
- **next: the GLSL.** the shaders do not exist yet. that is this repo's
  work. the hard thinking is done and checked — the shaders are a
  translation of code that already passes.
- read `HANDOFF.md` before writing any code.

## non-negotiables

1. **the validator is truth.** any change to physics, integrator, IC
   recipe, or measurement must be mirrored in `loom_validator.py` and
   re-validated (`python3 loom_validator.py --quick` while iterating;
   full run before release; supports `--resume --maxwall N` for
   time-sliced execution). the shader replicates the validator
   pass-for-pass — never the other way around.
2. **validation gates before visual work.** the port proceeds through the
   numbered gates in HANDOFF.md. no gate skipped, no gate weakened. a
   dev-mode check harness (`?dev=1`) must print its own numbered
   PASS/FAIL table in the reliquary voice, mirroring the validator's
   report format.
3. **always integrate, never interpolate imagery.** scrubbing time means
   re-running the integrator (from cached checkpoint states), never
   cross-fading stored frames. the piece's honesty is the piece.
4. **ship a single file.** dev harness may be modular, but the final
   artifact is one self-contained `loom.html`. no build step, no external
   assets except google fonts (Instrument Serif, Geist, Geist Mono);
   embed the white-noise fixture only if small enough, otherwise generate
   ICs from an in-shader hash RNG (statistical validation mode).
5. **dual theme is mandatory**, switched by `prefers-color-scheme` as the
   single source of truth, passed to shaders as a `uTheme` uniform. one
   simulation, two renderings.

## reliquary design system (authoritative for this piece)

the loom is the series' first non-raymarched piece — particles and FFTs,
not SDFs. the renderer conventions adapt; everything else applies exactly.

- **renderer**: WebGL2 + raw GLSL ES 3.00 fragment shaders, single
  full-screen triangle per pass, ping-pong FBOs. canvas sized to
  devicePixelRatio (cap ~2) × quality scale. quality scale here maps to
  mesh size: 128³ desktop, 64³ mobile fallback.
- **palette (terracotta, OLED-native)**: accent terracotta `#D97757`
  (deep `#B85A3D`). dark = pure `#000` OLED void in both CSS `--bg` and
  shader (empty space → vec3(0.0)); ink `#F2EFE4`, ink-soft `#B0AEA5`.
  light = cream `#FAF9F5`, paper `#F2EFE4` (radial vignette → `#EFE9DB`),
  ink `#2A2724`, ink-soft `#5C564E`.
- **warm emission ramp (9 stops)**: `#030200 #180A05 #421D11 #823620
  #B85A3D #D97757 #F0A064 #FFD8A2 #FFF3DC`. light-mode ink/pigment ramp:
  `#241208 #7A3420 #B85A3D #D97757 #E89A77`.
- **dual rendering**: dark = luminous emissive web in void, exposure
  tonemap `1 − exp(−1.32·c)` + gamma 2.2 (NOT ACES); light = the same
  density as terracotta pigment-on-paper, reflective ink ramp, no
  emissive bloom (parity target: `web_z0_light.png`). sub-perceptible
  dither (±1/255) to kill banding — structural, not decorative. no
  starfields, no extra void decoration: the web is the only light.
- **type**: Instrument Serif (display, lowercase, accent word + italic
  terracotta trailing period), Geist (body), Geist Mono (uppercase
  letter-spaced labels).
- **voice**: lowercase, contemplative serif-italic captions;
  cosmic/threshold/liminal register. captions carry real numbers
  (z, Gyr, mpc/h) — the poetry is that the numbers are true.
- **motif**: ✻ asterisk-star glyph as the single persistent "alive" mark —
  slow ~26 s rotation, terracotta, never fades.
- **reveal + immersion**: word-cascade reveal (each word blur(7px) +
  translateY → clear, staggered ~0.05 s). all intro chrome reveals once
  then fully fades after ~4 s, leaving only the web, the scrubber's
  minimal trace, and the spinning ✻. no persistent hints, no footer.
- **interaction**: delta-based rotation (globe model, not absolute
  joystick), inertia (decay ~0.88/frame), gentle auto-spin only after
  inertia fully fades; pitch clamped ~±83°. zoom = scroll-wheel +
  two-finger pinch, eased; transient terracotta zoom pill fades ~0.95 s.
  setPointerCapture; pinch freezes rotate, single remaining finger
  resumes seamlessly. the time scrubber is this piece's primary axis and
  must feel like the same family: eased, inertial, honest.
- **idle life**: an idle "alive" envelope drives a slow tidal breathing
  (here: emission gain / exposure), breathing when still, calming when
  touched.
- **accessibility**: respect `prefers-reduced-motion` (flatten autonomous
  motion but keep user-driven scrub/zoom). mobile: constrain/ellipsize
  diagnostic labels; honor safe-area insets.

## repo layout

```
loom/
  CLAUDE.md            this file
  HANDOFF.md           technical brief — read before coding
  validator/
    loom_validator.py     gate 1 — CPU physics, 34/34. the ground truth.
    stockham_reference.py  gate 2 — FFT/texture model, 19/19.
    make_fixtures.py       emits background fixtures
    make_fft_fixtures.py   emits FFT-path fixtures
    report.txt             128³ validation report
    stockham_report.txt    FFT reference report
    *.png                  reference renders (parity targets)
  fixtures/
    white_128_seed108.bin  exact white-noise field (seed the GPU from this)
    expected.json          acceptance numbers, KDK coeffs, cosmo tables
    f0*.npy                golden FFT-path intermediates (N=32)
    fft_manifest.json      fixture shapes + float32 tolerances
  web/
    dev/               modular dev harness + check overlay (?dev=1)
    loom.html          the shipped single-file piece
```

## working agreements

- physics edits → mirror in validator → `--quick` re-run → paste the
  verdict line into the commit message.
- gates are commits: one gate passing = one commit, message
  `gate N: <name> — PASS <detail>`.
- js does float64 (coefficients, growth tables, E/D/f) — shaders never
  integrate background cosmology. consume `expected.json:schedule`
  directly during bring-up.
- when in doubt about a convention (fft normalization, wrap, weights),
  the validator source is the spec. read it, don't re-derive.
