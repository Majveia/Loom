# getting started — the loom

environment setup for Claude Code on the web. the creative and physics
briefs live in `CLAUDE.md` and `HANDOFF.md`; this file is only about
getting the repo to run in a session.

## the session-start hook

`.claude/hooks/session-start.sh` (registered in `.claude/settings.json`)
runs when a web session starts. it installs the one python dependency —
`numpy` — from `requirements.txt`, so the validator, the stockham fft
reference, and the tests all work without manual setup.

it runs **synchronously**: the session waits until deps are ready, which
prevents any race where a tool runs before numpy is installed. it only
does work in the remote (web) environment (`$CLAUDE_CODE_REMOTE`); locally
it is a no-op.

once this is merged to the default branch, every future web session picks
it up automatically.

## running things

```bash
pip install -r requirements.txt      # what the hook does for you
python3 tests/test_fixtures.py       # fixture smoke test (no gpu, no validator)
ruff check .                         # lint (config in ruff.toml)
```

the full physics gates live in the validator and the stockham reference:

```bash
cd validator && python3 stockham_reference.py    # gate 2 — needs loom_validator.py (see below)
```

## files still needed from the prior session

the handoff docs reference ground-truth artifacts that were not part of
the initial upload. they are the CPU truth the GPU port must match, and
are needed to run the validator/reference end to end:

- `validator/loom_validator.py` — gate 1, the authoritative CPU physics
  (34/34). `stockham_reference.py` and `make_fft_fixtures.py` both
  `import loom_validator`, so neither runs until this is present.
- `validator/make_fixtures.py` — emits the background fixtures.
- `fixtures/white_128_seed108.bin` — the exact white-noise IC field.
- `fixtures/f0*.npy` — the golden fft-path intermediates (N=32) named in
  `fft_manifest.json`.
- `validator/*.txt`, `validator/*.png` — reports and parity renders.

drop those into the paths above (they match the layout in `CLAUDE.md`) and
the validator gates become runnable; `requirements.txt` already covers
their dependency (numpy).
