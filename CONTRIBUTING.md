# Contributing to ZeroULP

Thank you for helping. This project lives or dies by its receipts, so the rules are about evidence.

## The one rule

**Every number and every claim must be traceable to a file you can run.** A pull request that adds a result must add
the raw output next to it (JSON from `zeroulp.verify`, `probe_nax_layout.py --json`, or the Lean log).
Counterexamples and negative results are welcome, and often more valuable than passes.

## Setup

```bash
python -B -m unittest discover -s tests -v   # needs only the standard library; GPU tests skip without MLX + Metal
python -B -W error scripts/release_gate.py   # the full gate (needs Lean 4.36.0 and a Metal 4 / NAX GPU)
```

Use `-B` so no `__pycache__` folders appear; the gate fails if it finds any.

## Pull request checklist

1. English only: code, comments, documentation, commit messages.
2. No private paths, host names, personal data or internal project codes. The gate scans for them.
3. `python -B -W error scripts/release_gate.py` ends with `RELEASE GATE: PASS`. If your machine cannot run a step
   (no GPU, no Lean), say so in the PR and run the rest; maintainers will run the missing step.
4. New behaviour comes with a test, including a negative control that must fail when the property is broken.
5. Lean changes: the file must still compile with Lean 4.36.0 using only the core library, every theorem needs a
   `#print axioms` line, and no `sorry`, `axiom`, `native_decide`, `unsafe` or `extern`.
6. Do not weaken a claim's limits to make a result look better. If a limit is real, state it.

## Reporting measurements from other chips

Add `nax_atlas/reports/<chip>-<sdk>.json` with the probe output, plus the self-test output and your `sw_vers`,
Xcode / Command Line Tools and MLX versions. Failures are as welcome as passes.

## Conduct

Be kind, be specific, assume good faith, and argue with evidence. Respectful criticism of this work and respectful
credit to other projects (MLX, TensorFold, llama.cpp and others) are both expected.

## License

By contributing you agree that your contribution is licensed under the Apache License, Version 2.0.
