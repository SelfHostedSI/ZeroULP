# AI use in this project

We believe you should know how this repository was made.

* **AI coding assistants and language models were used** to draft and refactor code, tests, documentation and
  proof scripts, and to help review results. The author directed the work, set the claims and takes responsibility
  for the repository.
* **Claims do not rest on AI judgement.** Every proof claim comes from the Lean compiler, not from a model, and the
  hash, self-test and benchmark figures that have a command or raw file in this repository are reproducible with it.
  The exception, stated in the README: the KV-ReplayProof figures from the external 64-layer Qwen3-32B / M5 Ultra
  evaluation run (cache timing, fuzz counts, maintenance and fault campaigns) have no raw file here. Treat them as
  reported by the author and unverified, and tell us if you cannot reproduce them.
* **Machine-checked beats model-checked.** `lean/verify_proofs.py` and `scripts/release_gate.py` are deterministic
  scripts. They contain no model calls.
* **No private data.** The repository contains no personal data, private paths or credentials; the release gate
  scans every text file for them before each release.
* **Your contributions.** You may use AI tools for contributions, but you remain responsible for them. Attach the raw
  evidence for every claim (see CONTRIBUTING.md); unverifiable AI-generated claims will be declined.

If a platform or venue where you want to reuse parts of this project has its own AI-content rules, those rules apply
to your reuse. Please read them first.
