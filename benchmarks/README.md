# Benchmarks

Every number in the main README that comes from a measurement is derived from a raw results file. These pages hold the
details; each page names the SHA-256 of the raw file it was derived from, and the `.json` next to it carries the
extracted numbers.

| Page | What it shows | Data |
| --- | --- | --- |
| [Full 64-layer model: Qwen3-32B-4bit](full_model_qwen3_32b.md) | stock MLX drift vs. 0 ULP over all 64 layers, SameText on a real model, honest speed table | [json](full_model_qwen3_32b.json) |
| [AIR-Cert stage B, MLX 0.32.5, live servers](air_cert_stage_b_live_servers.md) | GPU back end FMA / reduction-order witnesses, MLX update check, `zeroulp.verify` against oMLX 0.8.4 and TensorFold 1.3.7 | [json](air_cert_stage_b_live_servers.json) |

Rules for this folder: numbers are copied from the raw measurement, never rounded up; limits are written next to the
number they limit; a result that did not confirm is reported as not confirmed.
