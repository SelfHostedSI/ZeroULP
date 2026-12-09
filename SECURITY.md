# Security Policy

## Scope

ZeroULP is a verification toolkit. The parts that touch the outside world are:

* `zeroulp.verify`, which sends requests to endpoints **you** name. It uses plain HTTP(S) from the Python standard
  library and never contacts anything else, except an RFC 3161 time-stamp authority **only if you pass
  `--timestamp`**. In that case exactly 69 bytes are sent: a time-stamp request holding the 32-byte SHA-256 of the
  report, a random nonce and two flags. No prompt, output, model name or host name is included.
* `zeroulp.nax_kernels` and `nax_atlas/probe_nax_layout.py`, which compile and run small Metal kernels on your GPU.

Treat the output of any inference server as untrusted data. Reports contain your prompts in clear text; review them
before you share a report publicly.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem. Use a private GitHub Security Advisory on this repository.

Include what you found, how to reproduce it and the affected version. We aim to acknowledge reports within 7 days.

## Supported versions

Only the latest release on the default branch receives fixes.

## Not a vulnerability

A *determinism or proof claim that turns out to be wrong* is a scientific bug, not a security issue. Please report it
as a normal public issue with the raw output attached. We want those.
