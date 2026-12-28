# Contributing to ForkFEM

A useful first issue is a small public example where a plausible result should be rejected, or where a restart changes the outcome. Include the expected invariant and enough information to reproduce it. Please use synthetic inputs you can share. Keep research data, private paths, credentials, third-party manuals and proprietary decks out of the repository.

For code changes, document the units and scope, add a positive case and a counterexample, then run the [test suite](docs/verification.md). Device work should explain what remains resident, where samples are taken and how restart equivalence is checked. Keep failed evidence visible. Never relax a tolerance solely to make a failing example pass.

A new interaction must declare whether it changes the queue, advances a simulation or only reviews stored results. Add a permission test. A new backend must demonstrate equivalence on a known case and reject checkpoints it cannot read.

The project is maintained by Carxuan1. Submit only material you have the right to share under the [GNU General Public License, version 3 only](LICENSE) (GPL-3.0-only). Keep relevant copyright notices in place. Do not include third-party binaries or model weights.
