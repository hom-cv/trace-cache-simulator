# TVCache trace replay simulator

CPU-only replay of recorded terminal tool calls, comparing LRU, LFU, cost-aware,
size-aware, and experimental TCG-aware subtree eviction. Uses the actual pinned
TVCache Rust graph through a local adapter; no model, GPU, or container service
is needed to replay the bundled dataset.

## Setup

Install Git, Rust/Cargo, Python 3.10+, and uv. From your terminal:

```sh
git clone --recurse-submodules https://github.com/hom-cv/trace-cache-simulator.git
cd trace-cache-simulator
uv sync --locked
```

If already cloned without submodules: `git submodule update --init --recursive`.
The vendor checkout must remain clean at its pinned commit. The replay entry
point builds the Rust adapter automatically. First setup needs internet access
for Python and Cargo packages.

## Run the bundled experiment

```sh
uv run python tvcache_replay.py data/tb1-full-rl-62763058 \
  --live-measurements --lifecycle-costs data/lifecycle-calibration.json \
  --policies LRU LFU COST SIZE TCG --unit bytes --interval-ms 0 \
  --capacities 0 16384 134217728 268435456 536870912 805306368 1073741824 1610612736 2147483648 8589934592 \
  --detail-capacity 1073741824 --out results/my-run
uv run python epoch_policy_report.py results/my-run
uv run python plot_epoch_lines.py results/my-run
uv run python plot_budget_lines.py results/my-run
uv run python plot_lifecycle_comparison.py results/my-run
```

Outputs: JSON/CSV metrics and PNG/PDF/SVG charts in `results/my-run`.
For a quick smoke test, use `--capacities 0 1073741824` and skip budget plots.

## What is included

- `tvcache_replay.py`: event replay, policy orchestration and cost accounting.
- `tvcache-engine/src/main.rs`: custom eviction policies over the upstream graph.
- `vendor/tvcache-rust`: pinned Git submodule providing graph lookup/insertion,
  snapshot references and reclamation. Upstream license remains in that folder.
- `live_trace.py`, `simulator.py`, `read_only.py`: input loading and helpers.
- `epoch_policy_report.py`, `plot_*`: reporting and figures.
- `tests/`: Python tests; Rust tests are in the engine source.
- `data/`: complete tool-event stream, replay cost exports and CPU calibration.
- `results/live-10epoch-lifecycle`, `results/live-10epoch-tcg`: reference results.
- `TVCACHE.md`: detailed methodology. Older docs and saved provenance contain
  original workspace paths; the commands above use only this repository.

## Interpretation

The bundled run has 485 tool calls over 100 trajectories and 10 epochs, with
four actual model weight updates. It uses two controlled tasks with shared
preparation prefixes. This is not a broad Terminal-Bench evaluation.

Replay compares eviction under the same 18 observed snapshot candidates and
measured cost profiles. Two conflicting-output prefixes are excluded using a
full-trace audit. Budgets charge graph + snapshot archive bytes (plus explicit
policy metadata), not physical RAM. Costs are additive modeled work, not elapsed
RL speedups. Primary plots exclude deferred container/image cleanup; full
lifecycle figures include it. CPU lifecycle calibration estimates GPU-host costs.

TCG is an experimental additive prefix-value heuristic. On this dataset its
hits/work tie COST across the tested budgets; it is not proven better than COST.
See `results/live-10epoch-tcg/README.md` for the formula and limitations.

## Tests

```sh
cargo test --locked --manifest-path tvcache-engine/Cargo.toml
cargo build --locked --manifest-path tvcache-engine/Cargo.toml
uv run python -m unittest discover -s tests
```
