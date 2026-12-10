# Live RL trace replay handoff

- `requests.jsonl`: chronological model tool requests, exact stateful prefix keys,
  parent keys, epoch/phase/policy version, output sizes and measured cost provenance.
- `snapshots.jsonl`: actual admitted snapshots, attached prefixes, availability time,
  creation cost and archive size. Imported-image physical storage is unknown.
- `restores.jsonl`: real restore timings and state-check outcomes.
- `manifest.json`: counts and limitations. Raw events and weight-update evidence
  remain in the parent run folder.

Replay the same ordered requests under each policy and memory budget. Keep result
entries and sandbox snapshots distinct. A result hit can return an observation
without a sandbox; a later miss must restore a retained ancestor or re-execute
the missing prefix. Respect snapshot availability and state dependencies.

Use `execution_cost_ms` for a command's estimated re-execution cost, with its
measurement provenance. `observed_request_ms` is the original live request latency,
including cache/backend work: do not use it as uncached compute cost, or add it to
its own components. Missing snapshot/cost measurements are unknown, not zero.
Result bytes exclude graph/allocator overhead; archive bytes are not total image
storage. Declare the accounting model and budget units used in comparisons.

Report result hits, environment restores, executions/replayed ancestors, creation
cost, restore cost, retained bytes and estimated total tool time separately. State
whether evaluation requests are included. Filter by epoch/policy version to study
reuse as weights change; a skipped update does not create a new policy version.

This is one live-cache collection with two deliberately shared-prefix workloads,
not separate RL training runs under LRU/LFU or a measured uncached speedup. Static
replay assumes cached results preserve outputs and does not model changes to the
model's future decisions or training dynamics under a different cache policy.
