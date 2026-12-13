#![allow(dead_code)]
// Compile the project's actual graph, accounting, reference and fork-EMA code.
#[path = "../../vendor/tvcache-rust/src/tcg/mod.rs"]
mod tcg;
#[path = "../../vendor/tvcache-rust/src/tvcache.rs"]
mod tvcache;
#[path = "../../vendor/tvcache-rust/src/types.rs"]
mod types;
#[path = "../../vendor/tvcache-rust/src/utils.rs"]
mod utils;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use tcg::{Node, ToolCallGraph};

#[derive(Default)]
struct Engine {
    graphs: BTreeMap<String, ToolCallGraph>,
    // Node admission/access sequence; actual Node holds exact-hit/LPM counters.
    touched: BTreeMap<(String, Vec<String>), u64>,
    clock: u64,
    snapshot_bytes: BTreeMap<String, u64>,
    restore_ms: BTreeMap<String, f64>,
    cost_policy: bool,
    sketch: Vec<u16>,
    requests: u64,
}
fn path(v: &Value) -> Vec<String> {
    v["path"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect()
}
fn node_at<'a>(root: &'a mut Node, path: &[String]) -> Option<&'a mut Node> {
    let mut node = root;
    for p in path {
        node = node.children.get_mut(p)?;
    }
    Some(node)
}
fn collect(node: &Node, prefix: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
    let mut keys: Vec<_> = node.children.keys().collect();
    keys.sort();
    for key in keys {
        prefix.push(key.clone());
        out.push(prefix.clone());
        collect(&node.children[key], prefix, out);
        prefix.pop();
    }
}
fn stats(node: &Node) -> (u32, u32, u64, Vec<String>, u64) {
    node.walk_subtcg((0, 0, 0, vec![], 0), &mut |(n, s, b, mut ids, h), x| {
        if let Some(id) = &x.sandbox_id {
            ids.push(id.clone());
        }
        (
            n + 1,
            s + u32::from(x.sandbox_id.is_some()),
            b + x.size_in_bytes as u64,
            ids,
            h + x.number_of_cache_hits + x.number_of_lpm_hits,
        )
    })
}
impl Engine {
    // Fixed deterministic FNV hashes: no future requests or task-specific rules.
    fn sketch_indexes(task: &str, p: &[String]) -> [usize; 4] {
        let key = serde_json::to_vec(&(task, p)).unwrap();
        std::array::from_fn(|row| {
            let mut h = 14695981039346656037u64 ^ (row as u64).wrapping_mul(0x9e3779b97f4a7c15);
            for b in &key {
                h = (h ^ *b as u64).wrapping_mul(1099511628211);
            }
            row * 256 + (h as usize & 255)
        })
    }
    fn frequency(&self, task: &str, p: &[String]) -> u16 {
        if self.sketch.is_empty() {
            return 0;
        }
        Self::sketch_indexes(task, p)
            .iter()
            .map(|i| self.sketch[*i])
            .min()
            .unwrap()
    }
    fn observe(&mut self, task: &str, p: &[String]) {
        if self.sketch.is_empty() {
            return;
        }
        self.requests += 1;
        if self.requests % 1024 == 0 {
            for n in &mut self.sketch {
                *n /= 2;
            }
        }
        for i in Self::sketch_indexes(task, p) {
            self.sketch[i] = self.sketch[i].saturating_add(1);
        }
    }

    fn touch(&mut self, task: &str, p: &[String]) {
        self.clock += 1;
        self.touched
            .insert((task.to_string(), p.to_vec()), self.clock);
    }
    // Structural score, no hit counts or runtime: implements the original
    // paper's eviction heuristic (favor more children, lower depth) plus
    // subtree recency. `descendants` must be the whole subtree's size, not
    // just direct children, or branching depth is undercounted. Free
    // function so it's testable without constructing graph/clock state.
    fn tcg_score(recent: u64, descendants: usize, depth: usize) -> f64 {
        recent as f64 * (descendants as f64 + 1.0) / (depth as f64 + 1.0)
    }
    fn metadata_bytes(&self) -> u64 {
        (self.sketch.len() * 2 + self.restore_ms.len() * 8) as u64
    }
    fn snapshot_storage(&self) -> u64 {
        self.snapshot_bytes.values().sum()
    }
    fn total(&self, unit: &str) -> u64 {
        let graph: u64 = self
            .graphs
            .values()
            .map(|g| {
                if unit == "entries" {
                    g.number_of_nodes as u64
                } else {
                    g.size_in_bytes
                }
            })
            .sum();
        graph
            + if unit == "bytes" {
                self.snapshot_storage() + self.metadata_bytes()
            } else {
                0
            }
    }
    fn drain(&mut self) -> usize {
        let mut n = 0;
        for g in self.graphs.values_mut() {
            for id in g.drain_reclaimable_sandboxes() {
                self.snapshot_bytes.remove(&id);
                self.restore_ms.remove(&id);
                n += 1;
            }
        }
        n
    }
    // Shared by eviction scoring and admission so they can't drift apart.
    // path_runtime (root-to-node replay cost, not subtree-below cost) is
    // the rebuild-cost denominator for the snapshot discount -- see the
    // comment at the COST call site in evict() for why.
    fn cost_score(
        graph_bytes: u64,
        ids: &[String],
        snapshot_bytes: &BTreeMap<String, u64>,
        restore_ms: &BTreeMap<String, f64>,
        path_runtime: f64,
        benefit: f64,
    ) -> f64 {
        let snapshot_raw = ids
            .iter()
            .map(|id| snapshot_bytes.get(id).copied().unwrap_or(0))
            .sum::<u64>();
        let restore_total = ids.iter().filter_map(|id| restore_ms.get(id)).sum::<f64>();
        let discount = if restore_total > 0.0 {
            (restore_total / path_runtime.max(1.0)).min(1.0)
        } else {
            1.0
        };
        let charged = graph_bytes
            + ids.iter().filter(|id| restore_ms.contains_key(*id)).count() as u64 * 8
            + (snapshot_raw as f64 * discount) as u64;
        benefit / charged.max(1) as f64
    }
    // The lowest COST score among everything currently resident -- the bar
    // a brand-new candidate must clear to be worth creating when admitting
    // it would push the cache over capacity. NEG_INFINITY (always admit)
    // when nothing is resident yet to compare against.
    fn cost_frontier(&self) -> f64 {
        let mut min_score = f64::INFINITY;
        for g in self.graphs.values() {
            let mut paths = vec![];
            collect(&g.root, &mut vec![], &mut paths);
            for p in paths {
                let mut node = &g.root;
                let mut path_runtime = node.runtime as f64;
                for key in &p {
                    node = &node.children[key];
                    path_runtime += node.runtime as f64;
                }
                let (_, _, graph_bytes, ids, _) = stats(node);
                let benefit = node.walk_subtcg(0.0, &mut |v, n| {
                    v + (1.0 + n.number_of_cache_hits as f64) * n.runtime as f64
                });
                min_score = min_score.min(Self::cost_score(
                    graph_bytes,
                    &ids,
                    &self.snapshot_bytes,
                    &self.restore_ms,
                    path_runtime,
                    benefit,
                ));
            }
        }
        if min_score.is_finite() {
            min_score
        } else {
            f64::NEG_INFINITY
        }
    }
    // Cost to replay every tool call from the root down to a brand-new
    // (not-yet-inserted) candidate at path p -- shared by every admission
    // check below so they all agree on what "rebuild cost" means for
    // something that doesn't exist in the graph yet.
    fn ancestor_path_runtime(&self, task: &str, p: &[String], runtime_ms: u32) -> f64 {
        let mut path_runtime = 0.0;
        if let Some(g) = self.graphs.get(task) {
            let mut node = &g.root;
            path_runtime += node.runtime as f64;
            if !p.is_empty() {
                for key in &p[..p.len() - 1] {
                    match node.children.get(key) {
                        Some(n) => {
                            node = n;
                            path_runtime += node.runtime as f64;
                        }
                        None => break,
                    }
                }
            }
        }
        path_runtime + runtime_ms as f64
    }
    // COST-only admission gate: reject a prospective snapshot when creating
    // it would push the cache over capacity (checking current size alone
    // isn't enough -- evict() already runs after every insert, so the
    // cache usually looks like it has "room" again right before the next
    // candidate arrives) and that candidate wouldn't beat the weakest
    // thing currently resident. Independent of the eviction-time discount
    // above: that decides what survives once something exists; this
    // decides whether it's worth creating at all under pressure.
    fn would_admit_cost(
        &self,
        task: &str,
        p: &[String],
        runtime_ms: u32,
        snapshot_bytes: u64,
        restore_ms: Option<f64>,
        capacity: u64,
        unit: &str,
    ) -> bool {
        let has_metadata = restore_ms.is_some();
        let added = if unit == "entries" {
            1
        } else {
            snapshot_bytes + if has_metadata { 8 } else { 0 }
        };
        if self.total(unit) + added <= capacity {
            return true;
        }
        let frontier = self.cost_frontier();
        if frontier == f64::NEG_INFINITY {
            return true;
        }
        let path_runtime = self.ancestor_path_runtime(task, p, runtime_ms);
        let benefit = runtime_ms as f64; // brand new: (1 + 0 past hits) * runtime
        let discount = match restore_ms {
            Some(ms) if ms > 0.0 => (ms / path_runtime.max(1.0)).min(1.0),
            _ => 1.0,
        };
        let charged = (snapshot_bytes as f64 * discount) as u64 + if has_metadata { 8 } else { 0 };
        benefit / (charged.max(1) as f64) > frontier
    }
    // Original paper's admission rule, for LRU/LFU: expected_future_uses *
    // (rebuild_cost - restore_cost) > creation_cost. Unconditional on
    // capacity pressure, unlike would_admit_cost -- just "is this worth
    // creating at all". expected_future_uses reuses SKETCH's frequency
    // sketch; unknown restore cost is treated as zero savings, so an
    // unmeasured candidate is never admitted.
    fn would_admit_baseline(
        &self,
        task: &str,
        p: &[String],
        runtime_ms: u32,
        create_ms: f64,
        restore_ms: Option<f64>,
    ) -> bool {
        let expected_future_uses = self.frequency(task, p) as f64;
        let rebuild_cost = self.ancestor_path_runtime(task, p, runtime_ms);
        let restore_cost = restore_ms.unwrap_or(rebuild_cost);
        expected_future_uses * (rebuild_cost - restore_cost) > create_ms
    }
    // The largest charged-byte subtree among everything resident -- under
    // SIZE's own eviction rule (score = -bytes, biggest evicted first) this
    // is exactly the next eviction target. 0 when nothing is resident.
    fn size_frontier(&self) -> u64 {
        let mut max_charged = 0u64;
        for g in self.graphs.values() {
            let mut paths = vec![];
            collect(&g.root, &mut vec![], &mut paths);
            for p in paths {
                let mut node = &g.root;
                for key in &p {
                    node = &node.children[key];
                }
                let (_, _, graph_bytes, ids, _) = stats(node);
                let charged = graph_bytes
                    + ids
                        .iter()
                        .filter(|id| self.restore_ms.contains_key(*id))
                        .count() as u64
                        * 8
                    + ids
                        .iter()
                        .map(|id| self.snapshot_bytes.get(id).copied().unwrap_or(0))
                        .sum::<u64>();
                max_charged = max_charged.max(charged);
            }
        }
        max_charged
    }
    // SIZE-only admission gate, mirroring would_admit_cost's shape with
    // SIZE's own ranking: under capacity pressure, reject a candidate
    // whose bytes would already make it the biggest thing around -- it
    // would become the next eviction target immediately.
    fn would_admit_size(
        &self,
        snapshot_bytes: u64,
        restore_ms: Option<f64>,
        capacity: u64,
        unit: &str,
    ) -> bool {
        let has_metadata = restore_ms.is_some();
        let added = if unit == "entries" {
            1
        } else {
            snapshot_bytes + if has_metadata { 8 } else { 0 }
        };
        if self.total(unit) + added <= capacity {
            return true;
        }
        let frontier = self.size_frontier();
        if frontier == 0 {
            return true;
        }
        added < frontier
    }
    // Weakest *structural* standing among everything resident --
    // node_count/(depth+1), TCG's score with recency stripped out. Recency
    // can't fairly gate a not-yet-existing candidate (it's always the most
    // recently touched thing that exists), so only structure is comparable.
    fn tcg_structural_frontier(&self) -> f64 {
        let mut min_structural = f64::INFINITY;
        for g in self.graphs.values() {
            let mut paths = vec![];
            collect(&g.root, &mut vec![], &mut paths);
            for p in paths {
                let mut node = &g.root;
                for key in &p {
                    node = &node.children[key];
                }
                let (node_count, ..) = stats(node);
                min_structural = min_structural.min(node_count as f64 / (p.len() as f64 + 1.0));
            }
        }
        if min_structural.is_finite() {
            min_structural
        } else {
            f64::NEG_INFINITY
        }
    }
    // TCG-only admission gate: under capacity pressure, reject a candidate
    // whose structural value -- 1/(depth+1), since a brand-new leaf has no
    // descendants yet (node_count=1) -- is weaker than the worst structural
    // standing among residents. A deep, isolated new leaf loses this
    // comparison; a shallow one (likely to gain siblings/descendants later)
    // wins it.
    fn would_admit_tcg(
        &self,
        p: &[String],
        snapshot_bytes: u64,
        restore_ms: Option<f64>,
        capacity: u64,
        unit: &str,
    ) -> bool {
        let has_metadata = restore_ms.is_some();
        let added = if unit == "entries" {
            1
        } else {
            snapshot_bytes + if has_metadata { 8 } else { 0 }
        };
        if self.total(unit) + added <= capacity {
            return true;
        }
        let frontier = self.tcg_structural_frontier();
        if frontier == f64::NEG_INFINITY {
            return true;
        }
        let structural_new = 1.0 / (p.len() as f64 + 1.0);
        structural_new > frontier
    }
    fn evict(&mut self, capacity: u64, unit: &str, policy: &str) -> Value {
        assert!(
            ["LRU", "LFU", "COST", "SIZE", "TCG"].contains(&policy),
            "unknown policy"
        );
        let mut nodes = 0;
        let mut bytes = 0;
        let mut subtrees = 0;
        let mut marked = 0;
        let mut deleted = 0;
        while self.total(unit) > capacity {
            let mut candidates = vec![];
            for (task, g) in &self.graphs {
                let mut paths = vec![];
                collect(&g.root, &mut vec![], &mut paths);
                for p in paths {
                    let mut node = &g.root;
                    let mut path_runtime = node.runtime as f64;
                    for key in &p {
                        node = &node.children[key];
                        path_runtime += node.runtime as f64;
                    }
                    let (node_count, _, graph_bytes, ids, hits) = stats(node);
                    let charged = graph_bytes
                        + ids
                            .iter()
                            .filter(|id| self.restore_ms.contains_key(*id))
                            .count() as u64
                            * 8
                        + ids
                            .iter()
                            .map(|id| self.snapshot_bytes.get(id).copied().unwrap_or(0))
                            .sum::<u64>();
                    let benefit = node.walk_subtcg(0.0, &mut |v, n| {
                        v + (1.0 + n.number_of_cache_hits as f64) * n.runtime as f64
                    });
                    let recent = self
                        .touched
                        .iter()
                        .filter(|((t, q), _)| t == task && q.starts_with(&p))
                        .map(|(_, v)| *v)
                        .max()
                        .unwrap_or(0);
                    // COST-only: a snapshot is expensive to recreate but
                    // cheap to restore, and every descendant reuses it, so
                    // cost_score discounts snapshot bytes by restore_ms /
                    // path_runtime (root-to-node replay cost, not the
                    // subtree below it -- a snapshot anchors the whole
                    // ancestor chain's state, which can be large even when
                    // the node's own subtree is tiny). Unknown restore cost
                    // falls back to the full byte charge.
                    let score = match policy {
                        "LFU" => hits as f64,
                        "LRU" => recent as f64,
                        "COST" => Self::cost_score(
                            graph_bytes,
                            &ids,
                            &self.snapshot_bytes,
                            &self.restore_ms,
                            path_runtime,
                            benefit,
                        ),
                        "TCG" => Self::tcg_score(recent, (node_count - 1) as usize, p.len()),
                        "SIZE" => -(charged as f64),
                        _ => unreachable!(),
                    };
                    candidates.push((score, recent, task.clone(), p));
                }
            }
            candidates.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then(a.1.cmp(&b.1))
                    .then(a.2.cmp(&b.2))
                    .then(a.3.cmp(&b.3))
            });
            let Some((_, _, task, p)) = candidates.into_iter().next() else {
                break;
            };
            let g = self.graphs.get_mut(&task).unwrap();
            let parent = node_at(&mut g.root, &p[..p.len() - 1]).unwrap();
            let removed = parent.children.remove(p.last().unwrap()).unwrap();
            let (n, s, b, ids, _) = stats(&removed);
            g.number_of_nodes -= n;
            g.number_of_sandboxes -= s;
            g.size_in_bytes -= b;
            g.add_reclaimable_sandboxes(&ids); // referenced snapshots remain pending drain
            self.touched
                .retain(|(t, q), _| t != &task || !q.starts_with(&p));
            nodes += n;
            bytes += b;
            marked += s;
            subtrees += 1;
            deleted += self.drain();
        }
        deleted += self.drain();
        let deferred: usize = self
            .graphs
            .values()
            .map(|g| g.reclaimable_sandboxes.len())
            .sum();
        json!({"nodes":nodes,"bytes":bytes,"subtrees":subtrees,"snapshots_marked":marked,"snapshots_deleted":deleted,"snapshots_deferred":deferred,"resident":self.total(unit)})
    }
    fn command(&mut self, v: Value) -> Value {
        let op = v["op"].as_str().unwrap();
        let task = v["task"].as_str().unwrap_or("").to_string();
        match op {
            "reset" => {
                *self = Self::default();
                self.cost_policy = v["policy"] == "COST";
                if matches!(v["policy"].as_str(), Some("LRU" | "LFU")) {
                    self.sketch = vec![0; 1024];
                }
                json!({"ok":true})
            }
            "find" => {
                let p = path(&v);
                self.observe(&task, &p);
                let g = self.graphs.entry(task.clone()).or_default();
                let (value, (sp, sid)) = g.find(p.clone());
                if let Some(id) = &sid {
                    g.increment_sandbox_reference(id);
                }
                if value.is_some() {
                    self.touch(&task, &p)
                }
                if let Some(q) = &sp {
                    self.touch(&task, q)
                }
                json!({"hit":value.is_some(),"sandbox_path":sp,"sandbox_id":sid})
            }
            "insert" => {
                let p = path(&v);
                let g = self.graphs.entry(task.clone()).or_default();
                let sid = v["sandbox_id"].as_str().map(str::to_string);
                let value = v["value"].as_str().map(str::to_string);
                let result = g.insert(
                    p.clone(),
                    value,
                    sid.clone(),
                    v["runtime_ms"].as_u64().unwrap_or(0).min(u32::MAX as u64) as u32,
                    None,
                    false,
                );
                if result.1 {
                    if let Some(id) = sid {
                        if self.cost_policy {
                            if let Some(ms) = v["restore_ms"].as_f64() {
                                assert!(ms.is_finite() && ms >= 0.0);
                                self.restore_ms.insert(id.clone(), ms);
                            }
                        }
                        self.snapshot_bytes
                            .insert(id, v["snapshot_bytes"].as_u64().unwrap_or(0));
                    }
                }
                if result.0 {
                    self.touch(&task, &p);
                }
                json!({"inserted":result.0,"snapshot_inserted":result.1})
            }
            "unref" => {
                let g = self.graphs.entry(task).or_default();
                let remaining = g.decrement_sandbox_reference(v["sandbox_id"].as_str().unwrap());
                let deleted = self.drain();
                json!({"remaining":remaining,"deleted":deleted})
            }
            "would_admit" => {
                let p = path(&v);
                let runtime_ms = v["runtime_ms"].as_u64().unwrap_or(0).min(u32::MAX as u64) as u32;
                let snapshot_bytes = v["snapshot_bytes"].as_u64().unwrap_or(0);
                let restore_ms = v["restore_ms"].as_f64();
                let capacity = v["capacity"].as_u64().unwrap_or(u64::MAX);
                let unit = v["unit"].as_str().unwrap_or("bytes");
                json!({"admit":self.would_admit_cost(&task,&p,runtime_ms,snapshot_bytes,restore_ms,capacity,unit)})
            }
            "would_admit_baseline" => {
                let p = path(&v);
                let runtime_ms = v["runtime_ms"].as_u64().unwrap_or(0).min(u32::MAX as u64) as u32;
                let create_ms = v["create_ms"].as_f64().unwrap_or(0.0);
                let restore_ms = v["restore_ms"].as_f64();
                json!({"admit":self.would_admit_baseline(&task,&p,runtime_ms,create_ms,restore_ms)})
            }
            "would_admit_size" => {
                let snapshot_bytes = v["snapshot_bytes"].as_u64().unwrap_or(0);
                let restore_ms = v["restore_ms"].as_f64();
                let capacity = v["capacity"].as_u64().unwrap_or(u64::MAX);
                let unit = v["unit"].as_str().unwrap_or("bytes");
                json!({"admit":self.would_admit_size(snapshot_bytes,restore_ms,capacity,unit)})
            }
            "would_admit_tcg" => {
                let p = path(&v);
                let snapshot_bytes = v["snapshot_bytes"].as_u64().unwrap_or(0);
                let restore_ms = v["restore_ms"].as_f64();
                let capacity = v["capacity"].as_u64().unwrap_or(u64::MAX);
                let unit = v["unit"].as_str().unwrap_or("bytes");
                json!({"admit":self.would_admit_tcg(&p,snapshot_bytes,restore_ms,capacity,unit)})
            }
            "fork" => {
                let g = self.graphs.entry(task).or_default();
                json!({"ema_ms":g.record_fork_cost(v["ms"].as_u64().unwrap().max(1) as u32)})
            }
            "evict" => self.evict(
                v["capacity"].as_u64().unwrap(),
                v["unit"].as_str().unwrap(),
                v["policy"].as_str().unwrap(),
            ),
            "stats" => {
                json!({"nodes":self.total("entries"),"bytes":self.total("bytes"),"snapshot_bytes":self.snapshot_storage(),"graph_bytes":self.total("bytes")-self.snapshot_storage()-self.metadata_bytes(),"policy_metadata_bytes":self.metadata_bytes(),"snapshots":self.graphs.values().map(|g|g.number_of_sandboxes).sum::<u32>()})
            }
            _ => panic!("unknown operation"),
        }
    }
}
fn main() {
    let mut engine = Engine::default();
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let request: Value = serde_json::from_str(&line).unwrap();
        let result = engine.command(request);
        writeln!(stdout, "{}", result).unwrap();
        stdout.flush().unwrap();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn insert(e: &mut Engine, p: Vec<&str>, sid: Option<&str>) {
        e.command(json!({"op":"insert","task":"t","path":p,"value":"v","sandbox_id":sid}));
    }
    fn value_insert(
        e: &mut Engine,
        key: &str,
        value: &str,
        cost: u64,
        snapshot: Option<&str>,
        bytes: u64,
    ) {
        e.command(json!({"op":"insert","task":"t","path":[key],"value":value,"runtime_ms":cost,"sandbox_id":snapshot,"snapshot_bytes":bytes}));
    }
    fn snapshot_insert(e: &mut Engine, key: &str, cost: u64, bytes: u64, restore_ms: f64) {
        e.command(json!({"op":"insert","task":"t","path":[key],"value":"v","runtime_ms":cost,"sandbox_id":key,"snapshot_bytes":bytes,"restore_ms":restore_ms}));
    }
    #[test]
    fn tcg_rewards_branching_holding_depth_and_recency_fixed() {
        assert!(Engine::tcg_score(10, 0, 1) < Engine::tcg_score(10, 3, 1));
    }
    #[test]
    fn tcg_penalizes_depth_holding_branching_and_recency_fixed() {
        assert!(Engine::tcg_score(10, 2, 5) < Engine::tcg_score(10, 2, 1));
    }
    #[test]
    fn tcg_rewards_recency_holding_depth_and_branching_fixed() {
        assert!(Engine::tcg_score(1, 2, 1) < Engine::tcg_score(100, 2, 1));
    }
    #[test]
    fn tcg_counts_the_whole_subtree_not_just_direct_children() {
        // "a" has 1 direct child which itself has 2 children of its own
        // (3 total descendants). "b" has 3 direct children and no
        // grandchildren (3 total descendants too). Equal total subtree size
        // must score equally despite very different direct fan-out --
        // proving the descendant count comes from the whole subtree
        // (node_count-1 via stats(), already used elsewhere in this file),
        // not from node.children.len() (which would give 1 vs 3 here).
        let mut e = Engine::default();
        insert(&mut e, vec!["a"], None);
        insert(&mut e, vec!["a", "x"], None);
        insert(&mut e, vec!["a", "x", "p"], None);
        insert(&mut e, vec!["a", "x", "q"], None);
        insert(&mut e, vec!["b"], None);
        insert(&mut e, vec!["b", "x"], None);
        insert(&mut e, vec!["b", "y"], None);
        insert(&mut e, vec!["b", "z"], None);
        let (count_a, ..) = stats(&e.graphs["t"].root.children["a"]);
        let (count_b, ..) = stats(&e.graphs["t"].root.children["b"]);
        assert_eq!(e.graphs["t"].root.children["a"].children.len(), 1); // direct fan-out differs...
        assert_eq!(e.graphs["t"].root.children["b"].children.len(), 3);
        assert_eq!(count_a - 1, count_b - 1); // ...but whole-subtree descendant count ties
    }
    #[test]
    fn tcg_evicts_the_lowest_scoring_subtree_end_to_end() {
        // Every node (not just leaves) is its own eviction candidate, and
        // depth penalizes a candidate's own score -- so this intentionally
        // keeps the tree shallow (depth 1-2) rather than trying to show
        // branching "protecting" a whole subtree, which a deep descendant's
        // own heavy depth penalty would undercut. The three isolated
        // tcg_* tests above already prove each factor's direction
        // precisely; this just confirms the engine wires TCG
        // end-to-end and removes the correct whole subtree.
        // scores: shallow=1*(0+1)/(1+1)=0.5, mid=3*(1+1)/(1+1)=3.0,
        // mid/deep=3*(0+1)/(2+1)=1.0 -- "shallow" is the unique minimum.
        let mut e = Engine::default();
        insert(&mut e, vec!["shallow"], None); // clock 1
        insert(&mut e, vec!["mid"], None); // clock 2
        insert(&mut e, vec!["mid", "deep"], None); // clock 3
        let r = e.evict(2, "entries", "TCG"); // 3 nodes -> 2: removes "shallow" only
        assert_eq!(r["nodes"], 1);
        assert!(!e.graphs["t"].root.children.contains_key("shallow"));
        assert!(e.graphs["t"].root.children.contains_key("mid"));
        assert!(e.graphs["t"].root.children["mid"]
            .children
            .contains_key("deep"));
    }
    #[test]
    fn cost_charges_leased_restore_metadata_only_under_cost_policy() {
        // restore_ms is only ever read by COST -- recording it under any
        // other policy would silently charge 8 extra metadata bytes per
        // resident snapshot for data nothing reads.
        let mut e = Engine::default();
        e.command(json!({"op":"reset","policy":"TCG"}));
        e.command(json!({"op":"insert","task":"t","path":["a"],"value":"v","runtime_ms":1000,"sandbox_id":"a","snapshot_bytes":100,"restore_ms":1.0}));
        assert_eq!(e.metadata_bytes(), 0);
        assert!(e.restore_ms.is_empty());
        let mut e = Engine::default();
        e.command(json!({"op":"reset","policy":"COST"}));
        e.command(json!({"op":"insert","task":"t","path":["a"],"value":"v","runtime_ms":1000,"sandbox_id":"a","snapshot_bytes":100,"restore_ms":1.0}));
        assert_eq!(e.metadata_bytes(), 8);
        e.command(json!({"op":"find","task":"t","path":["a","missing"]}));
        e.evict(0, "bytes", "COST");
        assert_eq!(e.total("bytes"), 108);
        e.command(json!({"op":"unref","task":"t","sandbox_id":"a"}));
        assert_eq!(e.total("bytes"), 0);
        assert!(e.restore_ms.is_empty());
    }
    #[test]
    fn sketch_keeps_miss_history_after_eviction_and_reset_clears_it() {
        let mut e = Engine::default();
        e.command(json!({"op":"reset","policy":"LRU"}));
        for _ in 0..3 {
            e.command(json!({"op":"find","task":"t","path":["a"]}));
        }
        insert(&mut e, vec!["a"], None);
        e.evict(0, "entries", "LRU");
        assert_eq!(e.frequency("t", &["a".into()]), 3);
        assert_eq!(
            e.command(json!({"op":"stats"}))["policy_metadata_bytes"],
            2048
        );
        e.command(json!({"op":"reset","policy":"LRU"}));
        assert_eq!(e.frequency("t", &["a".into()]), 0);
    }
    #[test]
    fn sketch_ages_and_metadata_is_charged() {
        let mut e = Engine::default();
        e.command(json!({"op":"reset","policy":"LRU"}));
        for _ in 0..1024 {
            e.observe("t", &["a".into()]);
        }
        assert_eq!(e.frequency("t", &["a".into()]), 512);
        insert(&mut e, vec!["a"], None);
        assert!(e.total("bytes") > 2048);
        e.evict(2048, "bytes", "LRU");
        assert_eq!(e.total("bytes"), 2048);
    }
    #[test]
    fn cost_prefers_expensive_result_at_equal_size() {
        let mut e = Engine::default();
        value_insert(&mut e, "a", "v", 1000, None, 0);
        value_insert(&mut e, "b", "v", 1, None, 0);
        e.evict(1, "entries", "COST");
        assert!(e.graphs["t"].root.children.contains_key("a"));
    }
    #[test]
    fn cost_uses_past_hits_and_bytes() {
        let mut e = Engine::default();
        value_insert(&mut e, "a", "v", 10, None, 0);
        value_insert(&mut e, "b", "v", 20, None, 0);
        for _ in 0..3 {
            e.command(json!({"op":"find","task":"t","path":["a"]}));
        }
        e.evict(1, "entries", "COST");
        assert!(e.graphs["t"].root.children.contains_key("a"));
        let mut e = Engine::default();
        value_insert(&mut e, "a", &"x".repeat(1000), 100, None, 0);
        value_insert(&mut e, "b", "v", 100, None, 0);
        e.evict(1, "entries", "COST");
        assert!(e.graphs["t"].root.children.contains_key("b"));
    }
    #[test]
    fn cost_protects_a_snapshot_that_restores_far_cheaper_than_rebuilding() {
        let mut e = Engine::default();
        e.command(json!({"op":"reset","policy":"COST"}));
        // "a": identical benefit to "b" (1000ms runtime, no hits), but its
        // snapshot is huge (1,000,000 bytes) and restores 1000x cheaper than
        // rebuilding the subtree would cost (1ms vs 1000ms) -- the discount
        // (restore_ms/rebuild_ms) shrinks its charge to ~1000 bytes.
        snapshot_insert(&mut e, "a", 1000, 1_000_000, 1.0);
        // "b": same runtime/benefit, no snapshot at all, but a big enough
        // plain answer that its (non-discounted) bytes exceed "a"'s
        // discounted charge -- without the discount "a" would lose this
        // comparison outright (1,000,000 raw bytes vs 2,000).
        value_insert(&mut e, "b", &"x".repeat(2000), 1000, None, 0);
        e.evict(1, "entries", "COST");
        assert!(e.graphs["t"].root.children.contains_key("a"));
        assert!(!e.graphs["t"].root.children.contains_key("b"));
    }
    #[test]
    fn would_admit_baseline_rejects_without_any_observed_frequency() {
        // No sketch enabled (frequency always 0) -- the paper's rule can
        // never admit without some estimate of expected future uses.
        let mut e = Engine::default();
        let r=e.command(json!({"op":"would_admit_baseline","task":"t","path":["a"],"runtime_ms":1000,"create_ms":1.0,"restore_ms":1.0}));
        assert_eq!(r["admit"], false);
    }
    #[test]
    fn would_admit_baseline_weighs_frequency_against_creation_cost() {
        let mut e = Engine::default();
        e.sketch = vec![0; 1024];
        for _ in 0..10 {
            e.observe("t", &["a".into()]);
        }
        // rebuild_cost = 1000ms (no existing ancestors, so just this call's
        // own runtime); restore_cost = 1ms -> ~999ms saved per future use,
        // seen (via the sketch) 10 times -> ~9990 easily clears a 100ms
        // creation cost.
        let r=e.command(json!({"op":"would_admit_baseline","task":"t","path":["a"],"runtime_ms":1000,"create_ms":100.0,"restore_ms":1.0}));
        assert_eq!(r["admit"], true);
        // Same frequency and savings-per-use, but creation itself is far
        // more expensive than those savings justify.
        let r=e.command(json!({"op":"would_admit_baseline","task":"t","path":["a"],"runtime_ms":1000,"create_ms":100000.0,"restore_ms":1.0}));
        assert_eq!(r["admit"], false);
    }
    #[test]
    fn would_admit_baseline_rejects_when_restore_cost_is_unknown() {
        // Unknown restore cost is treated as no savings at all (restore ==
        // rebuild), so even a frequently-seen candidate is never admitted --
        // there's no evidence restoring would ever be cheaper than redoing
        // the work.
        let mut e = Engine::default();
        e.sketch = vec![0; 1024];
        for _ in 0..1000 {
            e.observe("t", &["a".into()]);
        }
        let r=e.command(json!({"op":"would_admit_baseline","task":"t","path":["a"],"runtime_ms":1000,"create_ms":1.0,"restore_ms":null}));
        assert_eq!(r["admit"], false);
    }
    #[test]
    fn would_admit_size_always_admits_when_there_is_room() {
        let mut e = Engine::default();
        let r=e.command(json!({"op":"would_admit_size","snapshot_bytes":1_000_000,"restore_ms":null,"capacity":1_000_000_000u64,"unit":"bytes"}));
        assert_eq!(r["admit"], true);
    }
    #[test]
    fn would_admit_size_rejects_a_candidate_bigger_than_the_largest_resident() {
        let mut e = Engine::default();
        // Resident "a" holds a 1000-byte snapshot -- the largest (and only)
        // thing around, so it's the next eviction target under SIZE's own
        // rule (biggest charged subtree evicted first).
        e.command(json!({"op":"insert","task":"t","path":["a"],"value":"v","runtime_ms":1,"sandbox_id":"a","snapshot_bytes":1000}));
        let capacity = e.total("bytes");
        // Bigger than "a": would just become the new next-eviction-target.
        let r=e.command(json!({"op":"would_admit_size","snapshot_bytes":2000,"restore_ms":null,"capacity":capacity,"unit":"bytes"}));
        assert_eq!(r["admit"], false);
        // Smaller than "a": earns a spot instead of being the obvious next
        // victim.
        let r=e.command(json!({"op":"would_admit_size","snapshot_bytes":10,"restore_ms":null,"capacity":capacity,"unit":"bytes"}));
        assert_eq!(r["admit"], true);
    }
    #[test]
    fn would_admit_tcg_always_admits_when_there_is_room() {
        let mut e = Engine::default();
        let r=e.command(json!({"op":"would_admit_tcg","path":["a","b","c"],"snapshot_bytes":1000,"restore_ms":null,"capacity":1_000_000_000u64,"unit":"bytes"}));
        assert_eq!(r["admit"], true);
    }
    #[test]
    fn would_admit_tcg_rejects_a_deep_candidate_when_the_cache_is_full() {
        let mut e = Engine::default();
        // Resident "p/a" sits at depth 2 -- structural value node_count/
        // (depth+1) = 1/(2+1) = 1/3, the weakest thing resident ("p" itself
        // scores 2/(1+1)=1.0, so "p/a" sets the frontier).
        e.command(json!({"op":"insert","task":"t","path":["p"],"value":"v","runtime_ms":1}));
        e.command(json!({"op":"insert","task":"t","path":["p","a"],"value":"v","runtime_ms":1,"sandbox_id":"a","snapshot_bytes":100}));
        let capacity = e.total("bytes");
        // A deep brand-new candidate (depth 4, structural value 1/5=0.2)
        // loses to the resident frontier of 1/3.
        let r=e.command(json!({"op":"would_admit_tcg","path":["w","x","y","z"],"snapshot_bytes":10,"restore_ms":null,"capacity":capacity,"unit":"bytes"}));
        assert_eq!(r["admit"], false);
        // A shallow brand-new candidate (depth 1, structural value 1/2=0.5)
        // beats the resident frontier of 1/3.
        let r=e.command(json!({"op":"would_admit_tcg","path":["q"],"snapshot_bytes":10,"restore_ms":null,"capacity":capacity,"unit":"bytes"}));
        assert_eq!(r["admit"], true);
    }
    #[test]
    fn cost_still_charges_full_snapshot_bytes_without_a_known_restore_cost() {
        let mut e = Engine::default();
        // No restore_ms recorded for "a"'s snapshot -- nothing to discount
        // against, so this must fall back to the original full-byte charge
        // (same outcome the un-discounted formula always gave).
        e.command(json!({"op":"insert","task":"t","path":["a"],"value":"v","runtime_ms":1000,"sandbox_id":"a","snapshot_bytes":1_000_000}));
        value_insert(&mut e, "b", "v", 1000, None, 0);
        e.evict(1, "entries", "COST");
        assert!(!e.graphs["t"].root.children.contains_key("a"));
        assert!(e.graphs["t"].root.children.contains_key("b"));
    }
    #[test]
    fn cost_discounts_against_the_whole_root_to_node_path_not_just_the_subtree_below() {
        let mut e = Engine::default();
        e.command(json!({"op":"reset","policy":"COST"}));
        // "a" is an expensive ancestor (100,000ms) with no snapshot of its
        // own.
        value_insert(&mut e, "a", "v", 100000, None, 0);
        // "a/b" is cheap on its own (1ms) and has no children, so a
        // subtree-only rebuild estimate would see just that 1ms -- but
        // reconstructing "a/b"'s sandbox from nothing still means replaying
        // "a" first, so the real rebuild cost is ~100,001ms. Its
        // 1,000,000-byte snapshot restores in 100ms: a steep discount
        // against the true root-to-node path cost (100/100001), but none at
        // all against the (wrong) subtree-only cost of 1ms (100/1, capped at
        // no discount).
        e.command(json!({"op":"insert","task":"t","path":["a","b"],"value":"v","runtime_ms":1,"sandbox_id":"snap_b","snapshot_bytes":1_000_000,"restore_ms":100.0}));
        // "c": same benefit as "b" (1ms, no hits), no snapshot, but a value
        // large enough that it only loses to "b" once "b" is correctly
        // discounted against the full path cost.
        value_insert(&mut e, "c", &"x".repeat(2000), 1, None, 0);
        e.evict(2, "entries", "COST");
        assert!(e.graphs["t"].root.children.contains_key("a"));
        assert!(e.graphs["t"].root.children["a"].children.contains_key("b"));
        assert!(!e.graphs["t"].root.children.contains_key("c"));
    }
    #[test]
    fn would_admit_cost_always_admits_when_there_is_room() {
        let mut e = Engine::default();
        value_insert(&mut e, "a", "v", 100, None, 0);
        let r=e.command(json!({"op":"would_admit","task":"t","path":["b"],"runtime_ms":1,"snapshot_bytes":1_000_000,"restore_ms":1.0,"capacity":1_000_000_000u64,"unit":"bytes"}));
        assert_eq!(r["admit"], true);
    }
    #[test]
    fn would_admit_cost_rejects_a_weak_candidate_when_the_cache_is_full() {
        let mut e = Engine::default();
        // Resident "a" is both cheap to hold and highly valuable: tiny bytes,
        // huge runtime -> a very high COST score, setting a high bar (the
        // frontier) for admission once the cache is full.
        value_insert(&mut e, "a", "v", 100000, None, 0);
        let capacity = e.total("bytes"); // already "full" relative to current contents
                                         // A brand-new, cheap-to-run candidate with a huge, undiscounted
                                         // snapshot (no restore_ms given) scores far below "a" -- it would
                                         // just get evicted again almost immediately, so it shouldn't be
                                         // admitted in the first place.
        let r=e.command(json!({"op":"would_admit","task":"t","path":["z"],"runtime_ms":1,"snapshot_bytes":1_000_000,"restore_ms":null,"capacity":capacity,"unit":"bytes"}));
        assert_eq!(r["admit"], false);
        // A candidate that's expensive to rebuild (so caching it is
        // genuinely valuable) and restores for a tiny fraction of that cost
        // clears the same frontier easily.
        let r=e.command(json!({"op":"would_admit","task":"t","path":["z"],"runtime_ms":1000000,"snapshot_bytes":1000,"restore_ms":1.0,"capacity":capacity,"unit":"bytes"}));
        assert_eq!(r["admit"], true);
    }
    #[test]
    fn size_evicts_largest_subtree() {
        let mut e = Engine::default();
        value_insert(&mut e, "a", &"x".repeat(1000), 1, None, 0);
        value_insert(&mut e, "b", "v", 1, None, 0);
        e.evict(1, "entries", "SIZE");
        assert!(e.graphs["t"].root.children.contains_key("b"));
    }
    #[test]
    fn snapshot_storage_is_charged_until_lease_release() {
        let mut e = Engine::default();
        value_insert(&mut e, "a", "v", 1, Some("s"), 1000);
        assert!(e.total("bytes") >= 1000);
        e.command(json!({"op":"find","task":"t","path":["a","b"]}));
        e.evict(0, "bytes", "SIZE");
        assert_eq!(e.total("bytes"), 1000);
        e.command(json!({"op":"unref","task":"t","sandbox_id":"s"}));
        assert_eq!(e.total("bytes"), 0);
    }
    #[test]
    fn actual_insert_requires_parent() {
        let mut e = Engine::default();
        let r = e.command(json!({"op":"insert","task":"t","path":["a","b"],"value":"v"}));
        assert_eq!(r["inserted"], false);
    }
    #[test]
    fn ancestor_and_reference_survive_graph_eviction() {
        let mut e = Engine::default();
        insert(&mut e, vec!["a"], Some("snap"));
        let r = e.command(json!({"op":"find","task":"t","path":["a","b"]}));
        assert_eq!(r["hit"], false);
        assert_eq!(r["sandbox_id"], "snap");
        let r = e.evict(0, "entries", "LRU");
        assert_eq!(r["snapshots_deferred"], 1);
        assert_eq!(r["snapshots_deleted"], 0);
        let r = e.command(json!({"op":"unref","task":"t","sandbox_id":"snap"}));
        assert_eq!(r["deleted"], 1);
    }
    #[test]
    fn eviction_removes_whole_subtree() {
        let mut e = Engine::default();
        insert(&mut e, vec!["a"], None);
        insert(&mut e, vec!["a", "b"], None);
        let r = e.evict(1, "entries", "LRU");
        assert_eq!(r["nodes"], 2);
    }
    #[test]
    fn lru_lfu_differ() {
        for policy in ["LRU", "LFU"] {
            let mut e = Engine::default();
            insert(&mut e, vec!["a"], None);
            for _ in 0..3 {
                e.command(json!({"op":"find","task":"t","path":["a"]}));
            }
            insert(&mut e, vec!["b"], None);
            insert(&mut e, vec!["c"], None);
            e.evict(2, "entries", policy);
            let r = e.command(json!({"op":"find","task":"t","path":["a"]}));
            assert_eq!(r["hit"], policy == "LFU");
        }
    }
}
