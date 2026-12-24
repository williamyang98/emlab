//! CPU scopes as a call tree per thread, with total and self time per call path, so nested scopes
//! (a flush inside a flush inside a step) are not counted once per level.

use std::collections::HashMap;

use gpu_common::profiler::ProfileBatch;
use serde_json::{Value, json};

/// A thread and the call path of a scope's parent.
type Parent = (String, Vec<&'static str>);

/// One call path's time on one thread.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub lane: String,
    /// Scope names from the root down to this one.
    pub path: Vec<&'static str>,
    pub count: usize,
    pub total_ns: f64,
    pub self_ns: f64,
}

/// Every call path on every thread, in depth-first order (each thread's roots and children
/// sorted by total time, largest first).
pub fn cpu_tree(batch: &ProfileBatch) -> Vec<Node> {
    cpu_tree_by(batch, str::to_owned)
}

/// [`cpu_tree`] with the threads that `group` gives the same name added up.
pub fn cpu_tree_by(batch: &ProfileBatch, group: impl Fn(&str) -> String) -> Vec<Node> {
    let mut groups: Vec<String> = Vec::new();
    let mut group_of: HashMap<u32, u32> = HashMap::new();
    let mut lanes: Vec<u32> = batch.cpu_scopes.iter().map(|s| s.lane).collect();
    lanes.sort_unstable();
    lanes.dedup();
    for lane in lanes {
        let info = batch.cpu_lanes.iter().find(|l| l.lane == lane);
        let name = info.map_or_else(|| format!("thread {lane}"), |l| group(&l.name));
        let at = groups.iter().position(|g| *g == name).unwrap_or_else(|| {
            groups.push(name);
            groups.len() - 1
        });
        group_of.insert(lane, at as u32);
    }
    let mut scopes: Vec<_> = batch.cpu_scopes.iter().collect();
    scopes.sort_by_key(|s| (s.lane, s.start_ns, s.depth));

    // (group, path) -> (count, total)
    let mut paths: HashMap<(u32, Vec<&'static str>), (usize, f64)> = HashMap::new();
    let mut stack: Vec<(&'static str, u64, u16)> = Vec::new();
    let mut lane = None;
    for s in scopes {
        if lane != Some(s.lane) {
            stack.clear();
            lane = Some(s.lane);
        }
        // Pop scopes that ended before this one began, or are not shallower than it.
        while let Some(&(_, end, depth)) = stack.last() {
            if end <= s.start_ns || depth >= s.depth {
                stack.pop();
            } else {
                break;
            }
        }
        stack.push((s.name, s.end_ns, s.depth));
        let path: Vec<&'static str> = stack.iter().map(|(n, _, _)| *n).collect();
        let e = paths.entry((group_of[&s.lane], path)).or_default();
        e.0 += 1;
        e.1 += s.end_ns.saturating_sub(s.start_ns) as f64;
    }

    let mut child_total: HashMap<(u32, Vec<&'static str>), f64> = HashMap::new();
    for ((lane, path), (_, total)) in &paths {
        if path.len() > 1 {
            *child_total
                .entry((*lane, path[..path.len() - 1].to_vec()))
                .or_default() += total;
        }
    }

    let mut lanes: Vec<u32> = paths.keys().map(|(l, _)| *l).collect();
    lanes.sort_unstable();
    lanes.dedup();
    let mut out = Vec::new();
    for lane in lanes {
        let name = groups[lane as usize].clone();
        let mut visit = vec![Vec::<&'static str>::new()];
        // Depth-first: children of `prefix`, largest first.
        fn children(
            paths: &HashMap<(u32, Vec<&'static str>), (usize, f64)>,
            lane: u32,
            prefix: &[&'static str],
        ) -> Vec<Vec<&'static str>> {
            let mut kids: Vec<_> = paths
                .iter()
                .filter(|((l, p), _)| {
                    *l == lane && p.len() == prefix.len() + 1 && p.starts_with(prefix)
                })
                .map(|((_, p), (_, t))| (p.clone(), *t))
                .collect();
            kids.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            kids.into_iter().map(|(p, _)| p).collect()
        }
        while let Some(prefix) = visit.pop() {
            if let Some(&(count, total_ns)) = paths.get(&(lane, prefix.clone())) {
                let inner = child_total
                    .get(&(lane, prefix.clone()))
                    .copied()
                    .unwrap_or(0.0);
                out.push(Node {
                    lane: name.clone(),
                    path: prefix.clone(),
                    count,
                    total_ns,
                    self_ns: (total_ns - inner).max(0.0),
                });
            }
            let mut kids = children(&paths, lane, &prefix);
            kids.reverse();
            visit.extend(kids);
        }
    }
    out
}

/// The tree as JSON, dropping call paths under `min_share` of `wall_ns`. Each pruned group of
/// siblings becomes one `"(n other scopes)"` node with their combined time.
pub fn tree_json(nodes: &[Node], wall_ns: f64, min_share: f64) -> Value {
    let keep = |n: &Node| wall_ns > 0.0 && n.total_ns / wall_ns >= min_share;
    let mut out = Vec::new();
    // Pruned siblings, keyed by (lane, parent path), in first-seen order.
    let mut pruned: Vec<(Parent, usize, f64)> = Vec::new();
    for n in nodes {
        let parent = n.path[..n.path.len() - 1].to_vec();
        let ancestors_kept = (1..n.path.len()).all(|d| {
            nodes
                .iter()
                .find(|m| m.lane == n.lane && m.path == n.path[..d])
                .is_some_and(keep)
        });
        if !ancestors_kept {
            continue;
        }
        if keep(n) {
            out.push(json!({
                "thread": n.lane,
                "depth": n.path.len() - 1,
                "name": n.path[n.path.len() - 1],
                "path": n.path.join(" > "),
                "count": n.count,
                "total_s": n.total_ns * 1e-9,
                "self_s": n.self_ns * 1e-9,
                "share_of_run": n.total_ns / wall_ns,
            }));
        } else {
            let key = (n.lane.clone(), parent);
            match pruned.iter_mut().find(|(k, _, _)| *k == key) {
                Some((_, count, total)) => {
                    *count += 1;
                    *total += n.total_ns;
                }
                None => pruned.push((key, 1, n.total_ns)),
            }
        }
    }
    // Put each pruned group after its kept siblings.
    /// Folded groups smaller than this share of the run are left out altogether.
    const MIN_FOLDED_SHARE: f64 = 0.001;

    for ((lane, parent), count, total) in pruned {
        if wall_ns <= 0.0 || total / wall_ns < MIN_FOLDED_SHARE {
            continue;
        }
        let depth = parent.len();
        let parent_path = parent.join(" > ");
        let at = out
            .iter()
            .rposition(|v| {
                v["thread"] == lane.as_str()
                    && (depth == 0
                        || v["path"].as_str().is_some_and(|p| {
                            p == parent_path || p.starts_with(&format!("{parent_path} > "))
                        }))
            })
            .map_or(out.len(), |i| i + 1);
        out.insert(
            at,
            json!({
                "thread": lane,
                "depth": depth,
                "name": format!("({count} other scope{})", if count == 1 { "" } else { "s" }),
                "path": if depth == 0 { "(other)".to_owned() } else { format!("{parent_path} > (other)") },
                "count": count,
                "total_s": total * 1e-9,
                "self_s": null,
                "share_of_run": total / wall_ns,
            }),
        );
    }
    Value::Array(out)
}

#[cfg(test)]
mod tests {
    use gpu_common::profiler::{CpuLaneInfo, CpuScopeRecord};

    use super::*;

    fn scope(name: &'static str, depth: u16, start_ns: u64, end_ns: u64) -> CpuScopeRecord {
        CpuScopeRecord {
            lane: 0,
            name,
            depth,
            start_ns,
            end_ns,
        }
    }

    #[test]
    fn nested_scopes_count_once_and_keep_their_self_time() {
        let batch = ProfileBatch {
            cpu_lanes: vec![CpuLaneInfo {
                lane: 0,
                name: "main".into(),
            }],
            cpu_scopes: vec![
                // step [0, 100) holds flush [10, 90), which holds submit [20, 80).
                scope("step", 0, 0, 100),
                scope("flush", 1, 10, 90),
                scope("submit", 2, 20, 80),
                // A second step with a tiny probe scope.
                scope("step", 0, 100, 150),
                scope("probe", 1, 110, 111),
            ],
            ..Default::default()
        };
        let nodes = cpu_tree(&batch);
        let by_path = |p: &[&str]| nodes.iter().find(|n| n.path == p).unwrap();
        let step = by_path(&["step"]);
        assert_eq!((step.count, step.total_ns, step.self_ns), (2, 150.0, 69.0));
        assert_eq!(by_path(&["step", "flush"]).self_ns, 20.0);
        assert_eq!(by_path(&["step", "flush", "submit"]).total_ns, 60.0);
        let order: Vec<_> = nodes.iter().map(|n| n.path.join(">")).collect();
        assert_eq!(
            order,
            ["step", "step>flush", "step>flush>submit", "step>probe"]
        );

        // Two threads with the same work are one tree
        let mut twice = batch.clone();
        twice.cpu_lanes.push(CpuLaneInfo { lane: 1, name: "worker".into() });
        twice.cpu_scopes.extend(batch.cpu_scopes.iter().map(|s| CpuScopeRecord { lane: 1, ..*s }));
        assert_eq!(cpu_tree(&twice).len(), 2 * nodes.len());
        let merged = cpu_tree_by(&twice, |_| "all".to_owned());
        assert_eq!(merged.len(), nodes.len());
        assert_eq!((merged[0].count, merged[0].total_ns, merged[0].self_ns), (4, 300.0, 138.0));

        // Pruned at 5% of 150 ns: the 1 ns probe folds into "(1 other scope)" under step.
        let json = tree_json(&nodes, 150.0, 0.05);
        let names: Vec<_> = json
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["name"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(names, ["step", "flush", "submit", "(1 other scope)"]);
        assert_eq!(json[3]["depth"], 1);
    }
}
