//! Per-phase CPU allocation churn and profiler-overhead scope filtering.

use std::collections::HashMap;

use mem_track::ScopeUsage;

/// Cumulative CPU allocations made by one scope during a phase (including freed blocks).
#[derive(Clone, Debug, Default)]
pub struct ScopeChurn {
    pub scope: String,
    pub location: Option<String>,
    pub bytes: u64,
    pub allocations: u64,
}

/// Cumulative CPU allocation churn during one phase (excluding profiler/memory-tracking overhead).
#[derive(Clone, Debug, Default)]
pub struct PhaseChurn {
    pub bytes: u64,
    pub allocations: u64,
    /// Per-scope churn, largest `bytes` first.
    pub by_scope: Vec<ScopeChurn>,
}

/// Whether `scope_path` belongs to the profiler or memory tracker itself rather than the workload.
pub fn is_overhead_scope(scope_path: &str) -> bool {
    scope_path.starts_with("profiler::")
        || scope_path.starts_with("mem_track::")
        || scope_path.starts_with("MemorySnapshot::")
}

fn source_line(file: &str, line: u32) -> String {
    let file = file.replace('\\', "/");
    let file = file
        .strip_prefix("engine/")
        .or_else(|| Some(file.rsplit_once("/engine/")?.1))
        .unwrap_or(&file);
    format!("{file}:{line}")
}

/// Diffs two `mem_track::snapshot()` readings to measure cumulative allocations made in between,
/// excluding profiler and memory-tracking overhead scopes.
pub fn phase_churn(before: &[ScopeUsage], after: &[ScopeUsage]) -> PhaseChurn {
    let prev: HashMap<scope::ScopeId, (u64, u64)> = before
        .iter()
        .map(|u| (u.scope, (u.total_bytes, u.total_allocations)))
        .collect();
    let mut total_bytes = 0u64;
    let mut total_allocations = 0u64;
    let mut by_scope = Vec::new();
    for u in after {
        let (b0, a0) = prev.get(&u.scope).copied().unwrap_or((0, 0));
        let bytes = u.total_bytes.saturating_sub(b0);
        let allocations = u.total_allocations.saturating_sub(a0);
        if bytes == 0 && allocations == 0 {
            continue;
        }
        let path = scope::path(u.scope);
        if is_overhead_scope(&path) {
            continue;
        }
        total_bytes += bytes;
        total_allocations += allocations;
        by_scope.push(ScopeChurn {
            scope: path,
            location: scope::info(u.scope)
                .location
                .map(|l| source_line(l.file(), l.line())),
            bytes,
            allocations,
        });
    }
    by_scope.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(b.allocations.cmp(&a.allocations)));
    PhaseChurn {
        bytes: total_bytes,
        allocations: total_allocations,
        by_scope,
    }
}
