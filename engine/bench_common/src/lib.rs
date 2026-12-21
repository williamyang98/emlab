//! Shared benchmark harness utilities for `bench_scenarios`, `bench_render`, and future
//! workspace benchmarks: run history (`runs.jsonl`, `tags.json`, baseline resolution, diffs),
//! CPU scope call trees, allocation churn tracking, and formatting helpers.

pub mod fmt;
pub mod history;
pub mod memory;
pub mod tree;
