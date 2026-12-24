//! Shared benchmark harness utilities for `bench_scenarios`, `bench_render`, and future
//! workspace benchmarks: run history (`runs.jsonl`, `tags.json`, baseline resolution, diffs),
//! CPU scope call trees, how well a run used the job pool ([`parallel`]), allocation churn tracking, and formatting helpers.

pub mod fmt;
pub mod history;
pub mod memory;
pub mod parallel;
pub mod tree;
