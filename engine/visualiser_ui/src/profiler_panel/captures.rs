//! One kept capture per profiler session (for example per test run), so a run's profile stays
//! whole after it ends instead of scrolling out of the live history.

use std::{collections::HashMap, sync::Arc};

use gpu_common::profiler::{ProfileBatch, SessionEdge};

use super::history::ProfileHistory;

/// Captures kept; the oldest is dropped when another session begins.
pub const MAX_CAPTURES: usize = 6;

/// The records of one session.
pub struct Capture {
    /// The session's id.
    pub id: u64,
    pub name: Arc<str>,
    pub start_ns: u64,
    /// `None` while the session is open.
    pub end_ns: Option<u64>,
    pub history: ProfileHistory,
}

impl Capture {
    /// How long the session ran, or has run so far.
    pub fn duration_ns(&self) -> Option<f64> {
        self.end_ns
            .or_else(|| self.history.latest_ns().map(|t| t as u64))
            .map(|end| end.saturating_sub(self.start_ns) as f64)
    }
}

/// The captures, oldest first.
#[derive(Default)]
pub struct Captures {
    list: Vec<Capture>,
}

impl Captures {
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &Capture> {
        self.list.iter()
    }

    pub fn get(&self, id: u64) -> Option<&Capture> {
        self.list.iter().find(|c| c.id == id)
    }

    pub fn newest(&self) -> Option<&Capture> {
        self.list.last()
    }

    pub fn clear(&mut self) {
        self.list.clear();
    }

    /// Starts and ends captures for the batch's session events, then files each record under
    /// the capture that was open when it started: CPU scopes and waits by their start, and
    /// submissions (with their passes) by when they were submitted. Records outside every
    /// session are left out. Returns the session events, oldest first.
    pub fn append(&mut self, batch: &ProfileBatch) -> Vec<(SessionEdge, u64)> {
        let mut sessions = batch.sessions.clone();
        sessions.sort_by_key(|e| e.at_ns);
        let mut events = Vec::with_capacity(sessions.len());
        for e in sessions {
            match e.edge {
                SessionEdge::Begin => {
                    self.list.push(Capture {
                        id: e.id,
                        name: e.name,
                        start_ns: e.at_ns,
                        end_ns: None,
                        history: ProfileHistory::new(u64::MAX / 4),
                    });
                    if self.list.len() > MAX_CAPTURES {
                        self.list.remove(0);
                    }
                }
                SessionEdge::End => {
                    if let Some(c) = self.list.iter_mut().find(|c| c.id == e.id) {
                        c.end_ns = Some(e.at_ns);
                    }
                }
            }
            events.push((e.edge, e.id));
        }
        if self.list.is_empty() {
            return events;
        }

        let spans: Vec<(u64, Option<u64>)> =
            self.list.iter().map(|c| (c.start_ns, c.end_ns)).collect();
        let route = |t: u64| {
            let i = spans
                .partition_point(|&(start, _)| start <= t)
                .checked_sub(1)?;
            match spans[i].1 {
                Some(end) if t > end => None,
                _ => Some(i),
            }
        };
        let mut parts: Vec<ProfileBatch> = (0..self.list.len())
            .map(|_| ProfileBatch::default())
            .collect();
        let mut submission_part = HashMap::new();
        for s in &batch.submissions {
            if let Some(i) = route(s.cpu_submit_ns) {
                submission_part.insert((s.device, s.id), i);
                parts[i].submissions.push(s.clone());
            }
        }
        for s in &batch.gpu_scopes {
            if let Some(&i) = submission_part.get(&(s.device, s.submission)) {
                parts[i].gpu_scopes.push(s.clone());
            }
        }
        for s in &batch.cpu_scopes {
            if let Some(i) = route(s.start_ns) {
                parts[i].cpu_scopes.push(*s);
            }
        }
        for w in &batch.waits {
            if let Some(i) = route(w.start_ns) {
                parts[i].waits.push(*w);
            }
        }
        let newest = parts.len() - 1;
        for (i, (capture, mut part)) in self.list.iter_mut().zip(parts).enumerate() {
            let has_records = !(part.cpu_scopes.is_empty()
                && part.gpu_scopes.is_empty()
                && part.submissions.is_empty()
                && part.waits.is_empty());
            // A finished capture keeps the clock estimate from its own run.
            if has_records || capture.end_ns.is_none() {
                part.cpu_lanes = batch.cpu_lanes.clone();
                part.clocks = batch.clocks.clone();
                if i == newest {
                    part.dropped = batch.dropped;
                }
                capture.history.append(part);
            }
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use gpu_common::profiler::{CpuScopeRecord, SessionEvent};

    use super::*;

    fn scope(name: &'static str, start: u64) -> CpuScopeRecord {
        CpuScopeRecord {
            lane: 0,
            name,
            depth: 0,
            start_ns: start,
            end_ns: start + 10,
        }
    }

    fn edge(id: u64, edge: SessionEdge, at_ns: u64) -> SessionEvent {
        SessionEvent {
            id,
            name: Arc::from(format!("run {id}")),
            edge,
            at_ns,
        }
    }

    fn names(c: &Capture) -> Vec<&'static str> {
        c.history.cpu.iter().map(|s| s.name).collect()
    }

    #[test]
    fn records_go_to_the_session_they_started_in() {
        let mut captures = Captures::default();
        let events = captures.append(&ProfileBatch {
            sessions: vec![
                edge(1, SessionEdge::Begin, 100),
                edge(1, SessionEdge::End, 200),
                edge(2, SessionEdge::Begin, 300),
            ],
            cpu_scopes: vec![
                scope("before", 50),
                scope("in 1", 150),
                scope("between", 250),
                scope("in 2", 350),
            ],
            ..Default::default()
        });
        assert_eq!(
            events,
            [
                (SessionEdge::Begin, 1),
                (SessionEdge::End, 1),
                (SessionEdge::Begin, 2)
            ]
        );
        assert_eq!(names(captures.get(1).unwrap()), ["in 1"]);
        assert_eq!(names(captures.get(2).unwrap()), ["in 2"]);
        assert_eq!(captures.get(1).unwrap().duration_ns(), Some(100.0));

        // Late records of the first run still find it.
        captures.append(&ProfileBatch {
            cpu_scopes: vec![scope("late in 1", 190), scope("in 2 again", 400)],
            ..Default::default()
        });
        assert_eq!(names(captures.get(1).unwrap()), ["in 1", "late in 1"]);
        assert_eq!(names(captures.get(2).unwrap()), ["in 2", "in 2 again"]);
    }

    #[test]
    fn only_the_newest_captures_are_kept() {
        let mut captures = Captures::default();
        for id in 0..(MAX_CAPTURES as u64 + 2) {
            captures.append(&ProfileBatch {
                sessions: vec![
                    edge(id, SessionEdge::Begin, id * 100),
                    edge(id, SessionEdge::End, id * 100 + 50),
                ],
                ..Default::default()
            });
        }
        let ids: Vec<u64> = captures.iter().map(|c| c.id).collect();
        assert_eq!(ids, (2..MAX_CAPTURES as u64 + 2).collect::<Vec<_>>());
    }
}
