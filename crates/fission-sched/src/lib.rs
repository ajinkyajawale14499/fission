//! Control-plane scheduler: place forked workspaces across a pool of runners.
//!
//! Each runner has finite capacity (concurrent microVMs/processes). The scheduler places work on
//! the **least-loaded** runner with free capacity, skips draining runners, and reports when the
//! pool is full. This is the "where does a fork run" layer of the control plane.

/// A runner host with bounded concurrent capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Runner {
    pub id: usize,
    pub capacity: usize,
    pub used: usize,
    pub draining: bool,
}

impl Runner {
    /// Free slots right now — zero while draining.
    pub fn available(&self) -> usize {
        if self.draining {
            0
        } else {
            self.capacity.saturating_sub(self.used)
        }
    }
}

/// A pool of runners with a least-loaded placement policy.
#[derive(Debug, Clone)]
pub struct Scheduler {
    runners: Vec<Runner>,
}

impl Scheduler {
    /// Build a pool; `capacities[i]` is runner `i`'s capacity (its id == index).
    pub fn new(capacities: &[usize]) -> Self {
        let runners = capacities
            .iter()
            .enumerate()
            .map(|(id, &capacity)| Runner {
                id,
                capacity,
                used: 0,
                draining: false,
            })
            .collect();
        Self { runners }
    }

    /// Total free slots across the (non-draining) pool.
    pub fn total_available(&self) -> usize {
        self.runners.iter().map(Runner::available).sum()
    }

    /// Slots in use on a runner.
    pub fn used(&self, runner_id: usize) -> usize {
        self.runners[runner_id].used
    }

    /// Mark a runner as draining — it accepts no new placements.
    pub fn drain(&mut self, runner_id: usize) {
        self.runners[runner_id].draining = true;
    }

    /// Place `count` units one at a time onto the runner with the most free
    /// capacity (least-loaded), breaking ties toward the lowest id. Each entry is
    /// the chosen runner id, or `None` if the pool had no capacity for that unit.
    pub fn place(&mut self, count: usize) -> Vec<Option<usize>> {
        (0..count)
            .map(|_| {
                let best = self
                    .runners
                    .iter()
                    .filter(|r| r.available() > 0)
                    .max_by(|a, b| {
                        a.available()
                            .cmp(&b.available())
                            .then_with(|| b.id.cmp(&a.id)) // tie → lower id wins
                    })
                    .map(|r| r.id);
                if let Some(id) = best {
                    self.runners[id].used += 1;
                }
                best
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spreads_across_equal_runners() {
        let mut s = Scheduler::new(&[2, 2, 2]);
        assert_eq!(s.place(3), vec![Some(0), Some(1), Some(2)]);
        assert_eq!(s.used(0), 1);
        assert_eq!(s.used(1), 1);
        assert_eq!(s.used(2), 1);
    }

    #[test]
    fn respects_capacity_and_rejects_overflow() {
        let mut s = Scheduler::new(&[1, 1]);
        assert_eq!(s.place(3), vec![Some(0), Some(1), None]);
        assert_eq!(s.total_available(), 0);
    }

    #[test]
    fn drain_excludes_a_runner() {
        let mut s = Scheduler::new(&[2, 2]);
        s.drain(0);
        assert_eq!(s.place(2), vec![Some(1), Some(1)]);
        assert_eq!(s.used(1), 2);
        assert_eq!(s.used(0), 0);
    }

    #[test]
    fn total_available_tracks_placements_and_drain() {
        let mut s = Scheduler::new(&[2, 3]);
        assert_eq!(s.total_available(), 5);
        s.place(2); // least-loaded → one each, load [1, 1]
        assert_eq!(s.total_available(), 3);
        s.drain(1); // runner 1 (2 free) excluded; runner 0 still has 1 free
        assert_eq!(s.total_available(), 1);
    }
}
