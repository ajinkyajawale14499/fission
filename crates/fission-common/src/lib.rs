//! Shared domain vocabulary for fission: id newtypes, the workspace lifecycle
//! state machine (fork → quarantine → reseal → ready), and a checkpoint descriptor.

use std::fmt;

macro_rules! id_newtype {
    ($name:ident, $inner:ty) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub $inner);

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }

        impl From<$inner> for $name {
            fn from(v: $inner) -> Self {
                Self(v)
            }
        }
    };
}

id_newtype!(WorkspaceId, u64);
id_newtype!(CheckpointId, u64);
id_newtype!(GrantId, u64);
id_newtype!(RunnerId, usize);

/// Lifecycle of a forked workspace. A fork restores into `Quarantined`; only a successful
/// reseal releases it to `Ready`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceState {
    New,
    Quarantined,
    Ready,
    Terminated,
    Failed,
}

/// Events that drive the workspace state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceEvent {
    Restore,
    Reseal,
    ResealFailed,
    Terminate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidTransition {
    pub from: WorkspaceState,
    pub event: WorkspaceEvent,
}

impl fmt::Display for InvalidTransition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid transition: {:?} on {:?}", self.from, self.event)
    }
}

impl std::error::Error for InvalidTransition {}

impl WorkspaceState {
    /// Apply an event, returning the next state or an [`InvalidTransition`].
    pub fn apply(self, event: WorkspaceEvent) -> Result<WorkspaceState, InvalidTransition> {
        use WorkspaceEvent::*;
        use WorkspaceState::*;
        let next = match (self, event) {
            (New, Restore) => Quarantined,
            (Quarantined, Reseal) => Ready,
            (Quarantined, ResealFailed) => Failed,
            (Ready, Terminate) => Terminated,
            (from, event) => return Err(InvalidTransition { from, event }),
        };
        Ok(next)
    }
}

/// A deterministic checkpoint: replaying `(seed, warmup)` reconstructs the captured state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoint {
    pub id: CheckpointId,
    pub seed: u64,
    pub warmup: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fork_quarantine_reseal_ready_terminate() {
        let s = WorkspaceState::New.apply(WorkspaceEvent::Restore).unwrap();
        assert_eq!(s, WorkspaceState::Quarantined);
        let s = s.apply(WorkspaceEvent::Reseal).unwrap();
        assert_eq!(s, WorkspaceState::Ready);
        let s = s.apply(WorkspaceEvent::Terminate).unwrap();
        assert_eq!(s, WorkspaceState::Terminated);
    }

    #[test]
    fn failed_reseal_routes_to_failed() {
        let s = WorkspaceState::New.apply(WorkspaceEvent::Restore).unwrap();
        assert_eq!(
            s.apply(WorkspaceEvent::ResealFailed).unwrap(),
            WorkspaceState::Failed
        );
    }

    #[test]
    fn invalid_transitions_are_rejected() {
        // can't go Ready without quarantine first
        assert!(WorkspaceState::New.apply(WorkspaceEvent::Reseal).is_err());
        // can't reseal a Ready workspace
        let ready = WorkspaceState::New
            .apply(WorkspaceEvent::Restore)
            .unwrap()
            .apply(WorkspaceEvent::Reseal)
            .unwrap();
        assert!(ready.apply(WorkspaceEvent::Reseal).is_err());
    }

    #[test]
    fn id_newtypes_display_and_convert() {
        assert_eq!(WorkspaceId::from(7u64).to_string(), "7");
        assert_eq!(RunnerId::from(3usize).to_string(), "3");
        assert_ne!(GrantId(1), GrantId(2));
    }
}
