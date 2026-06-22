//! Content-addressed checkpoint store with sha256 sealing.
//!
//! A checkpoint's artifact is written to a local store and *sealed* with its sha256. On load the
//! digest is recomputed and compared, so tampering or corruption is detected. The backend here is
//! the local filesystem (an object store such as S3/MinIO is a drop-in swap).

use std::fs;
use std::io;
use std::path::PathBuf;

use fission_common::{Checkpoint, CheckpointId};
use sha2::{Digest, Sha256};

/// Lowercase hex of bytes.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// sha256 of `data`, hex-encoded.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex(&h.finalize())
}

/// Sealed metadata for a stored checkpoint artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub id: CheckpointId,
    pub seed: u64,
    pub warmup: usize,
    pub sha256: String,
    pub bytes: usize,
}

impl Manifest {
    fn serialize(&self) -> String {
        format!(
            "id={}\nseed={}\nwarmup={}\nsha256={}\nbytes={}\n",
            self.id.0, self.seed, self.warmup, self.sha256, self.bytes
        )
    }

    fn parse(s: &str) -> Option<Manifest> {
        let mut id = None;
        let mut seed = None;
        let mut warmup = None;
        let mut sha256 = None;
        let mut bytes = None;
        for line in s.lines() {
            let (k, v) = line.split_once('=')?;
            match k {
                "id" => id = Some(CheckpointId(v.parse().ok()?)),
                "seed" => seed = Some(v.parse().ok()?),
                "warmup" => warmup = Some(v.parse().ok()?),
                "sha256" => sha256 = Some(v.to_string()),
                "bytes" => bytes = Some(v.parse().ok()?),
                _ => {}
            }
        }
        Some(Manifest {
            id: id?,
            seed: seed?,
            warmup: warmup?,
            sha256: sha256?,
            bytes: bytes?,
        })
    }
}

/// A local filesystem snapshot store rooted at a directory.
pub struct SnapshotStore {
    root: PathBuf,
}

impl SnapshotStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn dir(&self, id: CheckpointId) -> PathBuf {
        self.root.join(id.0.to_string())
    }

    /// Seal `artifact` for `ckpt` and write it to the store; returns the manifest.
    pub fn put(&self, ckpt: Checkpoint, artifact: &[u8]) -> io::Result<Manifest> {
        let dir = self.dir(ckpt.id);
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("artifact.bin"), artifact)?;
        let manifest = Manifest {
            id: ckpt.id,
            seed: ckpt.seed,
            warmup: ckpt.warmup,
            sha256: sha256_hex(artifact),
            bytes: artifact.len(),
        };
        fs::write(dir.join("manifest.txt"), manifest.serialize())?;
        Ok(manifest)
    }

    /// Load + verify a stored checkpoint. Errors if the artifact's sha256 no longer matches.
    pub fn get(&self, id: CheckpointId) -> io::Result<(Manifest, Vec<u8>)> {
        let dir = self.dir(id);
        let manifest = Manifest::parse(&fs::read_to_string(dir.join("manifest.txt"))?)
            .ok_or_else(|| io::Error::other("corrupt manifest"))?;
        let artifact = fs::read(dir.join("artifact.bin"))?;
        let actual = sha256_hex(&artifact);
        if actual != manifest.sha256 {
            return Err(io::Error::other(format!(
                "checkpoint {id} failed seal: manifest={} actual={actual}",
                manifest.sha256
            )));
        }
        Ok((manifest, artifact))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("fission-snap-{}-{tag}", std::process::id()))
    }

    fn ckpt(id: u64) -> Checkpoint {
        Checkpoint {
            id: CheckpointId(id),
            seed: 42,
            warmup: 100,
        }
    }

    #[test]
    fn sha256_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"hello"),
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
    }

    #[test]
    fn put_then_get_roundtrips() {
        let store = SnapshotStore::new(tmp("roundtrip"));
        let m = store.put(ckpt(1), b"snapshot-bytes").unwrap();
        assert_eq!(m.bytes, 14);
        let (m2, data) = store.get(CheckpointId(1)).unwrap();
        assert_eq!(m, m2);
        assert_eq!(data, b"snapshot-bytes");
        let _ = fs::remove_dir_all(tmp("roundtrip"));
    }

    #[test]
    fn tampering_is_detected() {
        let root = tmp("tamper");
        let store = SnapshotStore::new(&root);
        store.put(ckpt(7), b"original").unwrap();
        // Corrupt the artifact behind the seal.
        fs::write(root.join("7").join("artifact.bin"), b"tampered").unwrap();
        assert!(store.get(CheckpointId(7)).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn manifest_serialize_parse_roundtrips() {
        let m = Manifest {
            id: CheckpointId(3),
            seed: 9,
            warmup: 100,
            sha256: "abc".into(),
            bytes: 5,
        };
        assert_eq!(Manifest::parse(&m.serialize()), Some(m));
    }
}
