use perception_core::ReplayTrack;
use serde::Deserialize;
use std::fs;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ReplayError {
    #[error("failed to read replay: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to parse replay JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported replay schema version {0}")]
    UnsupportedSchema(u32),
    #[error("replay contains no frames")]
    Empty,
}

#[derive(Debug, Deserialize)]
pub struct Replay {
    pub schema_version: u32,
    pub project: String,
    pub dataset: String,
    pub frames: Vec<ReplayFrame>,
}

#[derive(Debug, Deserialize)]
pub struct ReplayFrame {
    pub frame_index: usize,
    pub timestamp_s: f64,
    pub tracks: Vec<ReplayTrack>,
}

pub fn load_replay(path: &Path) -> Result<Replay, ReplayError> {
    let text = fs::read_to_string(path)?;
    let replay: Replay = serde_json::from_str(&text)?;
    if replay.schema_version != 1 {
        return Err(ReplayError::UnsupportedSchema(replay.schema_version));
    }
    if replay.frames.is_empty() {
        return Err(ReplayError::Empty);
    }
    Ok(replay)
}

pub fn summarize_replay(replay: &Replay) -> String {
    let track_observations: usize = replay.frames.iter().map(|frame| frame.tracks.len()).sum();
    format!(
        "{} | dataset={} | frames={} | track_observations={}",
        replay.project,
        replay.dataset,
        replay.frames.len(),
        track_observations
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parses_valid_replay() {
        let path = temp_file("valid_replay.rrd");
        fs::write(
            &path,
            r#"{
              "schema_version": 1,
              "project": "Autonomous Perception Lab",
              "dataset": "tiny",
              "frames": [{"frame_index": 0, "timestamp_s": 0.0, "tracks": []}]
            }"#,
        )
        .expect("write replay");
        let replay = load_replay(&path).expect("load replay");
        assert_eq!(replay.frames.len(), 1);
        assert!(summarize_replay(&replay).contains("frames=1"));
    }

    #[test]
    fn rejects_malformed_replay() {
        let path = temp_file("bad_replay.rrd");
        fs::write(&path, "{bad json").expect("write replay");
        let err = load_replay(&path).expect_err("malformed replay should fail");
        assert!(matches!(err, ReplayError::Json(_)));
    }

    fn temp_file(name: &str) -> std::path::PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!("apl_{}_{}", std::process::id(), name));
        let mut file = fs::File::create(&path).expect("create temp");
        file.write_all(b"").expect("touch temp");
        path
    }
}
