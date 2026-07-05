use replay_viewer::{load_replay, summarize_replay};
use std::path::PathBuf;

fn main() {
    let Some(arg) = std::env::args().nth(1) else {
        eprintln!("usage: cargo run -p replay_viewer -- <run-dir-or-replay.rrd>");
        std::process::exit(2);
    };
    let input = PathBuf::from(arg);
    let replay_path = if input.is_dir() {
        input.join("replay.rrd")
    } else {
        input
    };
    match load_replay(&replay_path) {
        Ok(replay) => println!("{}", summarize_replay(&replay)),
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
