//! The matrix validates entry source and reports cross-object checks, not eight native executions.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const TINY: &str = "!N3\nfn main() -> i64 {\n    ret 7\n}\n";

struct Tree(PathBuf);

impl Tree {
    fn new_in(parent: &Path) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = parent.join(format!(
            "m13_matrix_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn temp() -> Self {
        Self::new_in(&std::env::temp_dir())
    }

    fn write(&self, name: &str, source: &str) {
        fs::write(self.0.join(name), source).unwrap();
    }

    fn cli(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_noesis"));
        cmd.args(args).current_dir(&self.0);
        cmd
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stdout_on_success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn human_matrix_accepts_n3() {
    let dir = Tree::temp();
    dir.write("tiny.noe", TINY);
    let text = stdout_on_success(dir.cli(&["matrix", "tiny.noe"]).output().unwrap());
    assert!(text.contains("8/8 targets passed"), "{text}");
}
