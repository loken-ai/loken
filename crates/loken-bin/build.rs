// Build script of the binaries: the commit and the version they are stamped with.
//
// Only the binaries carry the stamp, so a commit or a checkout relinks them and leaves the
// library as it was.

#[path = "../../src/build_stamp.rs"]
mod build_stamp;

/// The file `git archive` fills with the commit an export was made from, at the repository root.
const ARCHIVAL: &str = "../../.git_archival.txt";

/// The length a commit hash is cut to in the stamp.
const SHORT_COMMIT: usize = 9;

fn main() {
    // The binaries look for shared libraries in lib/ beside themselves before the system's, so a
    // library the release archive carries is the only copy a process opens.
    println!("cargo:rustc-link-arg-bins=-Wl,--enable-new-dtags,-rpath,$ORIGIN/lib");
    // The commit these bytes came from, stamped at build time so a running server can say
    // which build is answering. A version number alone cannot tell two builds of one release
    // apart, which is exactly what a benchmark row has to do. Read here rather than at run
    // time: a deployed binary has no checkout beside it.
    // The repository's own directory and the one its worktrees share: a worktree's `.git` is a
    // file naming them. Cargo reruns this script on every build for a watched path that does
    // not exist, so only paths that do are watched.
    let (git_dir, common_dir) = std::process::Command::new("git")
        .args(["rev-parse", "--git-dir", "--git-common-dir"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| {
            let mut lines = text.lines().map(str::to_string);
            Some((lines.next()?, lines.next()?))
        })
        .unwrap_or_else(|| (".git".to_string(), ".git".to_string()));
    let watch = |path: String| {
        if std::path::Path::new(&path).exists() {
            println!("cargo:rerun-if-changed={path}");
        }
    };
    watch(format!("{git_dir}/HEAD"));
    if let Ok(head) = std::fs::read_to_string(format!("{git_dir}/HEAD")) {
        // A branch moves under a fixed HEAD, so the ref it names is what has to be watched.
        if let Some(reference) = head.strip_prefix("ref: ").map(str::trim) {
            watch(format!("{common_dir}/{reference}"));
        }
    }
    // An export's own file names the commit it was made from.
    // A checkout's file holds placeholders, and the repository is asked instead.
    // An export unpacked inside another repository is not taken for that repository's commit.
    watch(ARCHIVAL.to_string());
    let export = std::fs::read_to_string(ARCHIVAL)
        .ok()
        .and_then(|text| build_stamp::parse_archival(&text));
    let commit = export
        .as_ref()
        .map(|e| e.commit.chars().take(SHORT_COMMIT).collect::<String>())
        .or_else(|| {
            std::process::Command::new("git")
                .args(["rev-parse", &format!("--short={SHORT_COMMIT}"), "HEAD"])
                .output()
                .ok()
                .filter(|out| out.status.success())
                .and_then(|out| String::from_utf8(out.stdout).ok())
                .map(|text| text.trim().to_string())
                .filter(|text| !text.is_empty())
        });
    // A source tarball with neither is said to be unknown, which is better than an empty
    // string that reads as a build nobody stamped.
    println!(
        "cargo:rustc-env=LOKEN_COMMIT={}",
        commit.as_deref().unwrap_or("unknown")
    );

    // The version a build answers with: the release at its tag, a development version on any
    // other commit.
    // An export's tags are the refs its file lists.
    watch(format!("{common_dir}/refs/tags"));
    watch(format!("{common_dir}/packed-refs"));
    let release = env!("CARGO_PKG_VERSION");
    let tag = format!("v{release}");
    let at_release_tag = match &export {
        Some(export) => Some(export.tagged(&tag)),
        None => std::process::Command::new("git")
            .args(["tag", "--points-at", "HEAD"])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| String::from_utf8(out.stdout).ok())
            .map(|tags| tags.lines().any(|t| t.trim() == tag)),
    };
    let version = build_stamp::version(release, commit.as_deref(), at_release_tag);
    println!("cargo:rustc-env=LOKEN_VERSION={version}");
}
