//! Moving files to the desktop's trash, from where file managers can restore them
//! (freedesktop.org Trash specification 1.0). Everything goes to the user's own trash; files on
//! other drives are copied there, which the specification allows and which needs no trash
//! folder on that drive.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::DirBuilderExt;
use std::path::Path;

/// Move a file to the trash.
pub fn trash(path: &Path) -> io::Result<()> {
    let dir = dirs::data_dir()
        .ok_or_else(|| io::Error::new(ErrorKind::NotFound, "no home folder"))?
        .join("Trash");
    let now = chrono::Local::now().format("%Y-%m-%dT%H:%M:%S");
    trash_into(&dir, path, &now.to_string())
}

fn trash_into(dir: &Path, path: &Path, now: &str) -> io::Result<()> {
    let path = std::path::absolute(path)?;
    fs::symlink_metadata(&path)?; // fail before anything is created
    let (files, infos) = (dir.join("files"), dir.join("info"));
    for d in [&files, &infos] {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(d)?;
    }
    let info = format!(
        "[Trash Info]\nPath={}\nDeletionDate={now}\n",
        percent_encode(&path)
    );
    for n in 1.. {
        let name = numbered(&path, n);
        let mut info_name = name.clone();
        info_name.push(".trashinfo");
        let info_path = infos.join(info_name);
        // Creating the info file reserves the name.
        let mut f = match File::create_new(&info_path) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        };
        let target = files.join(name);
        if fs::symlink_metadata(&target).is_ok() {
            // Left behind without its info file; not ours to replace.
            let _ = fs::remove_file(&info_path);
            continue;
        }
        let moved = f
            .write_all(info.as_bytes())
            .and_then(|()| move_file(&path, &target));
        if moved.is_err() {
            let _ = fs::remove_file(&info_path);
        }
        return moved;
    }
    unreachable!("some number is free")
}

fn move_file(from: &Path, to: &Path) -> io::Result<()> {
    match fs::rename(from, to) {
        Err(e) if e.kind() == ErrorKind::CrossesDevices => copy_and_remove(from, to),
        done => done,
    }
}

fn copy_and_remove(from: &Path, to: &Path) -> io::Result<()> {
    let copied = fs::copy(from, to).and_then(|_| {
        let modified = fs::metadata(from)?.modified()?;
        File::options()
            .write(true)
            .open(to)?
            .set_modified(modified)?;
        fs::remove_file(from)
    });
    if copied.is_err() {
        let _ = fs::remove_file(to); // the original is still there
    }
    copied
}

/// `photo.jpg`, then `photo.2.jpg`, `photo.3.jpg`…
fn numbered(path: &Path, n: u32) -> OsString {
    if n == 1 {
        return path.file_name().unwrap_or_default().to_owned();
    }
    let mut name = path.file_stem().unwrap_or_default().to_owned();
    name.push(format!(".{n}"));
    if let Some(ext) = path.extension() {
        name.push(".");
        name.push(ext);
    }
    name
}

fn percent_encode(path: &Path) -> String {
    let mut out = String::new();
    for &b in path.as_os_str().as_bytes() {
        if b.is_ascii_alphanumeric() || b"/-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("hp-trash-{name}-{}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn files_can_be_restored() {
        let d = dir("move");
        let bin = d.join("Trash");
        let photo = d.join("Omas Grüße 100%.jpg");
        for text in ["one", "two"] {
            fs::write(&photo, text).unwrap();
            trash_into(&bin, &photo, "2026-12-23T10:00:00").unwrap();
            assert!(!photo.exists());
        }
        let read = |p: &str| fs::read_to_string(bin.join(p)).unwrap();
        assert_eq!(read("files/Omas Grüße 100%.jpg"), "one");
        assert_eq!(read("files/Omas Grüße 100%.2.jpg"), "two");
        let info = read("info/Omas Grüße 100%.2.jpg.trashinfo");
        let lines: Vec<&str> = info.lines().collect();
        assert_eq!(lines[0], "[Trash Info]");
        assert!(lines[1].starts_with("Path=/"));
        assert!(lines[1].ends_with("/Omas%20Gr%C3%BC%C3%9Fe%20100%25.jpg"));
        assert_eq!(lines[2], "DeletionDate=2026-12-23T10:00:00");
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn failure_leaves_nothing_behind() {
        let d = dir("fail");
        let bin = d.join("Trash");
        let e = trash_into(&bin, &d.join("gone.jpg"), "now").unwrap_err();
        assert_eq!(e.kind(), ErrorKind::NotFound);
        assert!(!bin.exists());
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn copying_from_another_drive_keeps_the_date() {
        let d = dir("copy");
        let (from, to) = (d.join("a.jpg"), d.join("b.jpg"));
        fs::write(&from, "photo").unwrap();
        let old = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
        File::options()
            .write(true)
            .open(&from)
            .and_then(|f| f.set_modified(old))
            .unwrap();
        copy_and_remove(&from, &to).unwrap();
        assert!(!from.exists());
        assert_eq!(fs::read_to_string(&to).unwrap(), "photo");
        assert_eq!(fs::metadata(&to).unwrap().modified().unwrap(), old);
        fs::remove_dir_all(&d).unwrap();
    }
}
