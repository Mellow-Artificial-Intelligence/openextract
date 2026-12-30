//! Safe `--output` writes for the CLI.
//!
//! Results are written to a temporary file in the destination directory and
//! renamed into place so a failed write leaves any existing output intact.
//! Output paths that resolve to the input document or schema file are rejected.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use openextract::{Error, Result};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Reject `--output` when it refers to the input document or schema file.
pub fn reject_colliding_output(
    output: &Path,
    source: Option<&Path>,
    schema: Option<&Path>,
) -> Result<()> {
    if let Some(source) = source
        && paths_refer_to_same_file(output, source)
    {
        return Err(Error::InvalidConfig(format!(
            "--output '{}' refers to the input document '{}'; choose a different path.",
            output.display(),
            source.display()
        )));
    }
    if let Some(schema) = schema
        && paths_refer_to_same_file(output, schema)
    {
        return Err(Error::InvalidConfig(format!(
            "--output '{}' refers to the schema file '{}'; choose a different path.",
            output.display(),
            schema.display()
        )));
    }
    Ok(())
}

/// Write `contents` to `path` without truncating an existing file in place.
pub fn write_atomically(path: &Path, contents: &[u8]) -> Result<()> {
    write_atomically_inner(path, contents).map_err(Error::from)
}

fn write_atomically_inner(path: &Path, contents: &[u8]) -> io::Result<()> {
    let dest = resolve_write_target(path)?;
    if dest.exists() {
        // Match `fs::write`: refuse to replace a destination that cannot be opened
        // for writing, including a read-only file.
        OpenOptions::new().write(true).open(&dest)?;
    }

    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let existing_permissions = fs::metadata(&dest).ok().map(|meta| meta.permissions());

    let (tmp_path, mut tmp_file) = create_temp_file(parent)?;
    let write_result = (|| {
        tmp_file.write_all(contents)?;
        tmp_file.sync_all()?;
        if let Some(permissions) = existing_permissions {
            tmp_file.set_permissions(permissions)?;
        }
        drop(tmp_file);
        fs::rename(&tmp_path, &dest)?;
        sync_directory(parent)?;
        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result
}

fn resolve_write_target(path: &Path) -> io::Result<PathBuf> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => match fs::canonicalize(path) {
            Ok(resolved) => Ok(resolved),
            Err(_) => {
                let target = fs::read_link(path)?;
                if target.is_absolute() {
                    Ok(target)
                } else {
                    Ok(path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("."))
                        .join(target))
                }
            }
        },
        Ok(_) => Ok(path.to_path_buf()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(path.to_path_buf()),
        Err(err) => Err(err),
    }
}

fn create_temp_file(parent: &Path) -> io::Result<(PathBuf, File)> {
    for _ in 0..128 {
        let tmp_path = parent.join(temp_file_name());
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "failed to create a temporary output file",
    ))
}

fn temp_file_name() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        ".openextract-output-{}-{}-{}.tmp",
        std::process::id(),
        nanos,
        n
    )
}

fn sync_directory(parent: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(parent)?.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = parent;
    }
    Ok(())
}

fn paths_refer_to_same_file(left: &Path, right: &Path) -> bool {
    if let (Some(left_id), Some(right_id)) = (file_id(left), file_id(right))
        && left_id == right_id
    {
        return true;
    }
    match (resolve_for_compare(left), resolve_for_compare(right)) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

fn resolve_for_compare(path: &Path) -> Option<PathBuf> {
    if let Ok(canonical) = fs::canonicalize(path) {
        return Some(canonical);
    }
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
        && let Ok(target) = fs::read_link(path)
    {
        let joined = if target.is_absolute() {
            target
        } else {
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join(target)
        };
        return resolve_for_compare(&joined);
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path.file_name()?;
    if let Ok(canonical_parent) = fs::canonicalize(parent) {
        return Some(canonical_parent.join(name));
    }
    std::path::absolute(path).ok()
}

#[cfg(unix)]
fn file_id(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(path).ok()?;
    Some((meta.dev(), meta.ino()))
}

#[cfg(windows)]
fn file_id(path: &Path) -> Option<(u32, u64)> {
    windows_file_id(path).ok().flatten()
}

#[cfg(not(any(unix, windows)))]
fn file_id(path: &Path) -> Option<()> {
    let _ = path;
    None
}

#[cfg(windows)]
fn windows_file_id(path: &Path) -> io::Result<Option<(u32, u64)>> {
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct FileTime {
        _low: u32,
        _high: u32,
    }

    #[repr(C)]
    struct ByHandleFileInformation {
        _attributes: u32,
        _creation: FileTime,
        _access: FileTime,
        _write: FileTime,
        volume_serial_number: u32,
        _size_high: u32,
        _size_low: u32,
        _number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    unsafe extern "system" {
        fn GetFileInformationByHandle(
            file: *mut std::ffi::c_void,
            info: *mut ByHandleFileInformation,
        ) -> i32;
    }

    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };

    let mut info = ByHandleFileInformation {
        _attributes: 0,
        _creation: FileTime { _low: 0, _high: 0 },
        _access: FileTime { _low: 0, _high: 0 },
        _write: FileTime { _low: 0, _high: 0 },
        volume_serial_number: 0,
        _size_high: 0,
        _size_low: 0,
        _number_of_links: 0,
        file_index_high: 0,
        file_index_low: 0,
    };
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    let index = (u64::from(info.file_index_high) << 32) | u64::from(info.file_index_low);
    Ok(Some((info.volume_serial_number, index)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn equivalent_relative_paths_match() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("doc.txt");
        fs::write(&file, b"source").unwrap();
        let nested = dir.path().join("nested");
        fs::create_dir(&nested).unwrap();
        let alias = nested.join("..").join("doc.txt");
        assert!(paths_refer_to_same_file(&file, &alias));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_and_hard_link_match_target() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("doc.txt");
        fs::write(&file, b"source").unwrap();
        let symlink = dir.path().join("sym.txt");
        std::os::unix::fs::symlink(&file, &symlink).unwrap();
        let hard = dir.path().join("hard.txt");
        fs::hard_link(&file, &hard).unwrap();
        assert!(paths_refer_to_same_file(&symlink, &file));
        assert!(paths_refer_to_same_file(&hard, &file));
    }

    #[test]
    fn atomic_write_replaces_contents_and_keeps_permissions() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("out.json");
        fs::write(&path, b"old").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        }
        write_atomically(&path, b"new\n").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"new\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o640);
        }
    }

    #[cfg(unix)]
    #[test]
    fn failed_replace_leaves_existing_contents() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempdir().unwrap();
        let path = dir.path().join("out.json");
        fs::write(&path, b"keep-me").unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o555)).unwrap();
        let err = write_atomically(&path, b"destroyed");
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();
        let err = err.unwrap_err();
        assert!(matches!(err, Error::Io(_)));
        assert_eq!(fs::read(&path).unwrap(), b"keep-me");
    }
}
