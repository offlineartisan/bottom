//! Linux process code for getting process data via `/proc/`.
//! Based on the [procfs](https://github.com/eminence/procfs) crate.

use std::{
    fs::File,
    io::{self, BufRead, BufReader, Read},
    path::PathBuf,
};

use anyhow::anyhow;
use libc::{gid_t, uid_t};
use rustix::{
    fd::OwnedFd,
    fs::{Mode, OFlags},
    path::Arg,
};

use crate::collection::{
    page_size,
    processes::{Pid, ProcessDataRequestKind, linux::is_str_numeric},
};

#[inline]
fn next_part<'a>(iter: &mut impl Iterator<Item = &'a str>) -> Result<&'a str, io::Error> {
    iter.next()
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))
}

/// A wrapper around the data in `/proc/<PID>/stat`. For documentation, see:
/// - <https://manpages.ubuntu.com/manpages/noble/man5/proc_pid_stat.5.html>
/// - <https://man7.org/linux/man-pages/man5/proc_pid_status.5.html>
///
/// Note this does not necessarily get all fields, only the ones we use in
/// bottom.
pub(crate) struct Stat {
    /// The filename of the executable without parentheses.
    pub comm: String,

    /// The current process state, represented by a char.
    pub state: char,

    /// The parent process PID.
    pub ppid: Pid,

    /// The amount of time this process has been scheduled in user mode in clock
    /// ticks.
    pub utime: u64,

    /// The amount of time this process has been scheduled in kernel mode in
    /// clock ticks.
    pub stime: u64,

    /// The resident set size, or the number of pages the process has in real
    /// memory.
    rss: u64,

    /// The virtual memory size in bytes.
    pub vsize: u64,

    /// The start time of the process, represented in clock ticks.
    pub start_time: u64,

    /// Kernel thread
    pub is_kernel_thread: bool,

    /// The kernel scheduling priority.
    pub priority: i32,

    /// The nice value (user-settable scheduling hint).
    pub nice: i32,

    /// The number of threads in the process.
    pub num_threads: u32,
}

impl Stat {
    /// Get process stats from a file; this assumes the file is located at
    /// `/proc/<PID>/stat`. For documentation, see
    /// [here](https://manpages.ubuntu.com/manpages/noble/man5/proc_pid_stat.5.html) as a reference.
    fn from_file(mut f: File, buffer: &mut String) -> anyhow::Result<Stat> {
        // Since this is just one line, we can read it all at once. However,
        // `comm` may contain arbitrary non-UTF-8 bytes, so read into a byte
        // buffer rather than bypassing `String`'s UTF-8 invariant.
        let mut bytes = std::mem::take(buffer).into_bytes();
        bytes.clear();
        let result = f
            .read_to_end(&mut bytes)
            .map_err(anyhow::Error::from)
            .and_then(|_| Self::from_bytes(&bytes));
        bytes.clear();
        if let Ok(empty) = String::from_utf8(bytes) {
            *buffer = empty;
        }
        result
    }

    fn from_bytes(bytes: &[u8]) -> anyhow::Result<Stat> {
        let line = bytes.trim_ascii();

        // Comm is represented by a string in parentheses (e.g. `(foo)`,
        // `((bar))`). To handle that second case, we need to find the
        // "last" closing parentheses.
        let (comm, rest) = {
            let start_paren = line
                .iter()
                .position(|&b| b == b'(')
                .ok_or_else(|| anyhow!("start paren missing"))?;

            // So, we _could_ try and be smart and only parse a limited slice of
            // the string - however, there appears to be no ABI
            // guarantees of comm length anymore, so we just take the hit and do
            // a reverse search over the full byte slice.
            //
            // Sources/discussion:
            // - https://man.archlinux.org/man/proc_pid_stat.5.en
            // - https://stackoverflow.com/questions/23534263/what-is-the-maximum-allowed-limit-on-the-length-of-a-process-name#comment138697304_23534499
            // - https://elixir.bootlin.com/linux/v7.1.3/source/fs/proc/array.c#L100
            // - https://github.com/ClementTsang/bottom/pull/2163#issuecomment-5017857303
            let after_start = &line[start_paren + 1..];
            let end_paren = after_start
                .windows(2)
                .rposition(|window| window == b") ")
                .ok_or_else(|| anyhow!("stat string is malformed"))?;

            let comm = String::from_utf8_lossy(&after_start[..end_paren]).into_owned();
            let rest = std::str::from_utf8(&after_start[end_paren + 2..])?;

            (comm, rest)
        };

        let mut rest = rest.split(' ');
        let state = next_part(&mut rest)?
            .chars()
            .next()
            .ok_or_else(|| anyhow!("missing state"))?;
        let ppid: Pid = next_part(&mut rest)?.parse()?;

        // Skip 4 fields (pgrp, session, tty_nr, tpgid)
        let mut rest = rest.skip(4);

        // read flags for kernel thread (PF_KTHREAD from include/linux/sched.h)
        let flags: u32 = next_part(&mut rest)?.parse()?;
        let is_kernel_thread: bool = flags & 0x00200000 != 0;

        // Skip 4 fields (minflt, cminflt, majflt, cmajflt)
        let mut rest = rest.skip(4);
        let utime: u64 = next_part(&mut rest)?.parse()?;
        let stime: u64 = next_part(&mut rest)?.parse()?;

        // cutime
        let _ = next_part(&mut rest)?;
        // cstime
        let _ = next_part(&mut rest)?;
        // priority
        let priority: i32 = next_part(&mut rest)?.parse()?;
        // nice
        let nice: i32 = next_part(&mut rest)?.parse()?;
        // num_threads
        let num_threads: u32 = next_part(&mut rest)?.parse()?;
        // itrealvalue
        let _ = next_part(&mut rest)?;

        let start_time: u64 = next_part(&mut rest)?.parse()?;
        let vsize: u64 = next_part(&mut rest)?.parse()?;
        let rss: u64 = next_part(&mut rest)?.parse()?;

        Ok(Stat {
            comm,
            state,
            ppid,
            utime,
            stime,
            rss,
            vsize,
            start_time,
            is_kernel_thread,
            priority,
            nice,
            num_threads,
        })
    }

    /// Returns the Resident Set Size in bytes.
    #[inline]
    pub fn rss_bytes(&self) -> u64 {
        self.rss * page_size()
    }
}

/// A wrapper around the data in `/proc/<PID>/io`.
///
/// Note this does not necessarily get all fields, only the ones we use in
/// bottom.
pub(crate) struct Io {
    pub read_bytes: u64,
    pub write_bytes: u64,
}

impl Io {
    #[inline]
    fn from_file(f: File, buffer: &mut String) -> anyhow::Result<Io> {
        let mut reader = BufReader::new(f);

        let mut read_bytes = None;
        let mut write_bytes = None;

        // This saves us from doing a string allocation on each iteration
        // compared to `lines()`.
        while let Ok(bytes) = reader.read_line(buffer) {
            if bytes > 0 {
                let mut parts = buffer.split_whitespace();

                if let Some(field) = parts.next() {
                    match field {
                        "read_bytes:" => {
                            if let Some(value) = parts.next() {
                                read_bytes = Some(value.parse::<u64>()?);
                            }
                        }
                        "write_bytes:" => {
                            if let Some(value) = parts.next() {
                                write_bytes = Some(value.parse::<u64>()?);
                            }
                        }
                        _ => {
                            buffer.clear();
                            continue;
                        }
                    }
                }

                buffer.clear();

                // Quick short circuit if we have already read all the required
                // fields.
                if read_bytes.is_some() && write_bytes.is_some() {
                    break;
                }
            } else {
                break;
            }
        }

        Ok(Io {
            read_bytes: read_bytes.unwrap_or(0),
            write_bytes: write_bytes.unwrap_or(0),
        })
    }
}

/// Helper that reads the `VmSwap` line from `/proc/<PID>/status`.
///
/// NB: `buffer` must be empty.
///
/// See the [`proc_pid_status(5)`](https://man7.org/linux/man-pages/man5/proc_pid_status.5.html)
/// documentation for details about this file and field.
fn get_swap_bytes(f: File, buffer: &mut String) -> anyhow::Result<u64> {
    let mut reader = BufReader::new(f);

    while reader.read_line(buffer)? > 0 {
        let mut parts = buffer.split_whitespace();

        if parts.next() == Some("VmSwap:") {
            let swap_kib: u64 = parts
                .next()
                .ok_or_else(|| anyhow!("VmSwap value missing"))?
                .parse()?;

            return Ok(swap_kib.saturating_mul(1024));
        }

        buffer.clear();
    }

    Err(anyhow!("VmSwap field not found"))
}

/// Reads PSS and private memory in bytes from `/proc/<PID>/smaps_rollup`.
///
/// NB: `buffer` must be empty.
///
/// See the [`proc_pid_smaps_rollup(5)`](https://man7.org/linux/man-pages/man5/proc_pid_smaps_rollup.5.html)
/// documentation for details about this file and its fields.
fn get_smaps_bytes(f: File, buffer: &mut String) -> anyhow::Result<(u64, u64)> {
    let mut reader = BufReader::new(f);
    let mut pss_kib = None;
    let mut private_clean_kib = None;
    let mut private_dirty_kib = None;

    while reader.read_line(buffer)? > 0 {
        let mut parts = buffer.split_whitespace();

        match parts.next() {
            Some("Pss:") => {
                pss_kib = Some(
                    parts
                        .next()
                        .ok_or_else(|| anyhow!("Pss value missing"))?
                        .parse::<u64>()?,
                );
            }
            Some("Private_Clean:") => {
                private_clean_kib = Some(
                    parts
                        .next()
                        .ok_or_else(|| anyhow!("Private_Clean value missing"))?
                        .parse::<u64>()?,
                );
            }
            Some("Private_Dirty:") => {
                private_dirty_kib = Some(
                    parts
                        .next()
                        .ok_or_else(|| anyhow!("Private_Dirty value missing"))?
                        .parse::<u64>()?,
                );
            }
            _ => {}
        }

        buffer.clear();
    }

    let pss_kib = pss_kib.ok_or_else(|| anyhow!("Pss field not found"))?;
    let private_clean_kib =
        private_clean_kib.ok_or_else(|| anyhow!("Private_Clean field not found"))?;
    let private_dirty_kib =
        private_dirty_kib.ok_or_else(|| anyhow!("Private_Dirty field not found"))?;

    Ok((
        pss_kib.saturating_mul(1024),
        private_clean_kib
            .saturating_add(private_dirty_kib)
            .saturating_mul(1024),
    ))
}

fn component_starts_with(component: &str, prefix: &str) -> bool {
    component
        .get(..prefix.len())
        .is_some_and(|value| value.eq_ignore_ascii_case(prefix))
}

fn container_type_from_cgroups(cgroups: &str) -> Option<&'static str> {
    let mut is_kubernetes = false;
    let mut is_lxc = false;

    for line in cgroups.lines() {
        let Some(path) = line.splitn(3, ':').nth(2) else {
            continue;
        };

        for component in path.split('/') {
            // See https://github.com/kubernetes/kubernetes/issues/130982
            if component_starts_with(component, "cri-containerd-") {
                return Some("containerd");
            }
            if component_starts_with(component, "crio-") {
                return Some("CRI-O");
            }

            // https://docs.docker.com/engine/containers/runmetrics/
            if component.eq_ignore_ascii_case("docker")
                || component_starts_with(component, "docker-")
            {
                return Some("Docker");
            }

            // See https://github.com/podman-container-tools/podman/issues/21816
            if component.eq_ignore_ascii_case("libpod")
                || component_starts_with(component, "libpod-")
            {
                return Some("Podman");
            }

            // See https://github.com/kubernetes/kubernetes/issues/62896.
            is_kubernetes |= component.eq_ignore_ascii_case("kubepods")
                || component_starts_with(component, "kubepods.")
                || component_starts_with(component, "kubepods-");

            // See https://discuss.linuxcontainers.org/t/lxc-4-0-lts-has-been-released/7182.
            is_lxc |= component.eq_ignore_ascii_case("lxc")
                || component_starts_with(component, "lxc.payload.")
                || component_starts_with(component, "lxc.monitor.");
        }
    }

    if is_lxc {
        Some("LXC")
    } else if is_kubernetes {
        Some("Kubernetes")
    } else {
        None
    }
}

/// A wrapper around a Linux process operations in `/proc/<PID>`.
///
/// Core documentation based on [proc's manpages](https://man7.org/linux/man-pages/man5/proc.5.html).
pub(crate) struct Process {
    pub pid: Pid,
    pub uid: Option<uid_t>,
    pub gid: Option<gid_t>,
    pub stat: Stat,
    pub io: Option<Io>,
    pub cmdline: Option<String>,
    pub swap_bytes: Option<u64>,
    pub pss_bytes: Option<u64>,
    pub private_bytes: Option<u64>,
    pub container_type: Option<&'static str>,
}

impl Process {
    /// Creates a new [`Process`] given a `/proc/<PID>` path. This may fail if
    /// the process no longer exists or there are permissions issues.
    ///
    /// Note that this pre-allocates fields on **creation**! As such, some data
    /// might end up "outdated" depending on when you call some of the
    /// methods. Therefore, this struct is only useful for either fields
    /// that are unlikely to change, or are short-lived and
    /// will be discarded quickly.
    ///
    /// This takes in a buffer to avoid allocs; this function will clear the
    /// buffer.
    #[inline]
    pub(crate) fn from_path(
        mut pid_path: PathBuf, buffer: &mut String,
        process_data_request_kind: ProcessDataRequestKind,
    ) -> anyhow::Result<(Process, Vec<PathBuf>)> {
        buffer.clear();

        let pid_dir = rustix::fs::openat(
            rustix::fs::CWD,
            pid_path.as_path(),
            OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )?;

        let pid = pid_path
            .as_path()
            .components()
            .next_back()
            .and_then(|s| s.to_string_lossy().parse::<Pid>().ok())
            .or_else(|| {
                rustix::fs::readlinkat(rustix::fs::CWD, pid_path.as_path(), vec![])
                    .ok()
                    .and_then(|s| s.to_string_lossy().parse::<Pid>().ok())
            })
            .ok_or_else(|| anyhow!("PID for {pid_path:?} was not found"))?;

        // TODO: This uses the owner of `/proc/<PID>`, which is the effective
        // UID/GID. However, this is not true for non-dumpable processes,
        // which are owned by root. It looks like the most correct is reading
        // `/proc/<PID>/status`, but that might be expensive...
        let (uid, gid) = match rustix::fs::fstat(&pid_dir) {
            Ok(md) => (Some(md.st_uid), Some(md.st_gid)),
            Err(_) => (None, None),
        };

        // NB: Whenever you add a new stat, make sure to clear the buffer!

        // Stat is pretty long, do this first to pre-allocate up-front.
        let stat = open_at(&pid_dir, "stat").and_then(|file| Stat::from_file(file, buffer))?;
        buffer.clear();

        let cmdline = if cmdline(&pid_dir, buffer).is_ok() {
            // The clone will give a string with the capacity of the length of
            // buffer, don't worry.
            Some(buffer.clone())
        } else {
            None
        };
        buffer.clear();

        let io = open_at(&pid_dir, "io")
            .and_then(|file| Io::from_file(file, buffer))
            .ok();
        buffer.clear();

        let swap_bytes = if process_data_request_kind.get_swap && !stat.is_kernel_thread {
            let bytes = open_at(&pid_dir, "status")
                .and_then(|file| get_swap_bytes(file, buffer))
                .ok();
            buffer.clear();
            bytes
        } else {
            None
        };

        let (pss_bytes, private_bytes) =
            if process_data_request_kind.get_smaps && !stat.is_kernel_thread {
                let values = open_at(&pid_dir, "smaps_rollup")
                    .and_then(|file| get_smaps_bytes(file, buffer))
                    .ok()
                    .unzip();
                buffer.clear();
                values
            } else {
                (None, None)
            };

        let container_type = if process_data_request_kind.get_container_type {
            let container_type = open_at(&pid_dir, "cgroup")
                .ok()
                .and_then(|mut file| {
                    file.read_to_string(buffer).ok()?;
                    Some(container_type_from_cgroups(buffer))
                })
                .flatten();
            buffer.clear();
            container_type
        } else {
            None
        };

        let threads = threads(
            &mut pid_path,
            &pid_dir,
            pid,
            process_data_request_kind.get_threads,
        );

        Ok((
            Process {
                pid,
                uid,
                gid,
                stat,
                io,
                cmdline,
                swap_bytes,
                pss_bytes,
                private_bytes,
                container_type,
            },
            threads,
        ))
    }
}

#[inline]
fn cmdline(fd: &OwnedFd, buffer: &mut String) -> anyhow::Result<()> {
    let _ = open_at(fd, "cmdline").map(|mut file| file.read_to_string(buffer))?;

    Ok(())
}

/// Opens a child path relative to `fd`.
#[inline]
fn open_at(fd: &OwnedFd, child: &str) -> anyhow::Result<File> {
    let new_fd = rustix::fs::openat(fd, child, OFlags::RDONLY | OFlags::CLOEXEC, Mode::empty())?;

    Ok(File::from(new_fd))
}

#[inline]
fn threads(root: &mut PathBuf, pid_dir: &OwnedFd, pid: Pid, get_threads: bool) -> Vec<PathBuf> {
    if get_threads {
        let Ok(task_dir) = rustix::fs::openat(
            pid_dir,
            "task",
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        ) else {
            return Vec::new();
        };

        if let Ok(task) = rustix::fs::Dir::read_from(task_dir) {
            root.push("task");
            let pid_str = pid.to_string();

            return task
                .flatten()
                .filter_map(|thread_dir| {
                    let file_name = thread_dir.file_name();
                    let file_name = file_name.to_string_lossy();
                    let file_name = file_name.trim();

                    if is_str_numeric(file_name) && file_name != pid_str {
                        Some(root.join(file_name))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
        }
    }

    Vec::new()
}

#[cfg(test)]
mod tests {
    use std::io::{Seek, Write};

    use super::*;

    fn stat_from_name(name: &str) -> anyhow::Result<Stat> {
        // Kinda garbage data but it should be fine.
        let stat = format!(
            "0 ({name}) R 0 0 0 0 -1 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
        );

        mock_stat_file(&stat)
    }

    fn mock_stat_file(stat: &str) -> anyhow::Result<Stat> {
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(stat.as_bytes()).unwrap();
        file.rewind().unwrap();

        Stat::from_file(file, &mut String::new())
    }

    fn mock_swap_file(status: &str) -> anyhow::Result<u64> {
        let mut file = tempfile::tempfile()?;
        file.write_all(status.as_bytes())?;
        file.rewind()?;

        get_swap_bytes(file, &mut String::new())
    }

    fn mock_smaps_file(contents: &str) -> anyhow::Result<(u64, u64)> {
        let mut file = tempfile::tempfile()?;
        file.write_all(contents.as_bytes())?;
        file.rewind()?;

        get_smaps_bytes(file, &mut String::new())
    }

    #[test]
    fn parse_short_comm() {
        let stat = stat_from_name("kworker/u16:2").unwrap();
        assert_eq!(stat.comm, "kworker/u16:2");
    }

    #[test]
    fn parse_long_comm() {
        let stat = stat_from_name("kworker/u16:2-events_unbound").unwrap();
        assert_eq!(stat.comm, "kworker/u16:2-events_unbound");
    }

    #[test]
    fn parse_64_char_comm() {
        let comm = "a".repeat(64);
        let stat = stat_from_name(comm.as_str()).unwrap();
        assert_eq!(stat.comm, comm);
    }

    #[test]
    fn parse_double_paren_comm() {
        let stat = stat_from_name("(sd-pam)").unwrap();
        assert_eq!(stat.comm, "(sd-pam)");
    }

    #[test]
    fn parse_comm_with_space() {
        let stat = stat_from_name("a test").unwrap();
        assert_eq!(stat.comm, "a test");
    }

    #[test]
    fn parse_invalid_stat() {
        assert!(mock_stat_file("1 (blah").is_err(), "missing end paren");
        assert!(mock_stat_file("1 (blah)").is_err(), "too short");
        assert!(mock_stat_file("1 )(").is_err(), "wrong order");
    }

    #[test]
    fn parse_swap_bytes() {
        let status = "Name:\ttest\nVmSwap:\t4096 kB\n";
        let swap_bytes = mock_swap_file(status).unwrap();

        assert_eq!(swap_bytes, 4_194_304);
    }

    #[test]
    fn parse_zero_swap_bytes() {
        let status = "Name:\ttest\nVmSwap:\t0 kB\n";
        let swap_bytes = mock_swap_file(status).unwrap();

        assert_eq!(swap_bytes, 0);
    }

    #[test]
    fn missing_vm_swap_is_an_error() {
        let status = "Name:\ttest\nVmSize:\t4096 kB\n";

        assert!(mock_swap_file(status).is_err());
    }

    #[test]
    fn invalid_vm_swap_is_an_error() {
        let status = "Name:\ttest\nVmSwap:\tinvalid kB\n";

        assert!(mock_swap_file(status).is_err());
    }

    #[test]
    fn parse_smaps_rollup_bytes_independent_of_field_order() {
        let contents = "Private_Dirty: 3 kB\nPss_Anon: 99 kB\nPrivate_Clean: 2 kB\nPss: 10 kB\n";

        assert_eq!(mock_smaps_file(contents).unwrap(), (10_240, 5_120));
    }

    #[test]
    fn parse_zero_smaps_rollup_bytes() {
        let contents = "Pss: 0 kB\nPrivate_Clean: 0 kB\nPrivate_Dirty: 0 kB\n";

        assert_eq!(mock_smaps_file(contents).unwrap(), (0, 0));
    }

    #[test]
    fn missing_smaps_rollup_field_is_an_error() {
        let contents = "Pss: 10 kB\nPrivate_Clean: 2 kB\n";

        assert!(mock_smaps_file(contents).is_err());
    }

    #[test]
    fn invalid_smaps_rollup_value_is_an_error() {
        let contents = "Pss: invalid kB\nPrivate_Clean: 2 kB\nPrivate_Dirty: 3 kB\n";

        assert!(mock_smaps_file(contents).is_err());
    }

    #[test]
    fn detects_container_types_from_cgroup_paths() {
        assert_eq!(
            container_type_from_cgroups("0::/system.slice/docker-abc.scope\n"),
            Some("Docker")
        );
        assert_eq!(
            container_type_from_cgroups(
                "1:name=systemd:/user.slice/user-1000.slice/libpod-abc.scope\n"
            ),
            Some("Podman")
        );
        assert_eq!(
            container_type_from_cgroups(
                "0::/kubepods.slice/kubepods-burstable.slice/cri-containerd-abc.scope\n"
            ),
            Some("containerd")
        );
        assert_eq!(
            container_type_from_cgroups("0::/kubepods/burstable/podabc/container-id\n"),
            Some("Kubernetes")
        );
        assert_eq!(
            container_type_from_cgroups("2:cpu:/lxc/my-container\n"),
            Some("LXC")
        );
        assert_eq!(
            container_type_from_cgroups("0::/system.slice/crio-abc.scope\n"),
            Some("CRI-O")
        );
    }

    #[test]
    fn ignores_unrecognized_cgroup_paths() {
        assert_eq!(
            container_type_from_cgroups(
                "0::/user.slice/user-1000.slice/session-3.scope\n\
                 1:name=systemd:/system.slice/sshd.service\n"
            ),
            None
        );
        assert_eq!(container_type_from_cgroups(""), None);
    }

    fn mock_stat_bytes(stat: &[u8]) -> anyhow::Result<Stat> {
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(stat).unwrap();
        file.rewind().unwrap();

        Stat::from_file(file, &mut String::new())
    }

    fn mock_io_file(contents: &str) -> anyhow::Result<Io> {
        let mut file = tempfile::tempfile()?;
        file.write_all(contents.as_bytes())?;
        file.rewind()?;

        Io::from_file(file, &mut String::new())
    }

    #[test]
    fn parse_non_utf8_comm() {
        let raw = b"42 (foo\xffbar) R 1 2 3 4 -1 0 0 0 0 0 10 20 0 0 20 0 3 0 100 4096 12\n";
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(raw).unwrap();
        file.rewind().unwrap();

        let mut buffer = String::with_capacity(256);
        let stat = Stat::from_file(file, &mut buffer).unwrap();

        assert!(std::str::from_utf8(stat.comm.as_bytes()).is_ok());
        assert_eq!(stat.comm, "foo\u{FFFD}bar");
        assert_eq!(stat.state, 'R');
        assert_eq!(stat.ppid, 1);
        assert_eq!(stat.utime, 10);
        assert_eq!(stat.stime, 20);
        assert_eq!(stat.priority, 20);
        assert_eq!(stat.nice, 0);
        assert_eq!(stat.num_threads, 3);
        assert_eq!(stat.start_time, 100);
        assert_eq!(stat.vsize, 4096);
        assert_eq!(stat.rss_bytes(), 12 * page_size());
        assert!(buffer.is_empty());
        assert!(buffer.capacity() >= 256);
    }

    #[test]
    fn parse_non_utf8_comm_with_nested_parens() {
        let raw = b"42 ((a\x80) b\xff) S 1 2 3 4 -1 0 0 0 0 0 10 20 0 0 20 0 3 0 100 4096 12\n";
        let stat = mock_stat_bytes(raw).unwrap();
        assert_eq!(stat.comm, "(a\u{FFFD}) b\u{FFFD}");
        assert_eq!(stat.state, 'S');
    }

    #[test]
    fn parse_non_utf8_stat_tail_is_an_error() {
        let raw = b"42 (ok) \xff 1 2 3 4 -1 0 0 0 0 0 10 20 0 0 20 0 3 0 100 4096 12\n";
        assert!(mock_stat_bytes(raw).is_err());
    }

    #[test]
    fn open_at_uses_dirfd_after_directory_replacement() {
        let tmp = tempfile::tempdir().unwrap();
        let dir_a = tmp.path().join("100");
        let dir_b = tmp.path().join("200");
        let dir_moved = tmp.path().join("100_old");
        std::fs::create_dir(&dir_a).unwrap();
        std::fs::create_dir(&dir_b).unwrap();
        std::fs::write(dir_a.join("stat"), b"original").unwrap();
        std::fs::write(dir_b.join("stat"), b"replaced").unwrap();

        let pid_dir = rustix::fs::openat(
            rustix::fs::CWD,
            dir_a.as_path(),
            OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap();

        std::fs::rename(&dir_a, &dir_moved).unwrap();
        std::fs::rename(&dir_b, &dir_a).unwrap();

        let mut file = open_at(&pid_dir, "stat").unwrap();
        let mut contents = String::new();
        file.read_to_string(&mut contents).unwrap();
        assert_eq!(contents, "original");
    }

    #[test]
    fn threads_uses_dirfd_after_directory_replacement() {
        let tmp = tempfile::tempdir().unwrap();
        let dir_a = tmp.path().join("100");
        let dir_b = tmp.path().join("200");
        let dir_moved = tmp.path().join("100_old");
        std::fs::create_dir_all(dir_a.join("task/101")).unwrap();
        std::fs::create_dir_all(dir_b.join("task/202")).unwrap();

        let pid_dir = rustix::fs::openat(
            rustix::fs::CWD,
            dir_a.as_path(),
            OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap();

        std::fs::rename(&dir_a, &dir_moved).unwrap();
        std::fs::rename(&dir_b, &dir_a).unwrap();

        let mut root = dir_a.clone();
        let found = threads(&mut root, &pid_dir, 100, true);
        let names: Vec<_> = found
            .iter()
            .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
            .collect();
        assert_eq!(names, vec!["101"]);
    }

    #[test]
    fn parse_io_bytes_with_leading_blank_line_and_duplicate_field() {
        let contents = "\nrchar: 100\nread_bytes: 111\nread_bytes: 1234\nwrite_bytes: 5678\ncancelled_write_bytes: 0\n";
        let io = mock_io_file(contents).unwrap();
        assert_eq!(io.read_bytes, 1234);
        assert_eq!(io.write_bytes, 5678);

        let reversed = "write_bytes: 5678\nread_bytes: 1234\n";
        let io = mock_io_file(reversed).unwrap();
        assert_eq!(io.read_bytes, 1234);
        assert_eq!(io.write_bytes, 5678);
    }

    #[test]
    fn parse_io_bytes_missing_fields_default_to_zero() {
        let io = mock_io_file("rchar: 100\nread_bytes: 42\n").unwrap();
        assert_eq!(io.read_bytes, 42);
        assert_eq!(io.write_bytes, 0);
    }

    #[test]
    fn invalid_io_bytes_is_an_error() {
        assert!(mock_io_file("read_bytes: not_a_number\n").is_err());
    }

    #[test]
    fn parse_io_bytes_stops_early_after_required_fields() {
        let mut contents = String::from("rchar: 1\nread_bytes: 1234\nwrite_bytes: 5678\n");
        for _ in 0..800 {
            contents.push_str("cancelled_write_bytes: 0\n");
        }
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(contents.as_bytes()).unwrap();
        file.rewind().unwrap();
        let mut probe = file.try_clone().unwrap();

        let io = Io::from_file(file, &mut String::new()).unwrap();
        assert_eq!(io.read_bytes, 1234);
        assert_eq!(io.write_bytes, 5678);
        let pos = probe.stream_position().unwrap();
        assert!(
            pos < contents.len() as u64,
            "expected early exit before EOF ({}), got pos={pos}",
            contents.len()
        );
    }

    #[test]
    fn prefers_runtime_over_kubernetes_parent_cgroup() {
        assert_eq!(
            container_type_from_cgroups(
                "0::/kubepods/burstable/podabc/container-id\n\
                 1:name=systemd:/system.slice/docker-container.scope\n"
            ),
            Some("Docker")
        );
    }
}
