//! Supervised sidecar execution with cancellation and bounded stderr streaming.

use crate::{CancellationToken, Sidecar, GRACE, POLL_INTERVAL};
use std::fmt;
use std::io::{self, BufRead, BufReader};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// How long what a cancelled sidecar said on its way out is read for, once it has ended.
const LAST_WORDS: Duration = Duration::from_millis(500);
const STDERR_QUEUE_CAPACITY: usize = 128;
const MAX_STDERR_TAIL_BYTES: usize = 16 * 1024;

/// How a sidecar exited, with the end of what it wrote to stderr.
pub struct Finished {
    pub status: ExitStatus,
    pub stderr: String,
}

/// Failure from running a supervised sidecar to completion.
#[derive(Debug)]
pub enum RunError {
    Cancelled,
    Io(io::Error),
    Message(String),
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("operation cancelled"),
            Self::Io(error) => write!(f, "{error}"),
            Self::Message(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for RunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for RunError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Run `command` to completion with stdin and stdout closed, passing each stderr line to
/// `on_line` as it arrives. When `cancellation` is requested the child is asked to end,
/// killed if it has not within [`GRACE`], and [`RunError::Cancelled`] is returned.
pub fn run(
    command: Command,
    cancellation: &CancellationToken,
    on_line: impl FnMut(&str),
) -> Result<Finished, RunError> {
    run_within(command, cancellation, GRACE, on_line)
}

/// [`run`], with `grace` for a cancelled child to end in.
pub fn run_within(
    mut command: Command,
    cancellation: &CancellationToken,
    grace: Duration,
    mut on_line: impl FnMut(&str),
) -> Result<Finished, RunError> {
    if cancellation.is_cancelled() {
        return Err(RunError::Cancelled);
    }
    let program = command.get_program().to_string_lossy().into_owned();
    let mut sidecar = Sidecar::start(
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped()),
    )
    .map_err(|error| RunError::Message(format!("{program} could not start: {error}")))?;
    let Some(stderr) = sidecar.stderr.take() else {
        sidecar.kill();
        return Err(RunError::Message(format!(
            "{program} stderr is unavailable"
        )));
    };
    let stopper = sidecar.stopper();
    let (sender, receiver) = mpsc::sync_channel::<String>(STDERR_QUEUE_CAPACITY);
    let reader = thread::spawn(move || {
        for line in BufReader::new(stderr)
            .lines()
            .map_while(std::io::Result::ok)
        {
            if sender.send(line).is_err() {
                break;
            }
        }
    });

    let mut tail = String::new();
    let mut drain = |tail: &mut String, wait: Duration| {
        let first = match receiver.recv_timeout(wait) {
            Ok(line) => Some(line),
            Err(mpsc::RecvTimeoutError::Timeout) => None,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                thread::sleep(wait);
                None
            }
        };
        for line in first.into_iter().chain(receiver.try_iter()) {
            append_bounded(tail, &line);
            on_line(&line);
        }
    };
    let outcome = loop {
        drain(&mut tail, Duration::ZERO);
        if cancellation.is_cancelled() {
            let asked = Instant::now();
            stopper.ask_to_end();
            while asked.elapsed() < grace && !stopper.has_ended() {
                drain(&mut tail, POLL_INTERVAL);
            }
            let mut read_out = || {
                let since = Instant::now();
                while !reader.is_finished() && since.elapsed() < LAST_WORDS {
                    drain(&mut tail, POLL_INTERVAL);
                }
                drain(&mut tail, Duration::ZERO);
            };
            if stopper.has_ended() {
                read_out();
            }
            sidecar.kill();
            read_out();
            break Err(RunError::Cancelled);
        }
        match sidecar.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => drain(&mut tail, POLL_INTERVAL),
            Err(error) => {
                sidecar.kill();
                break Err(error.into());
            }
        }
    };
    if outcome.is_ok() {
        while !reader.is_finished() {
            drain(&mut tail, POLL_INTERVAL);
        }
        let _ = reader.join();
        drain(&mut tail, Duration::ZERO);
    }
    outcome.map(|status| Finished {
        status,
        stderr: tail,
    })
}

/// Append `line` to `tail`, keeping only the last `MAX_STDERR_TAIL_BYTES`.
pub fn append_bounded(tail: &mut String, line: &str) {
    tail.push_str(line);
    tail.push('\n');
    if tail.len() > MAX_STDERR_TAIL_BYTES {
        let mut start = tail.len() - MAX_STDERR_TAIL_BYTES;
        while !tail.is_char_boundary(start) {
            start += 1;
        }
        tail.drain(..start);
    }
}
