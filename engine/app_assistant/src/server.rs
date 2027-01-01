//! The side of the app: lets agents connect while it is on, knows who is there and what they call, and can be turned
//! off. It has no window, and is told how to answer, so it can be tested without an app.
//!
//! @design(assistant#connecting-a-model)

use std::{
    collections::VecDeque,
    fs,
    hash::{BuildHasher as _, RandomState},
    io::{self, BufReader, Read as _, Write as _},
    net::{Ipv4Addr, Shutdown, TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use serde_json::Value;

use crate::{
    link::{Address, Answered, Call, GREETING_TIME, Hello, Reply, Welcome, Who, receive, send},
    waiting::lock,
};

/// How often the app checks that agents still find it, and not another window.
const CHECK_FILE_EVERY: Duration = Duration::from_secs(2);
/// The most calls that are kept.
const MOST_CALLS: usize = 200;
/// The longest first line. Who sends it may not have the key.
const LONGEST_HELLO: u64 = 4096;
const LONGEST_INPUT: usize = 120;

/// Answers the calls of one agent. It is dropped when the agent leaves.
pub trait Desk: Send + Sync {
    fn call(&self, tool: &str, args: &Value) -> Reply;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    Off,
    On {
        port: u16,
        /// Another window of the app was opened later, and agents go there.
        is_elsewhere: bool,
    },
    Failed(String),
}

/// An agent that is connected.
#[derive(Clone, Debug)]
pub struct Agent {
    pub number: u64,
    pub who: Who,
    pub since: Instant,
    pub calls: usize,
    pub errors: usize,
}

/// A call of a tool.
#[derive(Clone, Debug)]
pub struct CallRecord {
    pub number: u64,
    /// The number of the agent.
    pub agent: u64,
    pub who: String,
    pub tool: String,
    /// What the tool was given, shortened.
    pub input: String,
    pub at: Instant,
    /// `None` while it runs.
    pub took: Option<Duration>,
    /// What went wrong, as the agent was told.
    pub error: Option<String>,
}

#[derive(Default)]
struct State {
    running: Option<Running>,
    /// Why it couldn't start.
    failed: Option<String>,
    is_elsewhere: bool,
    agents: Vec<(Agent, TcpStream)>,
    calls: VecDeque<CallRecord>,
    next_agent: u64,
    next_call: u64,
}

/// What ends with [`Server::stop`].
struct Running {
    address: Address,
    is_over: Arc<AtomicBool>,
    listens: JoinHandle<()>,
    /// Ends the thread that checks the file, when it is dropped.
    _checks: mpsc::Sender<()>,
}

type Open = dyn Fn(&Who) -> Box<dyn Desk> + Send + Sync;

struct Shared {
    file: PathBuf,
    open: Box<Open>,
    /// Called when there is something new to show.
    changed: Box<dyn Fn() + Send + Sync>,
    allows_screenshots: AtomicBool,
    state: Mutex<State>,
}

#[derive(Clone)]
pub struct Server {
    shared: Arc<Shared>,
}

impl Server {
    /// It is off. `file` is where agents look for the app, `open` gives a new agent who answers it, and `changed` is called
    /// from another thread when there is something new to show.
    pub fn new(
        file: impl Into<PathBuf>,
        open: impl Fn(&Who) -> Box<dyn Desk> + Send + Sync + 'static,
        changed: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                file: file.into(),
                open: Box::new(open),
                changed: Box::new(changed),
                allows_screenshots: AtomicBool::new(true),
                state: Mutex::default(),
            }),
        }
    }

    /// Lets agents connect, at `port` or any that is free. What went wrong is in [`Self::status`].
    pub fn start(&self, port: Option<u16>) {
        self.stop();
        let result = self.listen(port.unwrap_or(0));
        let mut state = self.shared.state();
        match result {
            Ok(running) => state.running = Some(running),
            Err(e) => {
                state.failed = Some(match (port, e.kind()) {
                    (Some(port), io::ErrorKind::AddrInUse | io::ErrorKind::PermissionDenied) => {
                        format!("Port {port} is used by another program")
                    }
                    _ => e.to_string(),
                });
            }
        }
        drop(state);
        (self.shared.changed)();
    }

    fn listen(&self, port: u16) -> io::Result<Running> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
        // `RandomState` is seeded by the system. Good enough to keep websites out, which can't read the file
        let key = format!(
            "{:016x}{:016x}",
            RandomState::new().hash_one(1),
            RandomState::new().hash_one(2)
        );
        let address = Address { port: listener.local_addr()?.port(), key };
        write(&self.shared.file, &address)?;
        let is_over = Arc::new(AtomicBool::new(false));
        let listens = {
            let (shared, address, is_over) = (Arc::clone(&self.shared), address.clone(), Arc::clone(&is_over));
            thread::spawn(move || {
                for stream in listener.incoming() {
                    if is_over.load(Ordering::SeqCst) {
                        return;
                    }
                    let Ok(stream) = stream else { continue };
                    let (shared, key, is_over) = (Arc::clone(&shared), address.key.clone(), Arc::clone(&is_over));
                    thread::spawn(move || {
                        if let Err(e) = shared.serve(stream, &key, &is_over) {
                            log::info!("an agent is gone: {e}");
                        }
                    });
                }
            })
        };
        let (checks, is_stopped) = mpsc::channel::<()>();
        let (shared, mine) = (Arc::clone(&self.shared), address.clone());
        thread::spawn(move || {
            while is_stopped.recv_timeout(CHECK_FILE_EVERY) == Err(mpsc::RecvTimeoutError::Timeout) {
                shared.check_file(&mine);
            }
        });
        Ok(Running { address, is_over, listens, _checks: checks })
    }

    /// Hangs up, and lets nobody connect. The calls stay in [`Self::calls`].
    pub fn stop(&self) {
        let mut state = self.shared.state();
        (state.failed, state.is_elsewhere) = (None, false);
        let running = state.running.take();
        for (_, stream) in state.agents.drain(..) {
            stream.shutdown(Shutdown::Both).ok();
        }
        drop(state);
        let Some(running) = running else { return };
        running.is_over.store(true, Ordering::SeqCst);
        // It waits for a connection, so make one
        if TcpStream::connect((Ipv4Addr::LOCALHOST, running.address.port)).is_ok() {
            // Afterwards the port is free
            running.listens.join().ok();
        }
        if Address::read(&self.shared.file).is_ok_and(|address| address == running.address) {
            fs::remove_file(&self.shared.file).ok();
        }
        (self.shared.changed)();
    }

    /// Agents that went to another window of the app come here.
    pub fn take_over(&self) {
        let mut state = self.shared.state();
        let Some(running) = &state.running else { return };
        match write(&self.shared.file, &running.address) {
            Ok(()) => state.is_elsewhere = false,
            Err(e) => log::warn!("can't write how to reach the app: {e}"),
        }
    }

    pub fn allow_screenshots(&self, is_allowed: bool) {
        self.shared.allows_screenshots.store(is_allowed, Ordering::Relaxed);
    }

    pub fn status(&self) -> Status {
        let state = self.shared.state();
        match (&state.running, &state.failed) {
            (Some(running), _) => Status::On { port: running.address.port, is_elsewhere: state.is_elsewhere },
            (None, Some(why)) => Status::Failed(why.clone()),
            (None, None) => Status::Off,
        }
    }

    /// Those who are connected, the first one first.
    pub fn agents(&self) -> Vec<Agent> {
        self.shared.state().agents.iter().map(|(agent, _)| agent.clone()).collect()
    }

    /// The last calls of all agents, the newest first.
    pub fn calls(&self) -> Vec<CallRecord> {
        self.shared.state().calls.iter().rev().cloned().collect()
    }
}

impl Shared {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        lock(&self.state)
    }

    fn check_file(&self, mine: &Address) {
        let found = Address::read(&self.file);
        let mut state = self.state();
        if state.running.as_ref().is_none_or(|running| running.address != *mine) {
            return;
        }
        let is_elsewhere = match found {
            Ok(address) => address != *mine,
            // The window that had the agents is closed
            Err(e) if e.kind() == io::ErrorKind::NotFound => write(&self.file, mine).is_err(),
            Err(_) => return,
        };
        if std::mem::replace(&mut state.is_elsewhere, is_elsewhere) != is_elsewhere {
            drop(state);
            (self.changed)();
        }
    }

    /// Answers one agent until it hangs up.
    fn serve(self: &Arc<Self>, stream: TcpStream, key: &str, is_over: &AtomicBool) -> io::Result<()> {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(GREETING_TIME))?;
        let hello: Option<Hello> = receive(&mut BufReader::new((&stream).take(LONGEST_HELLO)))?;
        let Some(Hello { who, .. }) = hello.filter(|hello| hello.key == key) else {
            return Err(io::Error::other("wrong key"));
        };
        stream.set_read_timeout(None)?;
        let desk: Arc<dyn Desk> = (self.open)(&who).into();
        let number = {
            let mut state = self.state();
            if is_over.load(Ordering::SeqCst) || state.running.is_none() {
                return Ok(());
            }
            state.next_agent += 1;
            let number = state.next_agent;
            let agent = Agent { number, who: who.clone(), since: Instant::now(), calls: 0, errors: 0 };
            state.agents.push((agent, stream.try_clone()?));
            number
        };
        (self.changed)();
        let result = self.answer_all(&stream, number, &who, &desk);
        self.state().agents.retain(|(agent, _)| agent.number != number);
        (self.changed)();
        result
    }

    fn answer_all(self: &Arc<Self>, stream: &TcpStream, agent: u64, who: &Who, desk: &Arc<dyn Desk>) -> io::Result<()> {
        send(stream, &Welcome { app: "Impedance Lab".to_owned() })?;
        let mut reader = BufReader::new(stream.try_clone()?);
        let writing = Arc::new(Mutex::new(stream.try_clone()?));
        // Each call has a thread, as `wait_for` takes long and others are of use meanwhile
        while let Some(call) = receive::<Call>(&mut reader)? {
            let (shared, desk, writing) = (Arc::clone(self), Arc::clone(desk), Arc::clone(&writing));
            let record = self.begin(agent, who, &call);
            thread::spawn(move || {
                let is_refused = call.tool == "screenshot" && !shared.allows_screenshots.load(Ordering::Relaxed);
                let reply = if is_refused {
                    Reply::error("The user has turned screenshots off. Use `look`")
                } else {
                    desk.call(&call.tool, &call.args)
                };
                shared.end(agent, record, &reply);
                if let Err(e) = send(&lock(&writing), &Answered { id: call.id, reply }) {
                    log::info!("an agent didn't wait for its answer: {e}");
                }
            });
        }
        Ok(())
    }

    /// Notes that a call has begun, and returns its number.
    fn begin(&self, agent: u64, who: &Who, call: &Call) -> u64 {
        let mut state = self.state();
        state.next_call += 1;
        let number = state.next_call;
        state.calls.push_back(CallRecord {
            number,
            agent,
            who: who.name.clone(),
            tool: call.tool.clone(),
            input: input_text(&call.args),
            at: Instant::now(),
            took: None,
            error: None,
        });
        let excess = state.calls.len().saturating_sub(MOST_CALLS);
        state.calls.drain(..excess);
        if let Some((agent, _)) = state.agents.iter_mut().find(|(known, _)| known.number == agent) {
            agent.calls += 1;
        }
        drop(state);
        (self.changed)();
        number
    }

    fn end(&self, agent: u64, call: u64, reply: &Reply) {
        let mut state = self.state();
        if let Some(call) = state.calls.iter_mut().find(|known| known.number == call) {
            call.took = Some(call.at.elapsed());
            call.error = reply.is_error.then(|| reply.text.clone());
        }
        if reply.is_error && let Some((agent, _)) = state.agents.iter_mut().find(|(known, _)| known.number == agent) {
            agent.errors += 1;
        }
        drop(state);
        (self.changed)();
    }
}

/// What a tool was given, in a line: `about: W, seconds: 20`.
fn input_text(args: &Value) -> String {
    let text = |value: &Value| value.as_str().map_or_else(|| value.to_string(), str::to_owned);
    let all = match args {
        Value::Object(args) => {
            let args = args.iter().map(|(name, value)| format!("{name}: {}", text(value)));
            args.collect::<Vec<_>>().join(", ")
        }
        Value::Null => String::new(),
        other => text(other),
    };
    let mut line: String = all.chars().map(|c| if c.is_control() { ' ' } else { c }).take(LONGEST_INPUT).collect();
    if all.chars().nth(LONGEST_INPUT).is_some() {
        line.push('…');
    }
    line
}

/// Tells agents where the app is. Nobody can read half of it, and no other user of the computer any of it.
fn write(file: &Path, address: &Address) -> io::Result<()> {
    if let Some(folder) = file.parent() {
        fs::create_dir_all(folder)?;
    }
    let new = file.with_added_extension(format!("{}.new", address.port));
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(&new)?.write_all(serde_json::to_string(address)?.as_bytes())?;
    fs::rename(&new, file)
}
