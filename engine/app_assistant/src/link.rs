//! How the program that speaks MCP finds the running app, and stays connected: a file with a port and a key, and then
//! one connection for as long as the agent runs. Each message is a line of JSON.
//!
//! So no port has to be free or typed in, and either of the two can start first, or again. Of two running apps, the one
//! that was started last is used, as it wrote the file.
//!
//! This is the side of the agent. [`crate::server`] is that of the app.
//!
//! @design(assistant#connecting-a-model)

use std::{
    collections::HashMap,
    fs,
    io::{self, BufReader, Write as _},
    net::{Ipv4Addr, Shutdown, SocketAddr, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::waiting::lock;

/// How long the other side has to say who it is.
pub(crate) const GREETING_TIME: Duration = Duration::from_secs(5);
/// An app that crashed leaves its file behind, and nothing at that port.
const CONNECT_TIME: Duration = Duration::from_secs(1);
/// How often the agent looks for the app while it has nothing to ask, so that the user sees it there.
const LOOK_FOR_APP_EVERY: Duration = Duration::from_secs(2);
const LONGEST_NAME: usize = 40;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Address {
    pub port: u16,
    pub key: String,
}

impl Address {
    pub fn read(file: &Path) -> io::Result<Self> {
        Ok(serde_json::from_str(&fs::read_to_string(file)?)?)
    }
}

/// An agent, as it introduces itself.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Who {
    pub name: String,
    pub version: String,
}

impl Default for Who {
    fn default() -> Self {
        Self { name: "An agent".to_owned(), version: String::new() }
    }
}

impl Who {
    /// From `clientInfo`, which an MCP client sends first.
    pub fn from_client_info(info: &Value) -> Self {
        let text = |name: &str| info[name].as_str().map(short).filter(|text| !text.is_empty());
        Self {
            name: text("title").or_else(|| text("name")).unwrap_or_else(|| Self::default().name),
            version: text("version").unwrap_or_default(),
        }
    }
}

/// One line that isn't too long, as it is shown to the user.
fn short(text: &str) -> String {
    text.trim().chars().filter(|c| !c.is_control()).take(LONGEST_NAME).collect()
}

/// The first line of an agent. The app answers with [`Welcome`], or hangs up if the key is wrong.
#[derive(Serialize, Deserialize)]
pub(crate) struct Hello {
    pub key: String,
    pub who: Who,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Welcome {
    pub app: String,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Call {
    /// The answers come in the order in which they are done.
    pub id: u64,
    pub tool: String,
    pub args: Value,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Answered {
    pub id: u64,
    pub reply: Reply,
}

/// What a tool said, on its way to the model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Reply {
    pub text: String,
    pub is_error: bool,
    /// The bytes of a PNG.
    pub picture: Option<Vec<u8>>,
}

impl Reply {
    pub fn text(text: impl Into<String>) -> Self {
        Self { text: text.into(), is_error: false, picture: None }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self { is_error: true, ..Self::text(text) }
    }
}

pub(crate) fn send(mut stream: &TcpStream, message: &impl Serialize) -> io::Result<()> {
    // At once, or two threads could mix their lines
    stream.write_all((serde_json::to_string(message)? + "\n").as_bytes())
}

/// The next message, or `None` once the other side has hung up.
pub(crate) fn receive<T: DeserializeOwned>(reader: &mut impl io::BufRead) -> io::Result<Option<T>> {
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    Ok(Some(serde_json::from_str(&line)?))
}

/// In the home folder, as programs from the Microsoft Store see their own copy of `AppData`. `IMPEDANCE_LAB_ASSISTANT`
/// names another one.
pub fn default_file() -> Option<PathBuf> {
    if let Some(file) = std::env::var_os("IMPEDANCE_LAB_ASSISTANT") {
        return Some(file.into());
    }
    Some(
        std::env::home_dir()?
            .join(".impedance-lab")
            .join("assistant.json"),
    )
}

/// Who waits for an answer. `None` once the app has hung up.
type Waiting = Arc<Mutex<Option<HashMap<u64, mpsc::Sender<Reply>>>>>;

/// A connection to an app. It hangs up when the last call that uses it is done.
struct Link {
    address: Address,
    stream: TcpStream,
    writing: Mutex<()>,
    waiting: Waiting,
    next_id: AtomicU64,
}

impl Link {
    fn open(address: Address, who: Who) -> io::Result<Self> {
        let place = SocketAddr::from((Ipv4Addr::LOCALHOST, address.port));
        let stream = TcpStream::connect_timeout(&place, CONNECT_TIME)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(GREETING_TIME))?;
        send(&stream, &Hello { key: address.key.clone(), who })?;
        let mut reader = BufReader::new(stream.try_clone()?);
        if receive::<Welcome>(&mut reader)?.is_none() {
            return Err(io::Error::other("the app hung up"));
        }
        stream.set_read_timeout(None)?;
        let waiting: Waiting = Arc::new(Mutex::new(Some(HashMap::new())));
        let answers = Arc::clone(&waiting);
        thread::spawn(move || {
            while let Ok(Some(Answered { id, reply })) = receive(&mut reader) {
                let asked = lock(&answers).as_mut().and_then(|waiting| waiting.remove(&id));
                if let Some(asked) = asked {
                    // Nobody may listen any more
                    asked.send(reply).ok();
                }
            }
            // Drops the senders, which those who wait notice
            lock(&answers).take();
        });
        Ok(Self { address, stream, writing: Mutex::default(), waiting, next_id: AtomicU64::new(1) })
    }

    fn is_open(&self) -> bool {
        lock(&self.waiting).is_some()
    }

    /// `None` if the call didn't get to the app, so that it can be tried again.
    fn call(&self, tool: &str, args: &Value) -> Option<Reply> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (answer, answered) = mpsc::channel();
        lock(&self.waiting).as_mut()?.insert(id, answer);
        {
            let _one_at_a_time = lock(&self.writing);
            let call = Call { id, tool: tool.to_owned(), args: args.clone() };
            if send(&self.stream, &call).is_err() {
                return None;
            }
        }
        Some(answered.recv().unwrap_or_else(|_| {
            Reply::error(
                "The app was closed while it did this, or the user turned its connection for agents off. Call `look` to see \
                 if it is back",
            )
        }))
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        // The thread that reads has the stream too, so it isn't closed by itself
        self.stream.shutdown(Shutdown::Both).ok();
    }
}

/// The way of an agent to the app that is open, which can change.
pub struct Bridge {
    file: PathBuf,
    who: Mutex<Who>,
    link: Mutex<Option<Arc<Link>>>,
}

impl Bridge {
    /// `file` is where the app writes how to reach it.
    pub fn new(file: impl Into<PathBuf>) -> Arc<Self> {
        Arc::new(Self { file: file.into(), who: Mutex::default(), link: Mutex::default() })
    }

    /// The agent says who it is. From now on the app is looked for, so that the user sees that the agent is there before
    /// it asks something.
    pub fn introduce(self: &Arc<Self>, who: Who) {
        *lock(&self.who) = who;
        // As long as the agent
        let bridge = Arc::downgrade(self);
        thread::spawn(move || {
            while let Some(bridge) = bridge.upgrade() {
                if let Err(e) = bridge.link() {
                    log::debug!("no app yet: {e}");
                }
                drop(bridge);
                thread::sleep(LOOK_FOR_APP_EVERY);
            }
        });
    }

    /// The connection to the app that wrote the file last.
    fn link(&self) -> io::Result<Arc<Link>> {
        let mut link = lock(&self.link);
        let open = link.as_ref().filter(|link| link.is_open());
        let address = match (Address::read(&self.file), open) {
            (Ok(address), Some(open)) if open.address != address => address,
            (_, Some(open)) => return Ok(Arc::clone(open)),
            (address, None) => address?,
        };
        let new = Arc::new(Link::open(address, lock(&self.who).clone())?);
        *link = Some(Arc::clone(&new));
        Ok(new)
    }

    /// Calls a tool of the running app, and waits for the answer.
    pub fn call(&self, tool: &str, args: &Value) -> Reply {
        // The app may have closed since the last call, and be open again
        for _ in 0..2 {
            match self.link() {
                Ok(link) => {
                    if let Some(reply) = link.call(tool, args) {
                        return reply;
                    }
                    lock(&self.link).take();
                }
                Err(e) => log::info!("no answer from the app: {e}"),
            }
        }
        Reply::error(
            "Impedance Lab isn't open, or its connection for agents is off. Ask the user to open the app, or to turn it on \
             there: with the robot at the top right",
        )
    }
}
