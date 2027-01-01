//! How the program that speaks MCP finds the running app: a file with a port and a key. One request per connection, each
//! a line of JSON.
//!
//! So no port has to be free or typed in, and either of the two can start first. Of two running apps, the one that was
//! started last is used, as it wrote the file.
//!
//! @design(assistant#connecting-a-model)

use std::{
    fs,
    hash::{BuildHasher as _, RandomState},
    io::{self, BufRead as _, BufReader, Write as _},
    net::{Ipv4Addr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{assistant::Assistant, tools::Answer};

#[derive(Serialize, Deserialize)]
struct Address {
    port: u16,
    key: String,
}

#[derive(Serialize, Deserialize)]
struct Call {
    key: String,
    tool: String,
    args: Value,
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
    pub fn error(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: true,
            picture: None,
        }
    }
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

/// Answers from now on, on threads of its own.
pub fn serve(assistant: Assistant, file: &Path) -> io::Result<()> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    // `RandomState` is seeded by the system. Good enough to keep websites out, which can't read the file
    let key = format!(
        "{:016x}{:016x}",
        RandomState::new().hash_one(1),
        RandomState::new().hash_one(2)
    );
    let address = Address {
        port: listener.local_addr()?.port(),
        key: key.clone(),
    };
    if let Some(folder) = file.parent() {
        fs::create_dir_all(folder)?;
    }
    fs::write(file, serde_json::to_string(&address)?)?;
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (assistant, key) = (assistant.clone(), key.clone());
            thread::spawn(move || {
                if let Err(e) = answer(&assistant, &key, stream) {
                    log::warn!("the assistant could not answer: {e}");
                }
            });
        }
    });
    Ok(())
}

fn answer(assistant: &Assistant, key: &str, stream: TcpStream) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut line = String::new();
    BufReader::new(&stream).read_line(&mut line)?;
    let call: Call = serde_json::from_str(&line)?;
    if call.key != key {
        return Err(io::Error::other("wrong key"));
    }
    let reply = match assistant.call(&call.tool, &call.args) {
        Ok(Answer::Text(text)) => Reply {
            text,
            is_error: false,
            picture: None,
        },
        Ok(Answer::Picture(png)) => Reply {
            text: String::new(),
            is_error: false,
            picture: Some(png.bytes),
        },
        Err(text) => Reply::error(text),
    };
    writeln!(&stream, "{}", serde_json::to_string(&reply)?)
}

/// Calls a tool of the running app.
pub fn call(file: &Path, tool: &str, args: Value) -> Reply {
    let ask = || -> io::Result<Reply> {
        let address: Address = serde_json::from_str(&fs::read_to_string(file)?)?;
        let stream = TcpStream::connect((Ipv4Addr::LOCALHOST, address.port))?;
        let call = Call {
            key: address.key,
            tool: tool.to_owned(),
            args,
        };
        writeln!(&stream, "{}", serde_json::to_string(&call)?)?;
        let mut line = String::new();
        BufReader::new(&stream).read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    };
    ask().unwrap_or_else(|e| {
        log::info!("no answer from the app: {e}");
        Reply::error(
            "Impedance Lab isn't running, or its assistant is off. Ask the user to start it with `workbench_app \
             --assistant`",
        )
    })
}
