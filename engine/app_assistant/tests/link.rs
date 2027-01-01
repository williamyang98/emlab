//! Agents and an app that find each other through a file, without a window.

use std::{
    fs,
    io::{Read as _, Write as _},
    net::{Ipv4Addr, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use app_assistant::{
    link::{Bridge, Reply, Who},
    server::{Desk, Server, Status},
};
use serde_json::{Value, json};

/// Each test has a file of its own.
struct Folder(PathBuf);

impl Folder {
    fn new(test: &str) -> Self {
        let folder = std::env::temp_dir().join(format!("impedance-lab-{test}-{}", std::process::id()));
        fs::remove_dir_all(&folder).ok();
        Self(folder)
    }

    fn file(&self) -> PathBuf {
        self.0.join("assistant.json")
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).ok();
    }
}

/// Says who asked, and what.
struct Echo {
    app: &'static str,
    who: String,
    open: Arc<AtomicUsize>,
}

impl Desk for Echo {
    fn call(&self, tool: &str, args: &Value) -> Reply {
        match tool {
            "slow" => thread::sleep(Duration::from_millis(args["ms"].as_u64().unwrap())),
            "fail" => return Reply::error("no"),
            _ => {}
        }
        Reply::text(format!("{}: {} asked {tool}", self.app, self.who))
    }
}

impl Drop for Echo {
    fn drop(&mut self) {
        self.open.fetch_sub(1, Ordering::SeqCst);
    }
}

fn app(name: &'static str, file: &Path) -> (Server, Arc<AtomicUsize>) {
    let desks = Arc::new(AtomicUsize::new(0));
    let open = Arc::clone(&desks);
    let desk = move |who: &Who| -> Box<dyn Desk> {
        open.fetch_add(1, Ordering::SeqCst);
        Box::new(Echo { app: name, who: who.name.clone(), open: Arc::clone(&open) })
    };
    (Server::new(file, desk, || ()), desks)
}

fn who(name: &str) -> Who {
    Who::from_client_info(&json!({"name": name, "version": "1.2"}))
}

fn wait_until(what: &str, is_so: impl Fn() -> bool) {
    let start = Instant::now();
    while !is_so() {
        assert!(start.elapsed() < Duration::from_secs(10), "{what}");
        thread::sleep(Duration::from_millis(10));
    }
}

fn names(server: &Server) -> Vec<String> {
    server.agents().into_iter().map(|agent| agent.who.name).collect()
}

fn port(server: &Server) -> u16 {
    match server.status() {
        Status::On { port, .. } => port,
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_app_shows_who_is_connected_and_what_they_call() {
    let folder = Folder::new("shows");
    let (server, desks) = app("app", &folder.file());
    server.start(None);
    let (one, two) = (Bridge::new(folder.file()), Bridge::new(folder.file()));
    one.introduce(who("One"));
    wait_until("it connects before it asks", || names(&server) == ["One"]);
    two.introduce(who("Two"));
    wait_until("several can", || names(&server) == ["One", "Two"]);

    assert_eq!(one.call("look", &json!({"about": "W"})).text, "app: One asked look");
    let failed = two.call("fail", &json!({}));
    assert!(failed.is_error && failed.text == "no");
    let agents = server.agents();
    assert_eq!((agents[0].calls, agents[0].errors), (1, 0));
    assert_eq!((agents[1].calls, agents[1].errors), (1, 1));
    assert_eq!(agents[0].who.version, "1.2");
    let calls = server.calls();
    assert_eq!((calls[0].who.as_str(), calls[0].error.as_deref()), ("Two", Some("no")), "the newest is first");
    assert_eq!((calls[1].tool.as_str(), calls[1].input.as_str()), ("look", "about: W"));
    assert!(calls.iter().all(|call| call.took.is_some()));

    drop(one);
    wait_until("it is gone", || names(&server) == ["Two"]);
    wait_until("and nobody answers it any more", || desks.load(Ordering::SeqCst) == 1);
}

#[test]
fn a_slow_call_holds_up_no_other() {
    let folder = Folder::new("slow");
    let (server, _) = app("app", &folder.file());
    server.start(None);
    let bridge = Bridge::new(folder.file());
    thread::scope(|scope| {
        let slow = scope.spawn(|| bridge.call("slow", &json!({"ms": 1500})));
        wait_until("it runs", || server.calls().iter().any(|call| call.took.is_none()));
        assert!(!bridge.call("look", &Value::Null).is_error);
        assert!(!slow.is_finished(), "the other one had to wait");
        assert_eq!(slow.join().unwrap().text, "app: An agent asked slow");
    });
    assert_eq!(server.agents().len(), 1, "both calls are of the same agent");
}

#[test]
fn an_agent_finds_an_app_that_starts_later_or_again() {
    let folder = Folder::new("later");
    let bridge = Bridge::new(folder.file());
    bridge.introduce(who("One"));
    let reply = bridge.call("look", &Value::Null);
    assert!(reply.is_error && reply.text.contains("isn't open"), "{}", reply.text);

    let (server, _) = app("first", &folder.file());
    server.start(None);
    assert_eq!(bridge.call("look", &Value::Null).text, "first: One asked look");
    server.stop();
    assert_eq!(server.status(), Status::Off);
    assert!(server.agents().is_empty() && !folder.file().exists());
    assert!(bridge.call("look", &Value::Null).is_error, "it is off");
    server.start(None);
    wait_until("it connects again by itself", || names(&server) == ["One"]);
    assert_eq!(server.calls().len(), 1, "what was called before is still there");
}

#[test]
fn a_call_ends_when_the_server_is_turned_off() {
    let folder = Folder::new("ends");
    let (server, _) = app("app", &folder.file());
    server.start(None);
    let bridge = Bridge::new(folder.file());
    thread::scope(|scope| {
        let call = scope.spawn(|| bridge.call("slow", &json!({"ms": 4000})));
        wait_until("it runs", || !server.calls().is_empty());
        let start = Instant::now();
        server.stop();
        let reply = call.join().unwrap();
        assert!(reply.is_error && reply.text.contains("turned its connection for agents off"), "{}", reply.text);
        assert!(start.elapsed() < Duration::from_secs(2), "it waited for the tool");
    });
}

#[test]
fn agents_go_to_the_window_that_was_opened_last() {
    let folder = Folder::new("windows");
    let (old, _) = app("old", &folder.file());
    old.start(None);
    let bridge = Bridge::new(folder.file());
    bridge.introduce(who("One"));
    assert_eq!(bridge.call("look", &Value::Null).text, "old: One asked look");

    let (new, _) = app("new", &folder.file());
    new.start(None);
    wait_until("it moves over", || names(&new) == ["One"] && names(&old).is_empty());
    wait_until("the old one knows", || matches!(old.status(), Status::On { is_elsewhere: true, .. }));
    old.take_over();
    assert_eq!(bridge.call("look", &Value::Null).text, "old: One asked look");
    assert!(matches!(old.status(), Status::On { is_elsewhere: false, .. }));

    // The one that has them closes, and the other is still there
    wait_until("the new one knows", || matches!(new.status(), Status::On { is_elsewhere: true, .. }));
    old.stop();
    wait_until("they come back", || names(&new) == ["One"]);
}

#[test]
fn nobody_gets_in_without_the_key() {
    let folder = Folder::new("key");
    let (server, desks) = app("app", &folder.file());
    server.start(None);
    let long = "x".repeat(10_000);
    for hello in [
        "{\"key\": \"wrong\", \"who\": {\"name\": \"Thief\", \"version\": \"\"}}\n",
        "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n",
        &format!("{long}\n"),
    ] {
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port(&server))).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        stream.write_all(hello.as_bytes()).unwrap();
        let mut answer = Vec::new();
        // The system may say that the connection was reset, as not all of it was read
        stream.read_to_end(&mut answer).ok();
        assert_eq!(answer, b"", "{}", &hello[..20]);
    }
    assert!(server.agents().is_empty());
    assert_eq!(desks.load(Ordering::SeqCst), 0);
}

#[test]
fn a_port_can_be_fixed_and_may_be_taken() {
    let (one, two) = (Folder::new("port-1"), Folder::new("port-2"));
    let (first, _) = app("first", &one.file());
    first.start(None);
    let taken = port(&first);
    let (second, _) = app("second", &two.file());
    second.start(Some(taken));
    let Status::Failed(why) = second.status() else { panic!("{:?}", second.status()) };
    assert!(why.contains(&taken.to_string()), "{why}");
    assert!(!two.file().exists());
    first.stop();
    second.start(Some(taken));
    assert_eq!(port(&second), taken, "it is free again at once");
}

#[test]
fn screenshots_can_be_refused() {
    let folder = Folder::new("pictures");
    let (server, _) = app("app", &folder.file());
    server.start(None);
    let bridge = Bridge::new(folder.file());
    assert!(!bridge.call("screenshot", &Value::Null).is_error);
    server.allow_screenshots(false);
    assert!(bridge.call("screenshot", &Value::Null).is_error);
    assert!(!bridge.call("look", &Value::Null).is_error);
}
