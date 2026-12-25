//! Which build this is, and the update check: at most once a day, `build.json` is read from the
//! chosen channel's GitHub release, and a notice offers a later build, linking to the release page.
//! Check Now asks at once, whatever the day's limit and the on/off say, and answers beside it.
//! Nothing about the user is sent, and nothing is downloaded or installed. The choices and the last
//! check are kept in a small file of their own.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// CI's build number (the workflow's run number), 0 for a build by hand.
pub fn build() -> u32 {
    option_env!("APP_BUILD")
        .and_then(|b| b.parse().ok())
        .unwrap_or(0)
}

/// "release", "dev" or, for a build by hand, "local".
pub fn channel() -> &'static str {
    match (build(), option_env!("APP_CHANNEL")) {
        (0, _) => "local",
        (_, Some("release")) => "release",
        (_, Some("dev")) => "dev",
        _ => "local",
    }
}

/// What the About dialog says: "Version 0.1.0 · Build 368 · Dev", a release without the channel,
/// or "Version 0.1.0 · Local build".
pub fn version_line(version: &str, build: u32, channel: &str) -> String {
    match channel {
        "release" if build > 0 => format!("Version {version} · Build {build}"),
        "dev" if build > 0 => format!("Version {version} · Build {build} · Dev"),
        _ => format!("Version {version} · Local build"),
    }
}

/// A build a channel's `build.json` describes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Published {
    pub version: String,
    pub build: u32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct State {
    /// On or off, once picked; until then on, except in a local build.
    check: Option<bool>,
    /// "release" or "dev"; empty follows the build's own.
    channel: String,
    /// The build whose notice was closed: it and older ones stay hidden.
    dismissed: u32,
    /// Each channel's last check: when, and what it found.
    checked: BTreeMap<String, Checked>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Checked {
    at: u64,
    latest: Published,
}

const DAY: u64 = 24 * 60 * 60;

/// The update choices and last checks of one app. `repo` is "owner/name" on GitHub.
pub struct Updates {
    path: PathBuf,
    repo: &'static str,
    state: State,
}

impl Updates {
    pub fn load(path: impl Into<PathBuf>, repo: &'static str) -> Self {
        let path = path.into();
        let state = read(&path);
        Self { path, repo, state }
    }

    /// Reads the file again (a background check, or another instance, may have written it).
    pub fn reload(&mut self) {
        self.state = read(&self.path);
    }

    pub fn enabled(&self) -> bool {
        self.state.check.unwrap_or(channel() != "local")
    }

    /// The channel checked: "release" or "dev".
    pub fn chosen_channel(&self) -> &'static str {
        channel_for(&self.state.channel, channel())
    }

    pub fn set_enabled(&mut self, on: bool) {
        self.change(|state| state.check = Some(on));
    }

    pub fn set_channel(&mut self, channel: &str) {
        let channel = channel.to_owned();
        self.change(|state| state.channel = channel);
    }

    /// The build the notice offers, if any.
    pub fn notice(&self, version: &str) -> Option<Published> {
        if !self.enabled() {
            return None;
        }
        let latest = &self.state.checked.get(self.chosen_channel())?.latest;
        offered(latest, version, build(), self.state.dismissed).then(|| latest.clone())
    }

    /// Hides the current notice until there's a later build.
    pub fn dismiss(&mut self) {
        let channel = self.chosen_channel();
        self.change(|state| {
            if let Some(checked) = state.checked.get(channel) {
                state.dismissed = checked.latest.build;
            }
        });
    }

    /// The chosen channel's release page, which the notice opens.
    pub fn page_url(&self) -> String {
        let repo = self.repo;
        match self.chosen_channel() {
            "dev" => format!("https://github.com/{repo}/releases/tag/dev"),
            _ => format!("https://github.com/{repo}/releases/latest"),
        }
    }

    /// Starts a check on a thread of its own, if it's on and a day has passed since the last;
    /// `found` is called (on that thread) once a newer answer is in the file. Failures are silent.
    pub fn check(&mut self, found: impl FnOnce() + Send + 'static) {
        self.reload();
        let channel = self.chosen_channel();
        let now = now();
        let last = self.state.checked.get(channel).map_or(0, |c| c.at);
        if !self.enabled() || (now >= last && now - last < DAY) {
            return;
        }
        self.request(channel, now, |latest| {
            if latest.is_some() {
                found();
            }
        });
    }

    /// Checks at once, however lately it was done and with the daily check off too. `done` gets (on
    /// the check's thread) what the channel has, or nothing without an answer.
    pub fn check_now(&mut self, done: impl FnOnce(Option<Published>) + Send + 'static) {
        self.reload();
        let channel = self.chosen_channel();
        self.request(channel, now(), done);
    }

    fn request(
        &mut self,
        channel: &'static str,
        now: u64,
        done: impl FnOnce(Option<Published>) + Send + 'static,
    ) {
        // Claimed first, so another instance doesn't check too; a failed check waits a day as well.
        self.change(|state| state.checked.entry(channel.to_owned()).or_default().at = now);
        let (path, repo) = (self.path.clone(), self.repo);
        std::thread::spawn(move || {
            let url = match channel {
                "dev" => format!("https://github.com/{repo}/releases/download/dev/build.json"),
                _ => format!("https://github.com/{repo}/releases/latest/download/build.json"),
            };
            let latest = fetch(&url).and_then(|text| parse(&text, channel));
            if let Some(latest) = latest.clone() {
                let mut updates = Updates::load(path, repo);
                updates.change(|state| {
                    state.checked.entry(channel.to_owned()).or_default().latest = latest;
                });
            }
            done(latest);
        });
    }

    /// Changes the file: read again first, so another instance's choices aren't undone.
    fn change(&mut self, change: impl FnOnce(&mut State)) {
        self.reload();
        change(&mut self.state);
        let Ok(json) = serde_json::to_string_pretty(&self.state) else {
            return;
        };
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let temporary = self.path.with_extension("json.tmp");
        if std::fs::write(&temporary, json).is_ok() {
            let _ = std::fs::rename(&temporary, &self.path);
        }
    }
}

/// What the window shows of the check.
pub struct Shown {
    pub check: bool,
    pub dev: bool,
    /// "" when there's nothing newer.
    pub notice: String,
    /// What's beside Check Now: how the check went, or when one happens.
    pub status: String,
    /// The chosen channel has a later build, to open (one whose notice was closed too).
    pub newer: bool,
}

/// A check the user asked for, by the channel it was for.
#[derive(Clone, Debug, PartialEq)]
enum Asked {
    No,
    Checking(&'static str),
    Answered(&'static str, Option<Published>),
}

/// The check of a running app: [`Watch::tick`] it every few seconds from the UI thread.
pub struct Watch {
    updates: Updates,
    found: Arc<AtomicBool>,
    asked: Arc<Mutex<Asked>>,
    name: &'static str,
    version: &'static str,
    since: Instant,
}

impl Watch {
    /// Loads the choices from `path` and starts the launch's check.
    pub fn new(
        path: impl Into<PathBuf>,
        repo: &'static str,
        name: &'static str,
        version: &'static str,
    ) -> Self {
        let mut watch = Self {
            updates: Updates::load(path, repo),
            found: Arc::default(),
            asked: Arc::new(Mutex::new(Asked::No)),
            name,
            version,
            since: Instant::now(),
        };
        watch.check();
        watch
    }

    pub fn shown(&mut self) -> Shown {
        self.updates.reload();
        let channel = self.updates.chosen_channel();
        let asked = self.asked.lock().map_or(Asked::No, |asked| asked.clone());
        let known = self.updates.state.checked.get(channel).map(|c| &c.latest);
        let (status, newer) = status(
            &asked,
            channel,
            self.updates.enabled(),
            known,
            self.version,
            build(),
        );
        Shown {
            status,
            newer,
            check: self.updates.enabled(),
            dev: channel == "dev",
            notice: self
                .updates
                .notice(self.version)
                .map(|new| format!("{} {} build {} is out", self.name, new.version, new.build))
                .unwrap_or_default(),
        }
    }

    pub fn set_enabled(&mut self, on: bool) {
        self.updates.set_enabled(on);
        self.check();
    }

    pub fn set_dev(&mut self, dev: bool) {
        self.updates
            .set_channel(if dev { "dev" } else { "release" });
        if let Ok(mut asked) = self.asked.lock() {
            *asked = Asked::No;
        }
        self.check();
    }

    /// Check Now: asks at once; [`Watch::tick`] says when the answer is there.
    pub fn check_now(&mut self) {
        let channel = self.updates.chosen_channel();
        if let Ok(mut asked) = self.asked.lock() {
            if *asked == Asked::Checking(channel) {
                return;
            }
            *asked = Asked::Checking(channel);
        }
        self.since = Instant::now();
        let (asked, found) = (self.asked.clone(), self.found.clone());
        let done = move |latest| {
            if let Ok(mut asked) = asked.lock()
                && *asked == Asked::Checking(channel)
            {
                *asked = Asked::Answered(channel, latest);
            }
            found.store(true, Ordering::Release);
        };
        self.updates.check_now(done);
    }

    pub fn dismiss(&mut self) {
        self.updates.dismiss();
    }

    pub fn page_url(&self) -> String {
        self.updates.page_url()
    }

    /// For an app left running: checks hourly (which asks at most once a day); true when a check
    /// has answered and [`Watch::shown`] should be read again.
    pub fn tick(&mut self) -> bool {
        if self.since.elapsed() >= Duration::from_secs(3600) {
            self.check();
        }
        self.found.swap(false, Ordering::AcqRel)
    }

    fn check(&mut self) {
        self.since = Instant::now();
        let found = self.found.clone();
        self.updates
            .check(move || found.store(true, Ordering::Release));
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The line beside Check Now, and whether there's a later build to open.
fn status(
    asked: &Asked,
    channel: &str,
    enabled: bool,
    known: Option<&Published>,
    version: &str,
    build: u32,
) -> (String, bool) {
    match asked {
        Asked::Checking(c) if *c == channel => return ("Checking…".into(), false),
        Asked::Answered(c, None) if *c == channel => {
            return ("No answer, or no build there yet".into(), false);
        }
        _ => {}
    }
    if let Some(latest) = known.filter(|l| offered(l, version, build, 0)) {
        return (format!("Build {} is out", latest.build), true);
    }
    let line = match asked {
        Asked::Answered(c, Some(latest)) if *c == channel => {
            if build > 0 {
                "You have the latest build".into()
            } else {
                format!("The latest is build {}", latest.build)
            }
        }
        _ if enabled => "Also once a day by itself".into(),
        _ => "Only when you ask".into(),
    };
    (line, false)
}

fn read(path: &Path) -> State {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

fn channel_for(chosen: &str, own: &str) -> &'static str {
    match (chosen, own) {
        ("dev", _) | ("", "dev") => "dev",
        _ => "release",
    }
}

fn numbers(version: &str) -> Option<[u32; 3]> {
    let mut parts = version.split('.');
    let mut out = [0; 3];
    for slot in &mut out {
        *slot = parts.next()?.parse().ok()?;
    }
    parts.next().is_none().then_some(out)
}

/// Only a later build than this one, never an older one; a local build has no number, so there a
/// higher version.
fn offered(latest: &Published, version: &str, build: u32, dismissed: u32) -> bool {
    if latest.build == 0 || latest.build <= dismissed {
        return false;
    }
    if build > 0 {
        return latest.build > build;
    }
    matches!((numbers(&latest.version), numbers(version)), (Some(a), Some(b)) if a > b)
}

/// `build.json` of the given channel; anything unexpected is nothing.
fn parse(text: &str, channel: &str) -> Option<Published> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    if value.get("channel")?.as_str()? != channel {
        return None;
    }
    let version = value.get("version")?.as_str()?;
    numbers(version)?;
    let build = u32::try_from(value.get("build")?.as_u64()?).ok()?;
    (build > 0).then(|| Published {
        version: version.to_owned(),
        build,
    })
}

fn fetch(url: &str) -> Option<String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .https_only(true)
        .user_agent(concat!(
            env!("CARGO_PKG_NAME"),
            "/",
            env!("CARGO_PKG_VERSION")
        ))
        .build()
        .into();
    let mut response = agent.get(url).call().ok()?;
    response
        .body_mut()
        .with_config()
        .limit(64 * 1024)
        .read_to_string()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn published(version: &str, build: u32) -> Published {
        Published {
            version: version.to_owned(),
            build,
        }
    }

    #[test]
    fn about_says_version_build_and_channel() {
        assert_eq!(
            version_line("0.1.0", 368, "dev"),
            "Version 0.1.0 · Build 368 · Dev"
        );
        assert_eq!(
            version_line("1.0.0", 412, "release"),
            "Version 1.0.0 · Build 412"
        );
        assert_eq!(
            version_line("0.1.0", 0, "local"),
            "Version 0.1.0 · Local build"
        );
    }

    #[test]
    fn the_channel_follows_the_build_until_picked() {
        assert_eq!(channel_for("", "dev"), "dev");
        assert_eq!(channel_for("", "release"), "release");
        assert_eq!(channel_for("", "local"), "release");
        assert_eq!(channel_for("release", "dev"), "release");
        assert_eq!(channel_for("dev", "release"), "dev");
    }

    #[test]
    fn only_later_builds_are_offered() {
        let latest = published("0.3.0", 50);
        assert!(offered(&latest, "0.3.0", 49, 0));
        assert!(!offered(&latest, "0.3.0", 50, 0));
        assert!(!offered(&latest, "0.2.0", 51, 0));
        assert!(!offered(&latest, "0.2.0", 49, 50));
        assert!(offered(&latest, "0.2.0", 0, 0));
        assert!(!offered(&latest, "0.3.0", 0, 0));
        assert!(!offered(&Published::default(), "0.1.0", 1, 0));
    }

    #[test]
    fn check_now_says_how_it_went() {
        let latest = published("0.3.0", 50);
        let line = |asked: &Asked, known: Option<&Published>, build| {
            status(asked, "dev", true, known, "0.3.0", build)
        };
        assert_eq!(line(&Asked::Checking("dev"), None, 49).0, "Checking…");
        assert_eq!(
            line(&Asked::Answered("dev", None), Some(&latest), 49).0,
            "No answer, or no build there yet"
        );
        let answered = Asked::Answered("dev", Some(latest.clone()));
        assert_eq!(
            line(&answered, Some(&latest), 49),
            ("Build 50 is out".into(), true)
        );
        assert_eq!(
            line(&answered, Some(&latest), 50).0,
            "You have the latest build"
        );
        assert_eq!(
            line(&answered, Some(&latest), 0).0,
            "The latest is build 50"
        );
        // Another channel's answer says nothing here.
        let other = Asked::Answered("release", None);
        assert_eq!(line(&other, None, 49).0, "Also once a day by itself");
        assert_eq!(
            status(&Asked::No, "dev", false, None, "0.3.0", 1).0,
            "Only when you ask"
        );
    }

    #[test]
    fn build_json_is_read_for_its_own_channel() {
        let text = r#"{"version": "1.2.0", "build": 41, "commit": "abc", "channel": "dev"}"#;
        assert_eq!(parse(text, "dev"), Some(published("1.2.0", 41)));
        assert_eq!(parse(text, "release"), None);
        assert_eq!(
            parse(r#"{"version": "x", "build": 1, "channel": "dev"}"#, "dev"),
            None
        );
        assert_eq!(parse("Not Found", "dev"), None);
    }

    #[test]
    fn choices_and_dismissals_are_kept() {
        let path = std::env::temp_dir().join(format!("update-test-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut updates = Updates::load(&path, "owner/name");
        // On by default, except in a local build (CI sets a build number for tests too).
        assert_eq!(updates.enabled(), channel() != "local");
        updates.set_enabled(true);
        updates.set_channel("dev");
        updates.change(|state| {
            state.checked.entry("dev".into()).or_default().latest = published("9.0.0", 999_999_999);
        });
        let mut again = Updates::load(&path, "owner/name");
        assert_eq!(again.notice("0.1.0"), Some(published("9.0.0", 999_999_999)));
        assert_eq!(
            again.page_url(),
            "https://github.com/owner/name/releases/tag/dev"
        );
        again.dismiss();
        assert_eq!(again.notice("0.1.0"), None);
        let _ = std::fs::remove_file(&path);
    }
}
