//! Isolated git checkout, deploy-key SSH confinement, HTTPS forge bearer auth,
//! and commit/push helpers.

use anyhow::{anyhow, bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::process::Command;

/// A run's deploy key and the host key it is checked against, on disk for the run:
/// the directory goes when the value does.
pub(super) struct Access {
    dir: PathBuf,
    pub(super) ssh: String,
}

impl Access {
    pub(super) fn make(work_dir: &Path, key: &str, known_hosts: &str) -> Result<Access> {
        let dir = PathBuf::from(format!("{}.ssh", work_dir.display()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).context("creating the key directory")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
        }
        let mut access = Access { dir, ssh: String::new() };
        let key_file = access.dir.join("key");
        write_private(&key_file, &format!("{}\n", key.trim_end()))?;
        let hosts = known_hosts.trim();
        access.ssh = if !hosts.is_empty() {
            let hosts_file = access.dir.join("known_hosts");
            write_private(&hosts_file, &format!("{hosts}\n"))?;
            format!(
                "ssh -i {} -o IdentitiesOnly=yes -o UserKnownHostsFile={} -o StrictHostKeyChecking=yes -o BatchMode=yes",
                quoted(&key_file),
                quoted(&hosts_file),
            )
        } else {
            format!(
                "ssh -i {} -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes",
                quoted(&key_file),
            )
        };
        Ok(access)
    }
}

impl Drop for Access {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Environment-only authentication settings for `git` invocations.
/// Credentials never enter process argv and HTTP headers are never persisted to `.git/config`.
#[derive(Clone, Default)]
pub(super) struct GitEnv {
    pub(super) ssh_command: Option<String>,
    pub(super) http_bearer: Option<(String, String)>,
}

impl GitEnv {
    pub(super) fn for_run(
        clone_url: &str,
        api_url: &str,
        explicit_token: &str,
        machine_bearer: Option<&str>,
        ssh_command: Option<&str>,
    ) -> Self {
        let ssh_command = ssh_command.map(str::to_string);
        let http_bearer = if ssh_command.is_none() {
            http_origin(clone_url).and_then(|origin| {
                let explicit = explicit_token.trim();
                if !explicit.is_empty() {
                    return Some((origin, explicit.to_string()));
                }
                if is_forge_url(clone_url, api_url) {
                    let tok = machine_bearer.map(str::trim).filter(|t| !t.is_empty())?;
                    return Some((origin, tok.to_string()));
                }
                None
            })
        } else {
            None
        };
        Self { ssh_command, http_bearer }
    }

    pub(super) fn apply(&self, cmd: &mut Command) {
        if let Some(ssh) = &self.ssh_command {
            cmd.env("GIT_SSH_COMMAND", ssh);
        }
        if let Some((origin, token)) = &self.http_bearer {
            cmd.env("GIT_CONFIG_COUNT", "1");
            cmd.env("GIT_CONFIG_KEY_0", format!("http.{origin}.extraHeader"));
            cmd.env("GIT_CONFIG_VALUE_0", format!("Authorization: Bearer {token}"));
        }
    }
}

/// Extract `scheme://host[:port]` for an HTTP(S) URL (no userinfo, path, or query).
pub(super) fn http_origin(url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(url.trim()).ok()?;
    if !matches!(parsed.scheme(), "https" | "http") {
        return None;
    }
    let host = parsed.host_str()?;
    Some(match parsed.port() {
        Some(port) => format!("{}://{host}:{port}", parsed.scheme()),
        None => format!("{}://{host}", parsed.scheme()),
    })
}

fn is_loopback(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "::1" | "[::1]")
}

/// Whether `clone_url` belongs to the Hanzo forge for `api_url`, so attaching the
/// machine's IAM bearer token via origin-scoped `http.<origin>.extraHeader` is safe
/// and can never leak credentials to third-party hosts (such as github.com).
pub(super) fn is_forge_url(clone_url: &str, api_url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(clone_url.trim()) else {
        return false;
    };
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }
    let Some(clone_host) = parsed.host_str().map(|h| h.to_ascii_lowercase()) else {
        return false;
    };
    let api_host = reqwest::Url::parse(api_url.trim())
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()));

    match parsed.scheme() {
        "https" => {
            if matches!(clone_host.as_str(), "git.hanzo.ai" | "forge.hanzo.ai") {
                return true;
            }
            if let Some(api_host) = api_host {
                if clone_host == api_host {
                    return true;
                }
                if let Some(base) = api_host.strip_prefix("api.") {
                    if !base.is_empty() && clone_host.ends_with(&format!(".{base}")) {
                        return true;
                    }
                }
            }
            false
        }
        "http" => {
            if !is_loopback(&clone_host) {
                return false;
            }
            api_host.as_deref().is_some_and(|ah| ah == clone_host || is_loopback(ah))
        }
        _ => false,
    }
}

fn quoted(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\\', "/").replace('\'', "'\\''"))
}

fn write_private(path: &Path, text: &str) -> Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(path).with_context(|| format!("writing {}", path.display()))?;
    file.write_all(text.as_bytes())?;
    Ok(())
}

pub(super) async fn prepare_git_workspace(
    work_dir: &Path,
    clone_url: &str,
    base: &str,
    branch: &str,
    env: &GitEnv,
) -> Result<()> {
    let base = base.trim();
    let dest = work_dir.to_string_lossy();
    let cloned = if !base.is_empty() {
        clone(env, &["--branch", base], clone_url, &dest).await
    } else {
        Err(anyhow!("no explicit base branch"))
    };
    if cloned.is_err() {
        let _ = std::fs::remove_dir_all(work_dir);
        clone(env, &[], clone_url, &dest).await.context("git clone failed")?;
        if !base.is_empty() {
            run_git(Some(work_dir), &["checkout", base])
                .await
                .with_context(|| format!("git checkout {base} failed"))?;
        }
    }
    // The deploy key also serves any git operations the agent runs inside the checkout;
    // it is unset during workspace cleanup and its key directory is removed on drop.
    if let Some(s) = env.ssh_command.as_deref() {
        run_git(Some(work_dir), &["config", "core.sshCommand", s]).await?;
    }

    if git_stdout(work_dir, &["config", "user.email"]).await.unwrap_or_default().is_empty() {
        let _ = run_git(Some(work_dir), &["config", "user.email", "dev@hanzo.ai"]).await;
    }
    if git_stdout(work_dir, &["config", "user.name"]).await.unwrap_or_default().is_empty() {
        let _ = run_git(Some(work_dir), &["config", "user.name", "Hanzo"]).await;
    }

    let branch = branch.trim();
    if !branch.is_empty() {
        run_git(Some(work_dir), &["checkout", "-B", branch])
            .await
            .with_context(|| format!("git checkout -B {branch} failed"))?;
    }
    Ok(())
}

/// Remove the temporary `core.sshCommand` entry once the run finishes pushing.
pub(super) async fn cleanup_git_ssh(work_dir: &Path) {
    let _ = run_git(Some(work_dir), &["config", "--unset", "core.sshCommand"]).await;
}

/// `git clone` with auth passed strictly via environment (`GIT_SSH_COMMAND` / `GIT_CONFIG_*`),
/// never on process argv.
async fn clone(env: &GitEnv, options: &[&str], url: &str, dest: &str) -> Result<String> {
    let mut args: Vec<&str> = Vec::with_capacity(options.len() + 3);
    args.push("clone");
    args.extend(options);
    args.extend([url, dest]);
    run_git_env(None, &args, env).await
}

pub(super) async fn finalize_git_changes(
    work_dir: &Path,
    base_sha: &str,
    branch: &str,
    env: &GitEnv,
) -> Result<Option<(String, String)>> {
    let status = git_stdout(work_dir, &["status", "--porcelain"]).await?;
    if !status.is_empty() {
        run_git(Some(work_dir), &["add", "-A"]).await?;
        run_git(Some(work_dir), &["commit", "-m", "chore: apply changes from Hanzo run"]).await?;
    }

    let head_sha = git_stdout(work_dir, &["rev-parse", "HEAD"]).await?;
    if head_sha.is_empty() || head_sha == base_sha {
        return Ok(None);
    }

    let refspec = format!("HEAD:refs/heads/{}", branch.trim());
    run_git_env(Some(work_dir), &["push", "-u", "origin", &refspec], env)
        .await
        .with_context(|| format!("git push origin {refspec} failed"))?;

    let stat = if !base_sha.is_empty() {
        git_stdout(work_dir, &["diff", "--stat", &format!("{base_sha}..HEAD")])
            .await
            .unwrap_or_default()
    } else {
        String::new()
    };
    Ok(Some((head_sha, stat)))
}

pub(super) async fn run_git(cwd: Option<&Path>, args: &[&str]) -> Result<String> {
    run_git_env(cwd, args, &GitEnv::default()).await
}

pub(super) async fn run_git_env(cwd: Option<&Path>, args: &[&str], env: &GitEnv) -> Result<String> {
    let git = crate::exe::find("git").context("git is not installed")?;
    let mut cmd = Command::from(crate::exe::command(git));
    cmd.args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    env.apply(&mut cmd);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let out = cmd.output().await.context("spawning git")?;
    if !out.status.success() {
        let detail = crate::stream::format_stderr_tail(&out.stderr)
            .or_else(|| crate::stream::format_stderr_tail(&out.stdout))
            .unwrap_or_default();
        let detail = redact_git_detail(&detail);
        let sub = args.first().copied().unwrap_or("");
        if detail.is_empty() {
            bail!("git {sub} exited {}", out.status);
        }
        bail!("git {sub} exited {}: {detail}", out.status);
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Scrub URL userinfo (`https://user:secret@host` / `https://token@host`), auth
/// headers (`Bearer ...`, `Basic ...`), and known token prefixes from git output
/// before reporting an error chain back to the session transcript.
pub(super) fn redact_git_detail(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(pos) = rest.find("://") {
        out.push_str(&rest[..pos + 3]);
        rest = &rest[pos + 3..];
        let end = rest
            .find(|c: char| c.is_whitespace() || matches!(c, '/' | '\'' | '"' | ')' | '>'))
            .unwrap_or(rest.len());
        let authority = &rest[..end];
        if let Some(at) = authority.rfind('@') {
            out.push_str("***@");
            out.push_str(&authority[at + 1..]);
        } else {
            out.push_str(authority);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);

    let prefixes = [
        "ghp_",
        "ghs_",
        "gho_",
        "ghu_",
        "github_pat_",
        "glpat-",
        "sk-",
        "hk-",
    ];
    let mut tokens_scrubbed = String::with_capacity(out.len());
    let mut prev_auth_scheme = false;
    for (idx, chunk) in out.split_inclusive(|c: char| c.is_whitespace()).enumerate() {
        let trimmed_ws = chunk.trim_end_matches(|c: char| c.is_whitespace());
        let trailing = &chunk[trimmed_ws.len()..];
        let core = trimmed_ws.trim_matches(|c: char| matches!(c, '\'' | '"' | ',' | ';' | ':' | '(' | ')' | '[' | ']'));
        let lead_len = trimmed_ws.find(core).unwrap_or(0);
        let lead = &trimmed_ws[..lead_len];
        let tail = &trimmed_ws[lead_len + core.len()..];

        let scrub = prev_auth_scheme
            || prefixes.iter().any(|p| core.starts_with(p) && core.len() > p.len() + 3);
        let _ = idx;
        prev_auth_scheme = core.eq_ignore_ascii_case("bearer") || core.eq_ignore_ascii_case("basic");
        if scrub {
            tokens_scrubbed.push_str(lead);
            tokens_scrubbed.push_str("***");
            tokens_scrubbed.push_str(tail);
            tokens_scrubbed.push_str(trailing);
        } else {
            tokens_scrubbed.push_str(chunk);
        }
    }
    tokens_scrubbed
}

pub(super) async fn git_stdout(cwd: &Path, args: &[&str]) -> Result<String> {
    run_git(Some(cwd), args).await
}
