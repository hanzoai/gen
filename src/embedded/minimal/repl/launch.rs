//! Starts what a REPL call runs: which program speaks each language, and the confinement every one
//! of them starts under.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Result};

use super::super::shell::{guard_workspace_write, strip_secrets, MinimalPolicy};
use crate::backend::{Launch, Scratch};
use crate::root::Root;

pub(super) fn confine_launch(
    mut cmd: tokio::process::Command,
    root: &Root,
    workspace: &Path,
    policy: &MinimalPolicy,
    history_file: Option<&Path>,
    session_tmp: Option<&Path>,
    pipe_stdin: bool,
) -> Result<Launch> {
    cmd.current_dir(workspace);
    strip_secrets(cmd.as_std_mut());
    if let Some(hist) = history_file {
        cmd.env("GEN_HISTORY_FILE", hist);
    }

    let mut launch = Launch {
        command: cmd,
        cleanup: Scratch::default(),
        readonly: None,
    };

    if policy.is_read_only() {
        let recipe = crate::runner::readonly::Recipe {
            workspace: workspace.to_path_buf(),
            root: root.clone(),
        };
        recipe.guard(&mut launch)?;
    } else if !policy
        .sandbox_mode
        .eq_ignore_ascii_case("danger-full-access")
    {
        guard_workspace_write(&mut launch, root, workspace, history_file, session_tmp);
    }

    launch.command.stdin(if pipe_stdin {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    launch.command.stdout(Stdio::piped());
    launch.command.stderr(Stdio::piped());
    launch.command.kill_on_drop(true);
    #[cfg(unix)]
    launch.command.process_group(0);

    Ok(launch)
}

pub(super) fn build_python_command(
    root: &Root,
    workspace: &Path,
    policy: &MinimalPolicy,
) -> Result<tokio::process::Command> {
    let venv_dir = workspace.join(".venv");
    let venv_py = if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    };
    let has_pyproject = workspace.join("pyproject.toml").is_file();

    if !policy.is_read_only() && (venv_dir.is_dir() || has_pyproject) {
        if let Some(uv) = find_tool(root, "uv", &[".local/bin", ".cargo/bin"]) {
            let mut cmd = crate::exe::tokio_command(uv);
            cmd.args(["run", "--no-sync", "python3", "-u", "-c", PY_REPL_DRIVER]);
            return Ok(cmd);
        }
    }
    if venv_py.is_file() {
        let mut cmd = crate::exe::tokio_command(venv_py);
        cmd.args(["-u", "-c", PY_REPL_DRIVER]);
        return Ok(cmd);
    }
    let py = find_tool(root, "python3", &[])
        .or_else(|| find_tool(root, "python", &[]))
        .ok_or_else(|| anyhow!("python3 not found on PATH"))?;
    let mut cmd = crate::exe::tokio_command(py);
    cmd.args(["-u", "-c", PY_REPL_DRIVER]);
    Ok(cmd)
}

fn node_supports_ts_strip(node: &Path) -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        crate::exe::command(node)
            .args([
                "--no-warnings",
                "-e",
                "process.exit(typeof require('node:module').stripTypeScriptTypes === 'function' ? 0 : 1)",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

pub(super) fn build_js_command(root: &Root, is_ts: bool) -> Result<tokio::process::Command> {
    let node = find_tool(root, "node", &[]);
    let bun = find_tool(root, "bun", &[".bun/bin"]);
    let tsx = find_tool(root, "tsx", &[".local/bin"]);

    if is_ts {
        if let Some(n) = &node {
            if node_supports_ts_strip(n) {
                let mut cmd = crate::exe::tokio_command(n);
                cmd.args([
                    "--no-warnings",
                    "-e",
                    JS_REPL_DRIVER,
                    "--",
                    "--hanzo-repl-ts",
                ]);
                return Ok(cmd);
            }
        }
        if let Some(b) = bun {
            let mut cmd = crate::exe::tokio_command(b);
            cmd.args(["-e", JS_REPL_DRIVER, "--", "--hanzo-repl-ts"]);
            return Ok(cmd);
        }
        if let Some(t) = tsx {
            let mut cmd = crate::exe::tokio_command(t);
            cmd.args(["-e", JS_REPL_DRIVER, "--", "--hanzo-repl-ts"]);
            return Ok(cmd);
        }
    }

    if let Some(n) = node {
        let mut cmd = crate::exe::tokio_command(n);
        cmd.args(["--no-warnings", "-e", JS_REPL_DRIVER]);
        if is_ts {
            cmd.args(["--", "--hanzo-repl-ts"]);
        }
        return Ok(cmd);
    }
    if let Some(b) = bun {
        let mut cmd = crate::exe::tokio_command(b);
        cmd.args(["-e", JS_REPL_DRIVER]);
        if is_ts {
            cmd.args(["--", "--hanzo-repl-ts"]);
        }
        return Ok(cmd);
    }
    bail!(
        "neither node nor bun found on PATH for {} repl",
        if is_ts { "ts" } else { "js" }
    )
}

pub(super) fn build_sh_command() -> Result<tokio::process::Command> {
    let sh = crate::exe::find("sh").unwrap_or_else(|| PathBuf::from("/bin/sh"));
    let mut cmd = crate::exe::tokio_command(sh);
    cmd.args(["-s"]);
    Ok(cmd)
}

pub(super) fn find_tool(root: &Root, name: &str, extra_rel_dirs: &[&str]) -> Option<PathBuf> {
    if let Some(found) = crate::exe::find_for_root(root, name) {
        return Some(found);
    }
    for home in [Some(root.home().to_path_buf()), crate::root::host_home()]
        .into_iter()
        .flatten()
    {
        for rel in extra_rel_dirs {
            let candidate = home.join(rel).join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

const PY_REPL_DRIVER: &str = r#"import ast, contextlib, io, json, os, sys, traceback
_FRAME = "__HANZO_REPL_FRAME_7f3a__:"
_in = sys.stdin
_out = sys.stdout
_cwd = os.getcwd()
if _cwd not in sys.path:
    sys.path.insert(0, _cwd)
_ns = {"__name__": "__main__", "__doc__": None, "__package__": None}
for _line in _in:
    _line = _line.strip()
    if not _line:
        continue
    _code = json.loads(_line).get("code", "")
    _ob = io.StringIO()
    _eb = io.StringIO()
    _ok = True
    _res = None
    _err = None
    try:
        _tree = ast.parse(_code, "<repl>", "exec")
        with contextlib.redirect_stdout(_ob), contextlib.redirect_stderr(_eb):
            if _tree.body and isinstance(_tree.body[-1], ast.Expr):
                _last = ast.Expression(_tree.body.pop().value)
                ast.fix_missing_locations(_last)
                if _tree.body:
                    exec(compile(_tree, "<repl>", "exec"), _ns)
                _val = eval(compile(_last, "<repl>", "eval"), _ns)
                if _val is not None:
                    _ns["_"] = _val
                    _res = repr(_val)
            else:
                exec(compile(_tree, "<repl>", "exec"), _ns)
    except SystemExit as _e:
        if _e.code not in (None, 0):
            _ok = False
            _err = f"SystemExit: {_e.code}\n"
    except BaseException:
        _ok = False
        _err = traceback.format_exc()
    _out.write(_FRAME + json.dumps({
        "ok": _ok,
        "stdout": _ob.getvalue(),
        "stderr": _eb.getvalue(),
        "result": _res,
        "error": _err,
    }) + "\n")
    _out.flush()
"#;

const JS_REPL_DRIVER: &str = r#"const vm = require("node:vm");
const mod = require("node:module");
const util = require("node:util");
const path = require("node:path");
const readline = require("node:readline");
const { Writable } = require("node:stream");
const { Console } = require("node:console");

const FRAME = "__HANZO_REPL_FRAME_7f3a__:";
const IS_TS = process.argv.includes("--hanzo-repl-ts");
const rawOutWrite = process.stdout.write.bind(process.stdout);
const rawErrWrite = process.stderr.write.bind(process.stderr);

const outChunks = [];
const errChunks = [];
const makeStream = (buf) => new Writable({
  write(chunk, _enc, cb) {
    buf.push(typeof chunk === "string" ? chunk : chunk.toString("utf8"));
    cb();
  }
});
const replConsole = new Console({
  stdout: makeStream(outChunks),
  stderr: makeStream(errChunks),
  colorMode: false,
});
const localRequire = mod.createRequire(path.join(process.cwd(), "repl.js"));

const ctx = vm.createContext({
  console: replConsole,
  require: localRequire,
  process,
  Buffer,
  URL,
  URLSearchParams,
  TextEncoder,
  TextDecoder,
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  queueMicrotask,
  structuredClone,
  fetch: globalThis.fetch,
  __dirname: process.cwd(),
  __filename: path.join(process.cwd(), IS_TS ? "repl.ts" : "repl.js"),
});

function stripTs(code) {
  if (!IS_TS) return code;
  if (typeof mod.stripTypeScriptTypes === "function") {
    return mod.stripTypeScriptTypes(code);
  }
  if (typeof Bun !== "undefined" && Bun.Transpiler) {
    return new Bun.Transpiler({ loader: "ts" }).transformSync(code);
  }
  return code;
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
(async () => {
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const code = JSON.parse(trimmed).code || "";
    outChunks.length = 0;
    errChunks.length = 0;
    let ok = true;
    let result = null;
    let error = null;
    process.stdout.write = (chunk, enc, cb) => {
      outChunks.push(typeof chunk === "string" ? chunk : Buffer.from(chunk, enc).toString("utf8"));
      if (typeof enc === "function") enc();
      else if (typeof cb === "function") cb();
      return true;
    };
    process.stderr.write = (chunk, enc, cb) => {
      errChunks.push(typeof chunk === "string" ? chunk : Buffer.from(chunk, enc).toString("utf8"));
      if (typeof enc === "function") enc();
      else if (typeof cb === "function") cb();
      return true;
    };
    try {
      const js = stripTs(code);
      let val = vm.runInContext(js, ctx, { filename: IS_TS ? "repl.ts" : "repl.js" });
      if (val && typeof val.then === "function") {
        val = await val;
      }
      if (val !== undefined) {
        ctx._ = val;
        result = typeof val === "string"
          ? JSON.stringify(val)
          : util.inspect(val, { depth: 4, colors: false });
      }
    } catch (e) {
      ok = false;
      error = e && e.stack ? String(e.stack) : String(e);
    } finally {
      process.stdout.write = rawOutWrite;
      process.stderr.write = rawErrWrite;
    }
    rawOutWrite(FRAME + JSON.stringify({
      ok,
      stdout: outChunks.join(""),
      stderr: errChunks.join(""),
      result,
      error,
    }) + "\n");
  }
})();
"#;
