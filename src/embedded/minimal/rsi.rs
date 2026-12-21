//! Thin bridge wiring `hanzo-gen` minimal toolkits to the standalone `hanzo-rsi`
//! crate as the single source of truth (zero duplicated RSI logic).

use anyhow::Result;
use serde_json::Value;
use std::path::Path;

pub use hanzo_rsi::{
    boundary, corpus, edit, eval_tool, harness, is_rsi_tool, memory, probe, quant,
    rsi_tool_schema, ToolkitAccounting, RSI_PRIMITIVE_TOOLS,
};

use super::toolkit::ToolkitSpec;
use super::MINIMAL_SYSTEM_PROMPT;

/// Execution context passed from `hanzo-gen` to RSI and domain toolkit primitives.
pub struct RsiExecCtx<'a> {
    pub workspace: &'a Path,
    pub sandbox_mode: &'a str,
    pub toolkit: &'a ToolkitSpec,
    pub checkpoint_sha256: Option<&'a str>,
}

fn resolve_gen_toolkit(expr: &str) -> Result<ToolkitAccounting> {
    Ok(ToolkitSpec::parse(expr)?.accounting())
}

/// Dispatch one RSI primitive tool call via [`hanzo_rsi::execute_rsi_tool`].
pub async fn execute_rsi_tool(
    ctx: &RsiExecCtx<'_>,
    tool_name: &str,
    args: &Value,
) -> Result<Value> {
    let core_ctx = hanzo_rsi::RsiExecCtx::new(ctx.workspace)
        .with_sandbox_mode(ctx.sandbox_mode)
        .with_active_toolkit(ctx.toolkit.accounting())
        .with_base_system_prompt_words(MINIMAL_SYSTEM_PROMPT.split_whitespace().count())
        .with_checkpoint_sha256(ctx.checkpoint_sha256)
        .with_toolkit_resolver(resolve_gen_toolkit);
    hanzo_rsi::execute_rsi_tool(&core_ctx, tool_name, args).await
}
