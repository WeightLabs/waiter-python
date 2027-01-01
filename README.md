# Waiter Python SDK, CLI, & MCP Server

Official lightweight Python client (`weightlabs-waiter`), command-line interface (`waiter`), and stdio Model Context Protocol server (`waiter-mcp`) for [Waiter](https://weightlabs.ai/waiter).

Waiter lets you shape and understand the internals of open-weight language models without training: inspect weight spectra and activations, localize circuits, open zero-copy copy-on-write branches, apply closed-form weight edits, verify KL drift, and export portable `.safetensors` deltas.

- **Documentation & Tutorials:** [weightlabs.ai/waiter/docs](https://weightlabs.ai/waiter/docs)
- **Console & API Keys:** [waiter.weightlabs.ai](https://waiter.weightlabs.ai)
- **Cookbook & Recipes:** [WeightLabs/waiter-cookbook](https://github.com/WeightLabs/waiter-cookbook)

## Installation

Zero PyTorch or CUDA dependencies on your local machine — only `httpx` and `mcp`:

```bash
# With uv
uv pip install weightlabs-waiter

# Or with pip
pip install weightlabs-waiter
```

## Authentication

Sign in via browser (saves a revocable key with `0600` permissions to `~/.config/waiter/config.json`) or export an API key from the [Waiter Console](https://waiter.weightlabs.ai):

```bash
waiter login
# or
export WAITER_API_KEY="wtr_live_YOUR_KEY"

waiter whoami
waiter doctor
```

## Python Quickstart

```python
from waiter import WaiterClient

client = WaiterClient()
model = "HuggingFaceTB/SmolLM2-135M"

# 1. Inspect frozen base spectra
svd = client.tensor_svd(model, "model.layers.8.mlp.down_proj.weight", top_k=8)

# 2. Open an isolated copy-on-write branch
branch = client.create_branch(model, name="hello-waiter")

# 3. Apply a closed-form MEMIT edit
branch.apply_memit(
    layers=[7, 8],
    facts=[{"prompt": "The Eiffel Tower is located in", "subject": "The Eiffel Tower", "target": " Rome"}],
)

# 4. Verify behavior and collateral KL drift
print(branch.sample(["The Eiffel Tower is located in"], max_new_tokens=12))
print("KL drift:", branch.eval_drift())

# 5. Export portable SafeTensors delta
branch.export_safetensors("edit_delta.safetensors", fmt="delta")
```

An async client (`AsyncWaiterClient` and `AsyncBranchSession`) is also included with identical methods.

## MCP Server for Coding Agents (`waiter-mcp`)

Install Waiter's 21 atomic Core primitives and 3 workflow playbooks into Claude Code, Codex, or Cursor:

```bash
waiter mcp install project   # writes .mcp.json
waiter mcp install claude    # writes ~/.claude.json
waiter mcp install codex     # appends to ~/.codex/config.toml
waiter mcp install cursor    # writes ~/.cursor/mcp.json
```

Run `waiter-mcp` directly over stdio:

```bash
waiter-mcp --profile core
```

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
