# AGENTS.md — Maintenance & PR Rules (`crema`)

Declarative UI & 2D game stage framework for Sidra (`wasm-gc` WebAssembly + `darwin-arm64` Cocoa/Quartz2D).

## Branch, Worktree & Pull Request Workflow (No Direct Push to `main`)

`main` is protected on GitHub and gated by `Test & WasmGC Build (linux-x86_64)`. `Test & Native Smoke (darwin-arm64)` runs automatically on `push` to `main`, `workflow_dispatch`, PRs touching `host/native/**`/`sidra.toml`/`Makefile`, or PRs labeled `run-macos`.

1. **Never edit or commit directly on `main` in `~/code/crema`**:
   - Keep `~/code/crema` strictly on clean `main` (`git pull --ff-only`).
   - Always open an isolated `git worktree` on a feature/fix branch (`git -C ~/code/crema worktree add -b <type>/<topic> <workspace>/crema-wt origin/main`).
2. **Open a Pull Request & wait for CI before merging**:
   - Push your branch (`git push -u origin <branch>`), open a PR via `gh pr create`, and merge only after `Test & WasmGC Build (linux-x86_64)` (and `Test & Native Smoke (darwin-arm64)` when triggered) passes.
   - Do not self-merge breaking public API changes without user review.

## Dual-Host Parity & Verification

- Any new opcode or host callback added to `src/gfx.sdr` or `src/host.sdr` **must** be implemented identically in both `host/web/crema.js` and `host/native/crema_macos.m`.
- Core modules (`crema.gfx`, `crema.ui`, `crema.stage`, `crema.app`) must remain pure Sidra with zero host-specific FFI so `sidra test` runs headlessly on both Linux and macOS.
- Verify locally before opening a PR:
  ```sh
  sidra check
  make test
  ```

## 纯 Sidra 工程铁律

- **纯 Sidra 铁律**：本仓库业务逻辑一律用纯 Sidra（`.sdr`）编写，只允许最小平台宿主胶水（如系统/Web/Metal/Audio API 桥接）；严禁绕道用 TS/JS/Swift/Python 等写业务逻辑。若 Sidra 语言或标准库对目标平台支持不足，优先补齐 Sidra 自身能力而非在下游绕道。
- **Verify 规范**：可判定不变量优先用 `sidra verify`（`verified def`）覆盖并接入热路径单一事实来源；严禁手写脱离生产迁移函数的独立纸面 `*_protocol.sdr` 模型。
