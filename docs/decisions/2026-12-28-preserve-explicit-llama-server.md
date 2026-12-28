---
date: 2026-12-28
title: "Preserve explicit llama-server selection during recovery"
---

# 2026-12-28 — Preserve explicit llama-server selection during recovery

- **Context:** The control API already accepts an explicit executable for CLI loads. Context growth and recreation discarded that choice and could restart on a managed build. Desktop users need the same local-only executable selection without downloading or replacing managed packs.
- **Decision:** Preserve explicit executable and explicit model/projector paths in the session's reload options. A desktop custom selection uses the neutral `custom/llama-server` version/backend tag and is validated as a local executable before planning or auto-unload. Per-model overrides cannot replace its selected backend tag. No automatic fallback to a managed build.
- **Consequences:** An invalid custom selection fails with an actionable error. Managed selection, installation and updates are unchanged. Custom binaries are trusted by the user, and the engine's existing argument and environment policies still apply.
- **Owner:** team.
- **Links:** `src/runtime/llamacpp/runtime.ts`, `src/runtime/llamacpp/runtime.test.ts`.
