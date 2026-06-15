# vLLM Proxy for VS Code

A thin local proxy that helps GitHub Copilot in VS Code better support certain model families, such as Qwen.

---

## Why a proxy?

Read the blog post: https://njb.fyi/blog/bridging-vllm-and-vs-code-a-proxy-for-running-local-qwen-models/

In short: the proxy is a protocol adapter and behavior shim. It keeps your VS Code config stable while handling backend quirks in one place.

---

## What it exposes

Two compatibility surfaces on a single port:

| Path | Purpose |
|---|---|
| `/api/*` | Ollama-compatible endpoints for VS Code's `ollama` vendor path |
| `/v1/*` | OpenAI-compatible passthrough for direct testing and `customoai` clients |

---

## Quick start

Stop Ollama first (the proxy replaces it on the default Ollama port), then run:

```powershell
node proxy.js --port 11434 --vllm-url http://localhost:30001
```


---

## VS Code configuration


### Custom OpenAI-compatible provider (recommended)

You can use `customoai` entries that point at the proxy:

```json
{
  "name": "vLLM",
  "vendor": "customoai",
  "models": [
    {
      "id": "Qwen3.6-27B",
      "name": "Qwen3.6-27B",
      "url": "http://localhost:11434",
      "model": "/root/models/Qwen3.6-27B",
      "toolCalling": true,
      "vision": true,
      "maxInputTokens": 200000,
      "maxOutputTokens": 32000,
      "streaming": true,
      "temperature": 0.7,
      "topP": 0.9
    }
  ]
}
```

> **Important — leave context headroom.** vLLM's `max_model_len` (here 262144)
> is a *shared* input+output budget. If `maxInputTokens` is set equal to it,
> Copilot lets the conversation grow right up to the wall and never compacts in
> time, so vLLM rejects the next turn with a `400 maximum context length` —
> which Copilot surfaces as a "request error" and then retries into a loop.
> Set `maxInputTokens` **below** `max_model_len` with room for the reply (e.g.
> `200000` input / `32000` output for a 262144 model). That lets Copilot's
> agent-mode summarization compact *before* the hard limit. The proxy also
> defends against overflow reactively (see *Context overflow handling* below),
> but correct `maxInputTokens` is what makes compaction graceful.

### Ollama provider

Keep the provider entry exactly as Ollama:

```json
[
  {
    "name": "Ollama",
    "vendor": "ollama",
    "url": "http://localhost:11434"
  }
]
```

The proxy resolves friendly model ids to the real upstream ids, so you can use either form though I've had more success with the first approach.

---

## Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/version` | GET | Returns a fake Ollama version |
| `/api/tags` | GET | Lists available models from vLLM |
| `/api/show` | POST | Returns model metadata for a given name |
| `/api/chat` | POST | Ollama-style chat (streaming and non-streaming) |
| `/v1/models` | GET | OpenAI-style model listing |
| `/v1/chat/completions` | POST | OpenAI-style chat (streaming) |

---

## Notes

- The proxy runs on Node.js with no external dependencies.
- It logs incoming requests with method, path, and user agent for debugging.
- The `customoai` path and the `ollama` path in VS Code behave differently; the proxy supports both.
- Picker visibility and tool/vision capability gating in Copilot are separate from transport; the proxy handles the transport layer.

## Diagnostics

- By default, the proxy now writes a startup session manifest plus one JSONL trace file per chat request under `src-misc/vllm-proxy/diagnostics/`.
- Each trace captures the request headers, parsed request shape, request/response lifecycle events, upstream status codes, raw SSE `data:` lines, translated chunks, normalized finish reasons, and terminal errors or retry outcomes.
- Tool-call-heavy traces also include `openai-tool-call-normalized` records so you can compare the incoming tool-call payload and the normalized output side by side.
- Disable diagnostics with `--diagnostics off` or `VLLM_PROXY_DIAGNOSTICS=off`.
- Override the trace location with `--diagnostics-dir` or `VLLM_PROXY_DIAGNOSTICS_DIR`.
- Adjust how much preview text is kept with `--diagnostics-preview` and `--diagnostics-raw-preview`.
- The traces can include prompt and chunk content, so treat them as local debugging artifacts.

## Raw Qwen tool calls

Some Qwen3.6 generations leak raw `<tool_call>...</tool_call>` blocks directly into the thinking stream, sometimes using a malformed-but-obvious `<function=...><parameter=...>` shape instead of clean JSON. The proxy now recognizes those blocks, strips them out of visible/thinking text, emits structured `tool_calls`, and treats `finish_reason: length` as `stop` or `tool_calls` when the turn already contains usable output.

The same normalization path also preserves streamed OpenAI `delta.tool_calls` argument fragments verbatim, so partial tool-call updates keep their incremental JSON text instead of being reserialized into synthetic placeholder objects.

---

## Context Window usage tracking

### What we investigated

We dug into the public GitHub Copilot Chat and VS Code sources to answer one specific question: why can the proxy make local models work, but not make Copilot's live Context Window usage ring behave like it does for hosted models?

The short answer is that the missing piece is not in the proxy's transport layer.

### What the proxy already does correctly

The proxy already supplies the most plausible backend-side signal Copilot could have needed:

- It can return OpenAI-compatible streamed usage chunks when the client asks for them.
- That usage chunk includes `prompt_tokens`, `completion_tokens`, and `total_tokens`.
- Copilot's OpenAI-compatible BYOK path asks for that usage by forcing `stream_options.include_usage = true`.
- Copilot's shared networking layer can parse that final usage chunk and attach it to a streamed completion in the normal single-choice case.

So if the only problem were "vLLM doesn't emit usage in the right shape," the proxy could have solved it. That is not the actual blocker.

### What the public source showed

The public source clarified the split very cleanly:

- VS Code core owns the Context Window widget.
- That widget only renders when the chat response has `response.usage` plus model token limits.
- BYOK models such as `customoai` and `ollama` do already get token-window metadata internally.
- Chat participants in VS Code have a dedicated `usage(...)` progress event that becomes `response.usage`.
- Local language-model providers do not have an equivalent usage-reporting channel.

That last point is the important one. The language-model provider interface used by Copilot's BYOK local-model path only streams text, tool-call, data, and thinking parts. Even if the provider knows backend token usage, there is no supported API path for it to feed that usage into the chat response model that drives the widget.

### What this means for the proxy

This investigation does not reveal a missing proxy feature we should add right now.

What the proxy gives us today is still valuable:

- It makes VS Code think it is talking to Ollama when needed.
- It keeps `customoai` and `ollama` clients stable against a single local endpoint.
- It translates model ids, request defaults, and protocol quirks in one place.
- It gives us direct OpenAI-compatible endpoints for testing and debugging.

What it does not give us is a way to patch around a missing VS Code/Copilot API surface.

### Would an upstream patch help?

Yes, but it would improve VS Code/Copilot's local-model integration, not the core transport functionality of the proxy itself.

The real fix would be one of these:

1. VS Code adds usage-reporting support to the language-model provider API and chat model.
2. GitHub Copilot's BYOK provider path starts emitting that usage into the core chat response model.
3. We maintain a local fork of the relevant VS Code and/or Copilot components that adds that missing handoff.

If any of those happen, the proxy is already in a good place to benefit because it can produce the backend usage data that the client-side integration would need.

### Practical conclusion

There is no proxy-only fix for the missing live Context Window usage graph.

The proxy is already doing the right transport work. The remaining gap is a client-side limitation in the VS Code/Copilot language-model provider pipeline. If we want the graph to work for local models, the next move is upstream advocacy or a local fork, not more proxy adaptation.
