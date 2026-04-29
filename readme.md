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
      "maxInputTokens": 262144,
      "maxOutputTokens": 32000,
      "streaming": true,
      "temperature": 0.7,
      "topP": 0.9
    }
  ]
}
```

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