#!/usr/bin/env node
/**
 * vLLM proxy for VS Code.
 *
 * Exposes both:
 * - OpenAI-compatible `/v1/*` passthrough for direct testing.
 * - Ollama-compatible `/api/*` endpoints so VS Code can use the `ollama`
 *   vendor path while the real backend is vLLM.
 */

const http = require('http');
const fs = require('fs');
const path = require('path');
const { URL } = require('url');
const { createHash } = require('crypto');
const { execFile } = require('child_process');

function getArgValue(flag) {
  const index = process.argv.indexOf(flag);
  return index >= 0 && index + 1 < process.argv.length ? process.argv[index + 1] : undefined;
}

// Bump on every change to proxy.js — printed at startup and via GET /.
// Use this to confirm a running process is actually serving the file you
// just edited (Node does not hot-reload; a restart is always required).
// Semver: PATCH for bug/behavior fixes, MINOR for new functionality,
// MAJOR for breaking changes to the proxy's exposed interface.
const PROXY_VERSION = '1.6.1';

const PORT = parseInt(getArgValue('--port') || '30002', 10);
const VLLM_URL = getArgValue('--vllm-url') || 'http://localhost:30001';
const OLLAMA_VERSION = getArgValue('--ollama-version') || '0.18.2';
const PROXY_STARTED_AT = new Date().toISOString();
const DIAGNOSTICS_MODE = (getArgValue('--diagnostics') || process.env.VLLM_PROXY_DIAGNOSTICS || 'full').toLowerCase();
const DIAGNOSTICS_ENABLED = !['off', 'false', '0'].includes(DIAGNOSTICS_MODE);
const DIAGNOSTICS_DIR = getArgValue('--diagnostics-dir') || process.env.VLLM_PROXY_DIAGNOSTICS_DIR || path.join(__dirname, 'diagnostics');
const DIAGNOSTICS_REQUESTS_DIR = path.join(DIAGNOSTICS_DIR, 'requests');
const DIAGNOSTICS_CAPTURE_FULL = DIAGNOSTICS_ENABLED && DIAGNOSTICS_MODE !== 'summary';
const DIAGNOSTICS_PREVIEW_CHARS = Math.max(64, parseInt(getArgValue('--diagnostics-preview') || process.env.VLLM_PROXY_DIAGNOSTICS_PREVIEW || '1024', 10) || 1024);
const DIAGNOSTICS_RAW_PREVIEW_CHARS = Math.max(64, parseInt(getArgValue('--diagnostics-raw-preview') || process.env.VLLM_PROXY_DIAGNOSTICS_RAW_PREVIEW || '512', 10) || 512);
const THINK_OPEN = '<think>';
const THINK_CLOSE = '</think>';
const TOOL_CALL_OPEN = '<tool_call>';
const TOOL_CALL_CLOSE = '</tool_call>';

// Gemma 4 has no chat-template-kwargs equivalent to Qwen's enable_thinking —
// per Google's docs, thinking is triggered by the literal <|think|> token at
// the start of the system prompt. That has to be injected into the message
// content itself, not the template, hence systemPromptPrefix below.
const GEMMA4_THINK_TOKEN = '<|think|>';

// Context-window handling.
//
// vLLM's max_model_len is a *shared* budget: input + output must together stay
// under it. The real failure mode (deep into long agentic sessions) is vLLM
// returning a 400 "maximum context length" once the conversation crosses that
// wall — which Copilot surfaces as an opaque "request error" and then retries
// the identical over-limit request into a loop ("Recovered from a request
// error" ... "no response"). That is handled *reactively*, where the upstream
// 400 is caught (see streamOpenAIChat): clamp output to the remaining budget
// and retry once, or fall back to a graceful in-chat message telling the user
// to compact. The crude estimate below is ONLY a console heads-up — it must
// never reject a request (it badly overcounts repeated tokens, so it cannot be
// a gate; an earlier version of this guard rejected valid requests and played
// an audio alert, which produced false "request errors" of its own).
const CONTEXT_LIMIT_TOKENS = parseInt(getArgValue('--context-limit') || '262144', 10);
const CONTEXT_WARNING_THRESHOLD = parseFloat(getArgValue('--context-threshold') || '0.85');

function estimateTokenCount(messages) {
  // Rough estimate: ~4 chars per token for English text.
  // This doesn't account for system prompt overhead, tool definitions,
  // or chat template tokens — it's a conservative early warning, not a
  // precise count. Better to warn early than miss the overflow.
  if (!Array.isArray(messages)) return 0;
  let totalChars = 0;
  for (const msg of messages) {
    if (typeof msg?.content === 'string') {
      totalChars += msg.content.length;
    } else if (Array.isArray(msg?.content)) {
      for (const part of msg.content) {
        if (typeof part?.text === 'string') {
          totalChars += part.text.length;
        }
      }
    }
    if (typeof msg?.role === 'string') {
      totalChars += msg.role.length;
    }
  }
  return Math.ceil(totalChars / 4);
}

// Console-only heads-up. Never rejects, never plays sound. The estimate is
// deliberately ignored as a gate (it overcounts); actual overflow is recovered
// from at the upstream-400 catch site.
function warnIfContextLarge(messages, requestId) {
  const estimated = estimateTokenCount(messages);
  const warningAt = Math.floor(CONTEXT_LIMIT_TOKENS * CONTEXT_WARNING_THRESHOLD);
  if (estimated >= warningAt) {
    console.warn(`[proxy#${requestId}] context heads-up: rough estimate ${estimated} tokens >= ${warningAt} (${(CONTEXT_WARNING_THRESHOLD * 100).toFixed(0)}% of ${CONTEXT_LIMIT_TOKENS}). Estimate overcounts and is NOT a gate; if you hit an overflow, compact the conversation in VS Code.`);
  }
}
// MODEL_REQUEST_DEFAULTS: per-model request overrides applied before forwarding to vLLM.
// Each entry has:
//   pattern            — regex tested against the requested model name
//   id                 — stable identifier logged in proxy output
//   chatTemplateKwargs — merged into chat_template_kwargs on the request body
//   minMaxTokens       — floor for max_tokens (only applied if request omits or sets lower)
//   systemPromptPrefix — prepended to the system message content (creating one if absent),
//                        for models whose thinking mode is triggered by a literal prompt
//                        token rather than a chat-template kwarg (see Gemma 4 below)
//
// Qwopus3.6 (and Qwen3.6 family) supports thinking via vLLM's --reasoning-parser qwen3.
// The old "disable_qwopus_thinking" rule was a workaround for an earlier model version
// that did not support the qwen3 reasoning parser. It is no longer needed and actively
// breaks thinking visibility in VS Code.
const MODEL_REQUEST_DEFAULTS = [
  {
    pattern: /gemma-4/i,
    id: 'gemma4_thinking',
    systemPromptPrefix: GEMMA4_THINK_TOKEN,
  },
];

function execFileAsync(command, args) {
  return new Promise((resolve, reject) => {
    execFile(command, args, { windowsHide: true }, (error, stdout, stderr) => {
      if (error) {
        error.stdout = stdout;
        error.stderr = stderr;
        reject(error);
        return;
      }

      resolve({ stdout, stderr });
    });
  });
}

function delay(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

// Per-request correlation id + elapsed-time helpers. Concurrent requests
// produce interleaved log lines; tagging each with a stable id lets you
// trace one request's full lifecycle (received -> upstream status ->
// stream outcome) instead of guessing which lines belong together.
let requestSequence = 0;
function nextRequestId() {
  requestSequence += 1;
  return requestSequence;
}

function elapsedMs(startedAt) {
  return (Number(process.hrtime.bigint() - startedAt) / 1_000_000).toFixed(0);
}

function formatDiagnosticsTimestamp(date = new Date()) {
  return date.toISOString().replace(/[:.]/g, '-');
}

function sanitizeFileSegment(value) {
  return String(value || 'unknown')
    .replace(/[<>:"/\\|?*\x00-\x1F]+/g, '_')
    .replace(/\s+/g, '_')
    .replace(/_+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 80) || 'unknown';
}

function summarizeError(error) {
  if (!error || typeof error !== 'object') {
    return { message: String(error) };
  }

  return {
    name: error.name || 'Error',
    message: error.message || String(error),
    code: error.code,
    stack: typeof error.stack === 'string' ? previewText(error.stack, 4000) : undefined,
  };
}

function summarizeHeaders(headers) {
  if (!headers || typeof headers !== 'object') {
    return {};
  }

  const redactedKeys = new Set(['authorization', 'proxy-authorization', 'cookie', 'set-cookie']);
  const summary = {};

  for (const [key, value] of Object.entries(headers)) {
    const normalizedKey = String(key).toLowerCase();
    if (redactedKeys.has(normalizedKey)) {
      summary[normalizedKey] = '[redacted]';
      continue;
    }

    if (Array.isArray(value)) {
      summary[normalizedKey] = value.map((entry) => (typeof entry === 'string'
        ? summarizeTextField(entry, 240)
        : (DIAGNOSTICS_CAPTURE_FULL ? entry : previewText(entry, 240))));
      continue;
    }

    if (typeof value === 'string') {
      summary[normalizedKey] = summarizeTextField(value, 240);
      continue;
    }

    if (value && typeof value === 'object') {
      summary[normalizedKey] = DIAGNOSTICS_CAPTURE_FULL ? value : previewText(value, 240);
      continue;
    }

    summary[normalizedKey] = value;
  }

  return summary;
}

function safeStringify(value) {
  const seen = new WeakSet();

  try {
    return JSON.stringify(value, (key, current) => {
      if (current instanceof Error) {
        return summarizeError(current);
      }
      if (typeof current === 'bigint') {
        return current.toString();
      }
      if (current && typeof current === 'object') {
        if (seen.has(current)) {
          return '[Circular]';
        }
        seen.add(current);
      }
      return current;
    });
  } catch (error) {
    return JSON.stringify({
      error: error.message,
      fallback: String(value),
    });
  }
}

function previewText(value, maxChars = DIAGNOSTICS_PREVIEW_CHARS) {
  const text = typeof value === 'string' ? value : safeStringify(value);
  if (text.length <= maxChars) {
    return text;
  }

  return `${text.slice(0, maxChars)}... [truncated ${text.length - maxChars} chars]`;
}

function summarizeTextField(value, maxChars = DIAGNOSTICS_PREVIEW_CHARS) {
  if (typeof value !== 'string') {
    return undefined;
  }

  return {
    length: value.length,
    preview: previewText(value, maxChars),
  };
}

function summarizeContentPart(part) {
  if (typeof part === 'string') {
    return {
      type: 'text',
      ...summarizeTextField(part, DIAGNOSTICS_PREVIEW_CHARS),
    };
  }

  if (!part || typeof part !== 'object') {
    return {
      type: typeof part,
      preview: previewText(part, 120),
    };
  }

  const summary = {
    type: part.type || 'object',
  };

  if (typeof part.text === 'string') {
    summary.text = summarizeTextField(part.text, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (part.image_url && typeof part.image_url === 'object' && typeof part.image_url.url === 'string') {
    summary.image_url = {
      length: part.image_url.url.length,
      preview: previewText(part.image_url.url, 120),
    };
  }

  return summary;
}

function summarizeFunctionCall(functionCall) {
  if (!functionCall || typeof functionCall !== 'object') {
    return undefined;
  }

  const summary = {};

  if (typeof functionCall.name === 'string') {
    summary.name = functionCall.name;
  }

  if (typeof functionCall.arguments === 'string') {
    summary.arguments = summarizeTextField(functionCall.arguments, DIAGNOSTICS_PREVIEW_CHARS);
  } else if (functionCall.arguments !== undefined) {
    summary.arguments = DIAGNOSTICS_CAPTURE_FULL
      ? functionCall.arguments
      : previewText(functionCall.arguments, DIAGNOSTICS_PREVIEW_CHARS);
  }

  return summary;
}

function summarizeToolCall(toolCall, index = 0) {
  if (!toolCall || typeof toolCall !== 'object') {
    return {
      index,
      preview: previewText(toolCall, 120),
    };
  }

  const summary = {
    index,
  };

  if (typeof toolCall.id === 'string') {
    summary.id = toolCall.id;
  }

  if (typeof toolCall.type === 'string') {
    summary.type = toolCall.type;
  }

  if (toolCall.function !== undefined) {
    summary.function = summarizeFunctionCall(toolCall.function);
  }

  return summary;
}

function summarizeDelta(delta) {
  if (!delta || typeof delta !== 'object') {
    return {
      preview: previewText(delta, 120),
    };
  }

  const summary = {};

  if (delta.role !== undefined) {
    summary.role = delta.role;
  }

  if (delta.content !== undefined) {
    summary.content = summarizeTextField(delta.content, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (delta.reasoning !== undefined) {
    summary.reasoning = summarizeTextField(delta.reasoning, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (delta.reasoning_content !== undefined) {
    summary.reasoning_content = summarizeTextField(delta.reasoning_content, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (delta.thinking !== undefined) {
    summary.thinking = summarizeTextField(delta.thinking, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (Array.isArray(delta.tool_calls)) {
    summary.tool_calls = delta.tool_calls.map((toolCall, index) => summarizeToolCall(toolCall, index));
  }

  if (delta.function_call !== undefined) {
    summary.function_call = summarizeFunctionCall(delta.function_call);
  }

  return summary;
}

function summarizeMessage(message, index = 0) {
  if (!message || typeof message !== 'object') {
    return {
      index,
      type: typeof message,
      preview: previewText(message, 120),
    };
  }

  const summary = {
    index,
    role: message.role || 'unknown',
  };

  if (typeof message.name === 'string') {
    summary.name = message.name;
  }

  if (typeof message.tool_call_id === 'string') {
    summary.tool_call_id = message.tool_call_id;
  }

  if (message.content !== undefined) {
    if (typeof message.content === 'string') {
      summary.content = summarizeTextField(message.content, DIAGNOSTICS_PREVIEW_CHARS);
    } else if (Array.isArray(message.content)) {
      summary.content = {
        type: 'array',
        length: message.content.length,
        parts: message.content.map((part) => summarizeContentPart(part)),
      };
    } else {
      summary.content = DIAGNOSTICS_CAPTURE_FULL
        ? message.content
        : previewText(message.content, DIAGNOSTICS_PREVIEW_CHARS);
    }
  }

  if (typeof message.reasoning_content === 'string') {
    summary.reasoning_content = summarizeTextField(message.reasoning_content, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (typeof message.reasoning === 'string') {
    summary.reasoning = summarizeTextField(message.reasoning, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (typeof message.thinking === 'string') {
    summary.thinking = summarizeTextField(message.thinking, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (Array.isArray(message.tool_calls)) {
    summary.tool_calls = message.tool_calls.map((toolCall, toolIndex) => summarizeToolCall(toolCall, toolIndex));
  }

  if (message.function_call !== undefined) {
    summary.function_call = summarizeFunctionCall(message.function_call);
  }

  return summary;
}

function summarizeToolSpec(tool, index = 0) {
  if (!tool || typeof tool !== 'object') {
    return {
      index,
      preview: previewText(tool, 120),
    };
  }

  const summary = {
    index,
  };

  if (typeof tool.type === 'string') {
    summary.type = tool.type;
  }

  if (tool.function && typeof tool.function === 'object') {
    summary.function = {
      name: tool.function.name,
      description: summarizeTextField(tool.function.description, 200),
      parametersKeys: tool.function.parameters && typeof tool.function.parameters === 'object' && !Array.isArray(tool.function.parameters)
        ? Object.keys(tool.function.parameters)
        : undefined,
    };
  } else if (typeof tool.function === 'string') {
    summary.function = {
      name: tool.function,
    };
  }

  return summary;
}

function summarizeChatRequestBody(body) {
  if (!body || typeof body !== 'object') {
    return {
      type: typeof body,
      preview: previewText(body, 120),
    };
  }

  const summary = {};
  const directKeys = [
    'model',
    'name',
    'stream',
    'temperature',
    'top_p',
    'frequency_penalty',
    'presence_penalty',
    'max_tokens',
    'response_format',
    'tool_choice',
    'parallel_tool_calls',
    'thinking_token_budget',
    'seed',
    'stop',
  ];

  for (const key of directKeys) {
    if (body[key] !== undefined) {
      summary[key] = body[key];
    }
  }

  if (body.chat_template_kwargs !== undefined) {
    summary.chat_template_kwargs = body.chat_template_kwargs;
  }

  if (body.options !== undefined) {
    summary.options = body.options;
  }

  if (typeof body.prompt === 'string') {
    summary.prompt = summarizeTextField(body.prompt, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (typeof body.system === 'string') {
    summary.system = summarizeTextField(body.system, DIAGNOSTICS_PREVIEW_CHARS);
  }

  if (Array.isArray(body.messages)) {
    summary.messageCount = body.messages.length;
    summary.messages = body.messages.map((message, index) => summarizeMessage(message, index));
  }

  if (Array.isArray(body.tools)) {
    summary.toolCount = body.tools.length;
    summary.tools = body.tools.map((tool, index) => summarizeToolSpec(tool, index));
  }

  if (Array.isArray(body.images)) {
    summary.imageCount = body.images.length;
    summary.images = body.images.map((image) => summarizeTextField(image, 120));
  }

  return summary;
}

function summarizeOpenAIChoice(choice, index = 0) {
  if (!choice || typeof choice !== 'object') {
    return {
      index,
      preview: previewText(choice, 120),
    };
  }

  const summary = {
    index,
    choiceIndex: choice.index,
    finish_reason: choice.finish_reason ?? null,
  };

  if (choice.delta !== undefined) {
    summary.delta = summarizeDelta(choice.delta);
  }

  if (choice.message !== undefined) {
    summary.message = summarizeMessage(choice.message, index);
  }

  if (choice.logprobs !== undefined) {
    summary.logprobs = '[present]';
  }

  return summary;
}

function summarizeOpenAIChunk(chunk) {
  if (!chunk || typeof chunk !== 'object') {
    return {
      type: typeof chunk,
      preview: previewText(chunk, 120),
    };
  }

  const summary = {
    id: chunk.id,
    object: chunk.object,
    model: chunk.model,
    created: chunk.created,
  };

  if (chunk.system_fingerprint !== undefined) {
    summary.system_fingerprint = chunk.system_fingerprint;
  }

  if (chunk.usage !== undefined) {
    summary.usage = chunk.usage;
  }

  if (Array.isArray(chunk.choices)) {
    summary.choices = chunk.choices.map((choice, index) => summarizeOpenAIChoice(choice, index));
  }

  return summary;
}

function summarizeOllamaChunk(chunk) {
  if (!chunk || typeof chunk !== 'object') {
    return {
      type: typeof chunk,
      preview: previewText(chunk, 120),
    };
  }

  return {
    model: chunk.model,
    created_at: chunk.created_at,
    done: chunk.done,
    done_reason: chunk.done_reason,
    total_duration: chunk.total_duration,
    message: summarizeMessage(chunk.message),
  };
}

function ensureDiagnosticsDirectories() {
  fs.mkdirSync(DIAGNOSTICS_DIR, { recursive: true });
  fs.mkdirSync(DIAGNOSTICS_REQUESTS_DIR, { recursive: true });
}

function initializeDiagnosticsSession() {
  const session = {
    proxy: 'vllm-proxy',
    version: PROXY_VERSION,
    startedAt: PROXY_STARTED_AT,
    recordedAt: new Date().toISOString(),
    port: PORT,
    upstream: VLLM_URL,
    diagnosticsMode: DIAGNOSTICS_MODE,
    diagnosticsEnabled: DIAGNOSTICS_ENABLED,
    diagnosticsDir: DIAGNOSTICS_DIR,
    requestsDir: DIAGNOSTICS_REQUESTS_DIR,
    contextLimitTokens: CONTEXT_LIMIT_TOKENS,
    contextWarningThreshold: CONTEXT_WARNING_THRESHOLD,
    previewChars: DIAGNOSTICS_PREVIEW_CHARS,
    rawPreviewChars: DIAGNOSTICS_RAW_PREVIEW_CHARS,
    nodeVersion: process.version,
    platform: process.platform,
    pid: process.pid,
    cwd: process.cwd(),
    argv: process.argv,
  };

  ensureDiagnosticsDirectories();
  const sessionPath = path.join(DIAGNOSTICS_DIR, `session-${formatDiagnosticsTimestamp(new Date())}.json`);
  fs.writeFileSync(sessionPath, `${JSON.stringify(session, null, 2)}\n`, 'utf8');
  return {
    sessionPath,
    session,
  };
}

let diagnosticsAvailable = DIAGNOSTICS_ENABLED;
let diagnosticsSession = null;

function createDiagnosticsScope(meta) {
  if (!diagnosticsAvailable) {
    return null;
  }

  try {
    ensureDiagnosticsDirectories();

    const createdAt = new Date();
    const requestId = meta.requestId;
    const transport = sanitizeFileSegment(meta.transport || 'request');
    const filePath = path.join(
      DIAGNOSTICS_REQUESTS_DIR,
      `${formatDiagnosticsTimestamp(createdAt)}-request-${requestId}-${transport}.jsonl`,
    );
    const stream = fs.createWriteStream(filePath, { flags: 'a', encoding: 'utf8' });
    let closed = false;

    const writeRecord = (event, payload = {}) => {
      if (closed) {
        return;
      }

      const record = {
        ts: new Date().toISOString(),
        event,
        requestId,
        transport: meta.transport,
        requestPath: meta.requestPath,
        method: meta.method,
        proxyVersion: PROXY_VERSION,
        diagnosticsMode: DIAGNOSTICS_MODE,
        diagnosticsFile: filePath,
        sessionPath: diagnosticsSession?.sessionPath,
        elapsedMs: typeof meta.startedAt === 'bigint' ? elapsedMs(meta.startedAt) : undefined,
        ...payload,
      };

      const line = safeStringify(record);
      if (line) {
        stream.write(`${line}\n`);
      }
    };

    stream.on('error', (error) => {
      if (!closed) {
        console.warn(`[proxy#${requestId}] diagnostics write failed for ${filePath}: ${error.message}`);
      }
      closed = true;
      diagnosticsAvailable = false;
    });

    writeRecord('request-start', {
      headers: summarizeHeaders(meta.headers),
    });

    console.log(`[proxy#${requestId}] diagnostics trace -> ${filePath}`);

    return {
      filePath,
      record: writeRecord,
      end(payload = {}) {
        if (closed) {
          return;
        }
        writeRecord('request-end', payload);
        closed = true;
        stream.end();
      },
    };
  } catch (error) {
    diagnosticsAvailable = false;
    console.warn(`[proxy] diagnostics disabled after setup failure: ${error.message}`);
    return null;
  }
}

function registerDiagnosticsLifecycle(req, res, diagnostics, context = {}) {
  if (!diagnostics) {
    return;
  }

  req.once('aborted', () => {
    diagnostics.record('request-aborted', {
      ...context,
      requestComplete: req.complete,
      responseFinished: res.writableEnded || res.finished,
      socketBytesRead: req.socket?.bytesRead,
      socketBytesWritten: req.socket?.bytesWritten,
    });
  });

  req.once('close', () => {
    diagnostics.record('request-close', {
      ...context,
      requestComplete: req.complete,
      requestAborted: req.aborted,
      responseFinished: res.writableEnded || res.finished,
    });
  });

  res.once('finish', () => {
    diagnostics.record('response-finish', {
      ...context,
      statusCode: res.statusCode,
      headersSent: res.headersSent,
      writableEnded: res.writableEnded,
      finished: res.finished,
    });
  });

  res.once('close', () => {
    diagnostics.record('response-close', {
      ...context,
      statusCode: res.statusCode,
      headersSent: res.headersSent,
      writableEnded: res.writableEnded,
      finished: res.finished,
      destroyed: res.destroyed,
    });
  });
}

if (diagnosticsAvailable) {
  diagnosticsSession = initializeDiagnosticsSession();
  if (!diagnosticsSession) {
    diagnosticsAvailable = false;
  }
}

async function getListeningProcessInfo(port) {
  if (process.platform === 'win32') {
    return getWindowsListeningProcessInfo(port);
  }

  return getUnixListeningProcessInfo(port);
}

async function getWindowsListeningProcessInfo(port) {
  const script = [
    "$ErrorActionPreference = 'Stop'",
    `$connection = Get-NetTCPConnection -LocalPort ${port} -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1`,
    'if (-not $connection) { exit 0 }',
    '$proc = Get-CimInstance Win32_Process -Filter "ProcessId = $($connection.OwningProcess)"',
    'if (-not $proc) { exit 0 }',
    '[pscustomobject]@{',
    '  pid = [int]$proc.ProcessId',
    '  name = [string]$proc.Name',
    '  executablePath = [string]$proc.ExecutablePath',
    '  commandLine = [string]$proc.CommandLine',
    '} | ConvertTo-Json -Compress',
  ].join('\n');

  const { stdout } = await execFileAsync('powershell.exe', [
    '-NoLogo',
    '-NoProfile',
    '-NonInteractive',
    '-Command',
    script,
  ]);

  if (!stdout.trim()) {
    return null;
  }

  return JSON.parse(stdout.trim());
}

async function getUnixListeningProcessInfo(port) {
  let pidOutput;
  try {
    const result = await execFileAsync('lsof', ['-nP', `-iTCP:${port}`, '-sTCP:LISTEN', '-t']);
    pidOutput = result.stdout;
  } catch (error) {
    if (error.code === 1) {
      return null;
    }
    return null;
  }

  const pid = parseInt(pidOutput.trim().split(/\r?\n/)[0], 10);
  if (!Number.isInteger(pid)) {
    return null;
  }

  try {
    const { stdout } = await execFileAsync('ps', ['-p', String(pid), '-o', 'comm=', '-o', 'args=']);
    const trimmed = stdout.trim();
    if (!trimmed) {
      return { pid, name: '', executablePath: '', commandLine: '' };
    }

    const firstSpace = trimmed.indexOf(' ');
    if (firstSpace < 0) {
      return { pid, name: trimmed, executablePath: '', commandLine: trimmed };
    }

    return {
      pid,
      name: trimmed.slice(0, firstSpace).trim(),
      executablePath: '',
      commandLine: trimmed.slice(firstSpace + 1).trim(),
    };
  } catch {
    return { pid, name: '', executablePath: '', commandLine: '' };
  }
}

function describeProcess(processInfo) {
  const name = processInfo.name || 'unknown';
  const pid = processInfo.pid || 'unknown';
  return `${name} (pid ${pid})`;
}

function classifyPortOwner(processInfo) {
  const name = (processInfo.name || '').toLowerCase();
  const commandLine = (processInfo.commandLine || '').toLowerCase();

  if (name.includes('ollama') || commandLine.includes('ollama')) {
    return 'ollama';
  }

  if (commandLine.includes('proxy.js')) {
    return 'proxy';
  }

  return null;
}

async function terminateProcess(processInfo) {
  if (!processInfo?.pid || processInfo.pid === process.pid) {
    throw new Error(`Refusing to terminate ${describeProcess(processInfo || {})}`);
  }

  if (process.platform === 'win32') {
    await execFileAsync('taskkill', ['/PID', String(processInfo.pid), '/T', '/F']);
    return;
  }

  process.kill(processInfo.pid, 'SIGTERM');
}

async function waitForPortRelease(port, attempts = 20, intervalMs = 250) {
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    const processInfo = await getListeningProcessInfo(port);
    if (!processInfo) {
      return true;
    }

    await delay(intervalMs);
  }

  return false;
}

async function ensurePortAvailable(port) {
  const processInfo = await getListeningProcessInfo(port);
  if (!processInfo) {
    return;
  }

  const ownerType = classifyPortOwner(processInfo);
  if (!ownerType) {
    throw new Error(`Port ${port} is already in use by ${describeProcess(processInfo)}. Refusing to terminate an unrelated process.`);
  }

  console.log(`[proxy] Port ${port} is already in use by ${describeProcess(processInfo)}; terminating stale ${ownerType} listener.`);
  await terminateProcess(processInfo);

  const released = await waitForPortRelease(port);
  if (!released) {
    throw new Error(`Port ${port} remained in use after terminating ${describeProcess(processInfo)}.`);
  }

  console.log(`[proxy] Reclaimed port ${port}.`);
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

function sendText(res, statusCode, body) {
  res.writeHead(statusCode, {
    'Content-Type': 'text/plain; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

function logIncomingRequest(req) {
  const url = new URL(req.url, `http://localhost:${PORT}`);
  const userAgent = req.headers['user-agent'] || 'unknown';
  const accept = req.headers.accept || 'unknown';
  console.log(`[proxy] ${req.method} ${url.pathname} ua=${JSON.stringify(userAgent)} accept=${JSON.stringify(accept)}`);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let body = '';
    req.on('data', (chunk) => {
      body += chunk;
    });
    req.on('end', () => resolve(body));
    req.on('error', reject);
  });
}

async function readJsonBody(req) {
  const body = await readBody(req);
  if (!body) {
    return {};
  }
  return JSON.parse(body);
}

function requestUpstream(method, pathname, body, headers = {}) {
  return new Promise((resolve, reject) => {
    const upstreamUrl = new URL(pathname, VLLM_URL);
    const request = http.request({
      hostname: upstreamUrl.hostname,
      port: upstreamUrl.port,
      path: `${upstreamUrl.pathname}${upstreamUrl.search}`,
      method,
      headers,
    }, (response) => {
      const chunks = [];
      response.on('data', (chunk) => chunks.push(chunk));
      response.on('end', () => {
        resolve({
          statusCode: response.statusCode || 500,
          headers: response.headers,
          body: Buffer.concat(chunks).toString('utf8'),
        });
      });
    });

    request.on('error', reject);
    if (body) {
      request.write(body);
    }
    request.end();
  });
}

function startUpstreamChat(body, onResponse) {
  return new Promise((resolve, reject) => {
    const upstreamUrl = new URL('/v1/chat/completions', VLLM_URL);
    const serializedBody = JSON.stringify(body);
    const request = http.request({
      hostname: upstreamUrl.hostname,
      port: upstreamUrl.port,
      path: upstreamUrl.pathname,
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Content-Length': Buffer.byteLength(serializedBody),
      },
      // Idle-socket timeout — fires if NO bytes flow (in either direction) for
      // this long, which includes vLLM's prefill phase, not just generation
      // gaps. 120s proved too tight for long-context requests on a 31B model:
      // prefill alone can run past it, the proxy kills the connection mid-
      // prefill, Copilot sees a stream with zero choices ("Response contained
      // no choices"), and retries the identical request into the same wall.
      // 10 minutes gives realistic headroom for large-context prefill while
      // still catching genuinely hung connections.
      timeout: 600_000,
    }, (response) => {
      onResponse(response);
      resolve();
    });

    request.on('error', reject);
    // If vLLM doesn't respond within the timeout, reject so the caller
    // can surface a proper error instead of hanging forever.
    request.on('timeout', () => {
      request.destroy(new Error('Upstream request timed out after 600s'));
    });
    request.write(serializedBody);
    request.end();
  });
}

function createLineParser(onLine) {
  let buffer = '';

  return {
    push(chunk) {
      buffer += chunk.toString('utf8').replace(/\r\n/g, '\n');

      let newlineIndex = buffer.indexOf('\n');
      while (newlineIndex >= 0) {
        const line = buffer.slice(0, newlineIndex);
        buffer = buffer.slice(newlineIndex + 1);
        onLine(line);
        newlineIndex = buffer.indexOf('\n');
      }
    },
    flush() {
      if (buffer.length > 0) {
        onLine(buffer);
        buffer = '';
      }
    },
  };
}

function createToolCallState() {
  return { state: 0, buffer: '', nextIndex: 0 };
}

function createThinkState() {
  return {
    state: 0,
    buffer: '',
    toolCallState: createToolCallState(),
    sawLength: false,
    sawOutput: false,
    sawToolCalls: false,
  };
}

function coerceStructuredValue(value) {
  if (typeof value !== 'string') {
    return value;
  }

  const trimmed = value.trim();
  if (trimmed.length === 0) {
    return '';
  }

  if (trimmed === 'null') {
    return null;
  }
  if (trimmed === 'true') {
    return true;
  }
  if (trimmed === 'false') {
    return false;
  }
  if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) {
    return Number(trimmed);
  }

  if ((trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'))) {
    try {
      return JSON.parse(trimmed);
    } catch {
      // Keep the raw string below.
    }
  }

  return trimmed;
}

function normalizeStructuredToolCallPayload(payload, index, options = {}) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    return null;
  }

  const functionObject = payload.function && typeof payload.function === 'object' && !Array.isArray(payload.function)
    ? payload.function
    : {};
  const functionName = typeof functionObject.name === 'string' && functionObject.name.length > 0
    ? functionObject.name
    : typeof payload.name === 'string'
      ? payload.name
      : '';
  if (!functionName) {
    return null;
  }

  const rawArguments = functionObject.arguments !== undefined ? functionObject.arguments : payload.arguments;
  const preserveRawArguments = options.preserveRawArguments === true;
  let argumentsValue = '';
  if (preserveRawArguments) {
    if (typeof rawArguments === 'string') {
      argumentsValue = rawArguments;
    } else if (rawArguments && typeof rawArguments === 'object' && !Array.isArray(rawArguments)) {
      argumentsValue = JSON.stringify(rawArguments);
    } else if (rawArguments !== undefined && rawArguments !== null) {
      argumentsValue = String(rawArguments);
    }
  } else if (rawArguments && typeof rawArguments === 'object' && !Array.isArray(rawArguments)) {
    argumentsValue = rawArguments;
  } else if (typeof rawArguments === 'string') {
    const trimmedArguments = rawArguments.trim();
    if (trimmedArguments.length > 0) {
      try {
        const parsedArguments = JSON.parse(trimmedArguments);
        if (parsedArguments && typeof parsedArguments === 'object' && !Array.isArray(parsedArguments)) {
          argumentsValue = parsedArguments;
        } else {
          argumentsValue = { raw: trimmedArguments };
        }
      } catch {
        argumentsValue = { raw: trimmedArguments };
      }
    }
  }

  const id = typeof payload.id === 'string' && payload.id.length > 0 ? payload.id : `tool_call_${index + 1}`;
  const toolCallIndex = typeof payload.index === 'number' ? payload.index : index;
  return {
    index: toolCallIndex,
    id,
    type: 'function',
    function: {
      name: functionName,
      arguments: preserveRawArguments && typeof argumentsValue === 'string'
        ? argumentsValue
        : JSON.stringify(argumentsValue),
    },
  };
}

function parseStructuredToolCallBlock(block, index) {
  const trimmed = typeof block === 'string' ? block.trim() : '';
  if (!trimmed) {
    return null;
  }

  try {
    const parsed = JSON.parse(trimmed);
    const normalized = normalizeStructuredToolCallPayload(parsed, index);
    if (normalized) {
      return normalized;
    }
  } catch {
    // Fall through to the tolerant XML-ish parser below.
  }

  const functionMatch = /<function\s*=\s*([^>]+?)\s*>/i.exec(trimmed);
  const functionName = functionMatch?.[1]?.trim() || '';
  const argumentsValue = {};
  const parameterRegex = /<parameter\s*=\s*([^>]+?)>\s*([\s\S]*?)(?=(?:<parameter\s*=|<\/parameter>|parameter>|<\/function>|<\/tool_call>|$))/gi;

  let match;
  while ((match = parameterRegex.exec(trimmed)) !== null) {
    const parameterName = match[1]?.trim() || '';
    if (!parameterName) {
      continue;
    }
    argumentsValue[parameterName] = coerceStructuredValue(match[2] || '');
  }

  if (!functionName) {
    return null;
  }

  return normalizeStructuredToolCallPayload({
    name: functionName,
    arguments: argumentsValue,
  }, index);
}

function getMatchingSuffixLength(text, token) {
  const maxPartial = Math.min(token.length - 1, text.length);
  for (let length = maxPartial; length > 0; length -= 1) {
    const suffix = text.slice(text.length - length);
    if (token.startsWith(suffix)) {
      return length;
    }
  }
  return 0;
}

function extractStructuredToolCallsFromText(text, state) {
  if (typeof text !== 'string' || text.length === 0) {
    return { text: '', toolCalls: [] };
  }

  const toolCallState = state || createToolCallState();
  let combined = `${toolCallState.buffer}${text}`;
  toolCallState.buffer = '';

  let output = '';
  const toolCalls = [];

  while (combined.length > 0) {
    if (toolCallState.state === 0) {
      const openIndex = combined.indexOf(TOOL_CALL_OPEN);
      if (openIndex < 0) {
        const partialLength = getMatchingSuffixLength(combined, TOOL_CALL_OPEN);
        if (partialLength > 0) {
          output += combined.slice(0, combined.length - partialLength);
          toolCallState.buffer = combined.slice(combined.length - partialLength);
        } else {
          output += combined;
        }
        break;
      }

      output += combined.slice(0, openIndex);
      combined = combined.slice(openIndex + TOOL_CALL_OPEN.length);
      toolCallState.state = 1;
      continue;
    }

    const closeIndex = combined.indexOf(TOOL_CALL_CLOSE);
    if (closeIndex < 0) {
      toolCallState.buffer += combined;
      break;
    }

    const block = `${toolCallState.buffer}${combined.slice(0, closeIndex)}`;
    const parsedCall = parseStructuredToolCallBlock(block, toolCallState.nextIndex);
    if (parsedCall) {
      toolCalls.push(parsedCall);
      toolCallState.nextIndex += 1;
    } else {
      output += `${TOOL_CALL_OPEN}${block}${TOOL_CALL_CLOSE}`;
    }

    combined = combined.slice(closeIndex + TOOL_CALL_CLOSE.length);
    toolCallState.buffer = '';
    toolCallState.state = 0;
  }

  return {
    text: output,
    toolCalls,
  };
}

function normalizeOpenAIToolCalls(toolCalls, options = {}) {
  if (!toolCalls) {
    return [];
  }

  const list = Array.isArray(toolCalls) ? toolCalls : [toolCalls];
  const normalized = [];
  for (let index = 0; index < list.length; index += 1) {
    const converted = normalizeStructuredToolCallPayload(list[index], index, options);
    if (converted) {
      normalized.push(converted);
    }
  }

  return normalized;
}

function normalizeAssistantFinishReason(finishReason, hasOutput, hasToolCalls) {
  if (!finishReason) {
    if (hasToolCalls) {
      return 'tool_calls';
    }
    if (hasOutput) {
      return 'stop';
    }
    return finishReason;
  }

  if (finishReason === 'length') {
    if (hasToolCalls) {
      return 'tool_calls';
    }
    if (hasOutput) {
      return 'stop';
    }
  }

  if ((finishReason === 'function_call' || finishReason === 'tool_calls') && hasToolCalls) {
    return 'tool_calls';
  }

  return finishReason;
}

function addReasoningAliases(delta, reasoningText) {
  if (!reasoningText) {
    return;
  }
  delta.reasoning = reasoningText;
  delta.reasoning_content = reasoningText;
  delta.reasoning_text = reasoningText;
  delta.thinking = reasoningText;
}

function sanitizeVisibleContent(content) {
  if (typeof content !== 'string' || content.length === 0) {
    return content;
  }

  return content
    .replace(/<\|im_start\|>user/gi, '')
    .replace(/<\|im_start\|>assistant/gi, '')
    .replace(/<\|im_start\|>/gi, '')
    .replace(/<\|im_end\|>/gi, '')
    .replace(/<\|endoftext\|>/gi, '');
}

function extractVisibleAndThinking(content, existingReasoning = '') {
  const thinkState = createThinkState();
  const processed = processContentChunk(content || '', thinkState);
  const reasoningState = thinkState.toolCallState;
  const reasoningPieces = [];
  const toolCalls = [];

  for (const piece of [existingReasoning, processed.reasoning || '']) {
    if (typeof piece !== 'string' || piece.length === 0) {
      continue;
    }
    const extracted = extractStructuredToolCallsFromText(piece, reasoningState);
    if (extracted.toolCalls.length > 0) {
      toolCalls.push(...extracted.toolCalls);
    }
    if (extracted.text.length > 0) {
      reasoningPieces.push(extracted.text);
    }
  }

  const visibleExtraction = extractStructuredToolCallsFromText(processed.content || '', reasoningState);
  if (visibleExtraction.toolCalls.length > 0) {
    toolCalls.push(...visibleExtraction.toolCalls);
  }
  const visible = sanitizeVisibleContent(visibleExtraction.text || '');

  return {
    content: visible,
    reasoning: reasoningPieces.join(''),
    toolCalls,
  };
}

function processContentChunk(content, thinkState) {
  if (!content) {
    return { reasoning: '', content: '' };
  }

  const combined = thinkState.buffer + content;
  thinkState.buffer = '';

  switch (thinkState.state) {
    case 0: {
      const openIndex = combined.indexOf(THINK_OPEN);
      if (openIndex >= 0) {
        thinkState.state = 1;
        const textBefore = combined.slice(0, openIndex);
        const afterOpen = combined.slice(openIndex + THINK_OPEN.length);
        const closeIndex = afterOpen.indexOf(THINK_CLOSE);

        if (closeIndex >= 0) {
          thinkState.state = 2;
          return {
            reasoning: afterOpen.slice(0, closeIndex).trim(),
            content: textBefore + afterOpen.slice(closeIndex + THINK_CLOSE.length),
          };
        }

        thinkState.buffer = afterOpen;
        return { reasoning: '', content: textBefore };
      }

      const maxPartial = Math.min(THINK_OPEN.length - 1, combined.length);
      for (let i = maxPartial; i > 0; i -= 1) {
        const suffix = combined.slice(combined.length - i);
        if (THINK_OPEN.startsWith(suffix)) {
          thinkState.buffer = suffix;
          return {
            reasoning: '',
            content: combined.slice(0, combined.length - i),
          };
        }
      }

      return { reasoning: '', content: combined };
    }

    case 1: {
      const closeIndex = combined.indexOf(THINK_CLOSE);
      if (closeIndex >= 0) {
        thinkState.state = 2;
        return {
          reasoning: combined.slice(0, closeIndex).trim(),
          content: combined.slice(closeIndex + THINK_CLOSE.length),
        };
      }

      const maxPartial = Math.min(THINK_CLOSE.length - 1, combined.length);
      for (let i = maxPartial; i > 0; i -= 1) {
        const suffix = combined.slice(combined.length - i);
        if (THINK_CLOSE.startsWith(suffix)) {
          thinkState.buffer = suffix;
          return {
            reasoning: combined.slice(0, combined.length - i),
            content: '',
          };
        }
      }

      return { reasoning: combined, content: '' };
    }

    default:
      return { reasoning: '', content: combined };
  }
}

function translateOpenAIChunk(data, thinkState, diagnostics = null) {
  const chunk = JSON.parse(data);
  const choice = chunk.choices?.[0];
  if (!choice) {
    if (diagnostics) {
      diagnostics.record('openai-chunk-without-choice', {
        rawBytes: Buffer.byteLength(data),
        rawData: DIAGNOSTICS_CAPTURE_FULL ? data : previewText(data, DIAGNOSTICS_RAW_PREVIEW_CHARS),
        summary: DIAGNOSTICS_CAPTURE_FULL ? chunk : summarizeOpenAIChunk(chunk),
      });
    }
    return chunk;
  }

  const delta = choice.delta || {};
  const originalFinishReason = choice.finish_reason ?? null;
  const toolCallState = thinkState?.toolCallState || createToolCallState();
  const hadContentField = typeof delta.content === 'string';
  const hadReasoningField = typeof delta.reasoning === 'string' || typeof delta.reasoning_content === 'string';
  const reasoningParts = [];
  const visibleParts = [];
  const structuredToolCalls = [];

  const collectText = (text, targetParts) => {
    if (typeof text !== 'string' || text.length === 0) {
      return;
    }

    const extracted = extractStructuredToolCallsFromText(text, toolCallState);
    if (extracted.toolCalls.length > 0) {
      structuredToolCalls.push(...extracted.toolCalls);
    }
    if (extracted.text.length > 0) {
      targetParts.push(extracted.text);
    }
  };

  if (typeof delta.reasoning === 'string' && delta.reasoning.length > 0) {
    collectText(delta.reasoning, reasoningParts);
  }

  if (typeof delta.reasoning_content === 'string' && delta.reasoning_content.length > 0) {
    collectText(delta.reasoning_content, reasoningParts);
  }

  if (typeof delta.content === 'string' && delta.content.length > 0) {
    const processed = processContentChunk(delta.content, thinkState);
    if (processed.reasoning) {
      collectText(processed.reasoning, reasoningParts);
    }
    if (processed.content) {
      collectText(processed.content, visibleParts);
    }
  }

  const existingToolCalls = normalizeOpenAIToolCalls(delta.tool_calls, { preserveRawArguments: true });
  const legacyFunctionCall = normalizeOpenAIToolCalls(delta.function_call, { preserveRawArguments: true });
  const toolCalls = [...existingToolCalls, ...legacyFunctionCall, ...structuredToolCalls];
  const hasOutput = reasoningParts.length > 0 || visibleParts.length > 0 || toolCalls.length > 0;
  const hasToolCalls = toolCalls.length > 0 || thinkState.sawToolCalls;

  if (diagnostics && (Array.isArray(delta.tool_calls) || delta.function_call !== undefined || structuredToolCalls.length > 0)) {
    diagnostics.record('openai-tool-call-normalized', {
      rawBytes: Buffer.byteLength(data),
      rawData: DIAGNOSTICS_CAPTURE_FULL ? data : previewText(data, DIAGNOSTICS_RAW_PREVIEW_CHARS),
      incomingToolCalls: Array.isArray(delta.tool_calls)
        ? delta.tool_calls.map((toolCall, index) => summarizeToolCall(toolCall, index))
        : [],
      incomingFunctionCall: delta.function_call !== undefined
        ? summarizeFunctionCall(delta.function_call)
        : undefined,
      normalizedToolCalls: toolCalls.map((toolCall, index) => summarizeToolCall(toolCall, index)),
      existingToolCallCount: existingToolCalls.length,
      legacyFunctionCallCount: legacyFunctionCall.length,
      structuredToolCallCount: structuredToolCalls.length,
      preserveRawArguments: true,
    });
  }

  if (toolCalls.length > 0) {
    delta.tool_calls = toolCalls;
  }

  if (hadContentField) {
    delta.content = sanitizeVisibleContent(visibleParts.join(''));
  }

  if (hasOutput && !delta.role) {
    delta.role = 'assistant';
  }

  if (hadReasoningField || reasoningParts.length > 0) {
    const reasoningText = reasoningParts.join('');
    if (reasoningText.length > 0) {
      addReasoningAliases(delta, reasoningText);
    } else {
      delta.reasoning = '';
      delta.reasoning_content = '';
      delta.reasoning_text = '';
      delta.thinking = '';
    }
  }

  if (choice.finish_reason) {
    if (choice.finish_reason === 'length') {
      thinkState.sawLength = true;
    }
    const normalizedFinishReason = normalizeAssistantFinishReason(
      choice.finish_reason,
      thinkState.sawOutput || hasOutput,
      hasToolCalls,
    );
    if (normalizedFinishReason) {
      choice.finish_reason = normalizedFinishReason;
    }
  }

  const finalFinishReason = choice.finish_reason ?? null;
  thinkState.sawOutput = thinkState.sawOutput || hasOutput;
  thinkState.sawToolCalls = thinkState.sawToolCalls || hasToolCalls;

  choice.delta = delta;
  chunk.choices[0] = choice;

  if (diagnostics) {
    const extractedToolCalls = structuredToolCalls.length > 0
      ? structuredToolCalls.map((toolCall, index) => summarizeToolCall(toolCall, index))
      : [];
    diagnostics.record('openai-chunk-translated', {
      rawBytes: Buffer.byteLength(data),
      rawData: DIAGNOSTICS_CAPTURE_FULL ? data : previewText(data, DIAGNOSTICS_RAW_PREVIEW_CHARS),
      summary: DIAGNOSTICS_CAPTURE_FULL ? chunk : summarizeOpenAIChunk(chunk),
      originalFinishReason,
      finalFinishReason,
      hadContentField,
      hadReasoningField,
      hasOutput,
      hasToolCalls,
      sawLength: thinkState.sawLength,
      sawOutput: thinkState.sawOutput,
      sawToolCalls: thinkState.sawToolCalls,
      reasoningBytes: reasoningParts.reduce((total, part) => total + part.length, 0),
      visibleBytes: visibleParts.reduce((total, part) => total + part.length, 0),
      extractedToolCalls,
      existingToolCalls: existingToolCalls.length,
      legacyFunctionCalls: legacyFunctionCall.length,
      translatedToolCallCount: toolCalls.length,
    });

    if (originalFinishReason !== finalFinishReason) {
      diagnostics.record('openai-finish-reason-normalized', {
        from: originalFinishReason,
        to: finalFinishReason,
        hasOutput,
        hasToolCalls,
        sawLength: thinkState.sawLength,
        sawOutput: thinkState.sawOutput,
        sawToolCalls: thinkState.sawToolCalls,
      });
    }
  }

  return chunk;
}

function normalizeOpenAIParams(body) {
  const normalized = { ...body };
  if (normalized.topP !== undefined && normalized.top_p === undefined) {
    normalized.top_p = normalized.topP;
  }
  if (normalized.frequencyPenalty !== undefined && normalized.frequency_penalty === undefined) {
    normalized.frequency_penalty = normalized.frequencyPenalty;
  }
  if (normalized.presencePenalty !== undefined && normalized.presence_penalty === undefined) {
    normalized.presence_penalty = normalized.presencePenalty;
  }
  if (normalized.maxOutputTokens !== undefined && normalized.max_tokens === undefined) {
    normalized.max_tokens = normalized.maxOutputTokens;
  }
  if (normalized.chatTemplateKwargs !== undefined && normalized.chat_template_kwargs === undefined) {
    normalized.chat_template_kwargs = normalized.chatTemplateKwargs;
  }
  if (normalized.thinkingTokenBudget !== undefined && normalized.thinking_token_budget === undefined) {
    normalized.thinking_token_budget = normalized.thinkingTokenBudget;
  }
  delete normalized.topP;
  delete normalized.frequencyPenalty;
  delete normalized.presencePenalty;
  delete normalized.maxOutputTokens;
  delete normalized.chatTemplateKwargs;
  delete normalized.thinkingTokenBudget;
  return normalized;
}

// Prepends `prefix` to the system message's content, creating a system message
// at the front of the conversation if none exists. Guards against double-prefixing
// so retried/continued requests (which already carry the prefix from a prior turn)
// aren't mutated again.
function applySystemPromptPrefix(body, prefix) {
  if (!Array.isArray(body.messages)) {
    return false;
  }

  const systemMessage = body.messages.find((message) => message?.role === 'system');
  if (systemMessage) {
    if (typeof systemMessage.content !== 'string' || systemMessage.content.startsWith(prefix)) {
      return false;
    }
    systemMessage.content = `${prefix}\n${systemMessage.content}`;
    return true;
  }

  body.messages.unshift({ role: 'system', content: prefix });
  return true;
}

function applyModelRequestDefaults(body) {
  const matchedDefaults = MODEL_REQUEST_DEFAULTS.find((entry) => entry.pattern.test(String(body?.model || '')));
  if (!matchedDefaults) {
    return null;
  }

  if (typeof matchedDefaults.minMaxTokens === 'number') {
    const requestedMaxTokens = Number.isFinite(body.max_tokens) ? body.max_tokens : undefined;
    if (requestedMaxTokens === undefined || requestedMaxTokens < matchedDefaults.minMaxTokens) {
      body.max_tokens = matchedDefaults.minMaxTokens;
    }
  }

  if (matchedDefaults.systemPromptPrefix) {
    applySystemPromptPrefix(body, matchedDefaults.systemPromptPrefix);
  }

  if (matchedDefaults.chatTemplateKwargs) {
    const existingKwargs = body.chat_template_kwargs;
    const alreadyDecided = body.thinking_token_budget !== undefined
      || (existingKwargs && typeof existingKwargs === 'object' && !Array.isArray(existingKwargs) && existingKwargs.enable_thinking !== undefined);

    if (!alreadyDecided) {
      const safeKwargs = existingKwargs && typeof existingKwargs === 'object' && !Array.isArray(existingKwargs)
        ? existingKwargs
        : {};

      body.chat_template_kwargs = {
        ...safeKwargs,
        ...matchedDefaults.chatTemplateKwargs,
      };
    }
  }

  return matchedDefaults.id;
}

function toOpenAIImagePart(image) {
  if (typeof image !== 'string' || image.length === 0) {
    return null;
  }

  let url = image;
  if (!/^data:|^https?:/i.test(image)) {
    url = `data:image/png;base64,${image}`;
  }

  return {
    type: 'image_url',
    image_url: { url },
  };
}

function mapOllamaMessages(messages) {
  return (messages || []).map((message) => {
    const mapped = { role: message?.role || 'user' };

    if (Array.isArray(message?.images) && message.images.length > 0) {
      const content = [];
      if (typeof message.content === 'string' && message.content.length > 0) {
        content.push({ type: 'text', text: message.content });
      }
      for (const image of message.images) {
        const imagePart = toOpenAIImagePart(image);
        if (imagePart) {
          content.push(imagePart);
        }
      }
      mapped.content = content.length > 0 ? content : '';
    } else {
      mapped.content = message?.content ?? '';
    }

    if (message?.tool_call_id) {
      mapped.tool_call_id = message.tool_call_id;
    }

    return mapped;
  });
}

function mapOllamaRequest(body) {
  const mapped = {
    model: body.model || body.name,
    messages: Array.isArray(body.messages) ? mapOllamaMessages(body.messages) : undefined,
    stream: body.stream !== false,
  };

  if (!mapped.messages && typeof body.prompt === 'string') {
    mapped.messages = [];
    if (typeof body.system === 'string' && body.system.length > 0) {
      mapped.messages.push({ role: 'system', content: body.system });
    }
    mapped.messages.push({ role: 'user', content: body.prompt });
  }

  const options = body.options || {};
  if (options.temperature !== undefined) {
    mapped.temperature = options.temperature;
  }
  if (options.top_p !== undefined) {
    mapped.top_p = options.top_p;
  }
  if (options.stop !== undefined) {
    mapped.stop = options.stop;
  }
  if (options.seed !== undefined) {
    mapped.seed = options.seed;
  }
  if (options.num_predict !== undefined) {
    mapped.max_tokens = options.num_predict;
  }

  if (body.format === 'json') {
    mapped.response_format = { type: 'json_object' };
  }

  return mapped;
}

async function fetchVllmModels() {
  const response = await requestUpstream('GET', '/v1/models');
  let payload;

  try {
    payload = JSON.parse(response.body);
  } catch (error) {
    throw new Error(`Invalid /v1/models response: ${error.message}`);
  }

  if (response.statusCode !== 200) {
    throw new Error(payload?.error?.message || payload?.error || 'Upstream model listing failed');
  }

  return Array.isArray(payload.data) ? payload.data : [];
}

function inferFamily(modelId) {
  const lower = String(modelId || '').toLowerCase();
  const families = ['qwen', 'llama', 'mistral', 'gemma', 'deepseek', 'phi', 'nemotron', 'qwq'];
  return families.find((family) => lower.includes(family)) || 'unknown';
}

function inferParameterSize(modelId) {
  const match = String(modelId || '').match(/(\d+(?:\.\d+)?)[ -]?[ab]\b/i);
  return match ? `${match[1]}B` : 'unknown';
}

function inferQuantization(modelId) {
  const match = String(modelId || '').match(/(q\d+(?:_[a-z0-9]+)*)/i);
  return match ? match[1].toUpperCase() : 'unknown';
}

function toDisplayModelName(modelId) {
  const text = String(modelId || 'unknown-model');
  const baseName = text.split(/[\\/]/).filter(Boolean).pop() || text;
  return baseName.includes(':') ? baseName : `${baseName}:latest`;
}

function toModelRecord(model) {
  const upstreamId = model.id || model.model || model.name;
  return {
    upstreamId,
    displayName: toDisplayModelName(upstreamId),
    created: model.created,
    size: model.size,
    // Shared input+output budget enforced by vLLM. Used to recover from
    // context-overflow 400s (clamp output to remaining budget, or graceful msg).
    maxModelLen: typeof model.max_model_len === 'number' ? model.max_model_len : undefined,
  };
}

function resolveRequestedModel(models, requestedId) {
  const normalizedRequested = String(requestedId || '').trim();
  const normalizedWithoutLatest = normalizedRequested.replace(/:latest$/i, '');

  for (const model of models) {
    const record = toModelRecord(model);
    const displayWithoutLatest = record.displayName.replace(/:latest$/i, '');
    if (
      normalizedRequested === record.upstreamId ||
      normalizedRequested === record.displayName ||
      normalizedWithoutLatest === displayWithoutLatest
    ) {
      return record;
    }
  }

  return null;
}

function stableDigest(modelId) {
  return createHash('sha256').update(String(modelId || 'unknown-model')).digest('hex');
}

function toOllamaModel(model) {
  const record = toModelRecord(model);
  const family = inferFamily(record.displayName);
  const createdAt = typeof record.created === 'number'
    ? new Date(record.created * 1000).toISOString()
    : PROXY_STARTED_AT;

  return {
    name: record.displayName,
    model: record.displayName,
    modified_at: createdAt,
    size: typeof record.size === 'number' ? record.size : 0,
    digest: stableDigest(record.upstreamId),
    details: {
      parent_model: '',
      format: 'gguf',
      family,
      families: family === 'unknown' ? [] : [family],
      parameter_size: inferParameterSize(record.displayName),
      quantization_level: inferQuantization(record.displayName),
    },
  };
}

function buildOllamaShowPayload(modelRecord) {
  const family = inferFamily(modelRecord.displayName);
  return {
    license: 'proxied-via-vllm-proxy',
    modelfile: `FROM ${modelRecord.displayName}\n# Upstream vLLM model: ${modelRecord.upstreamId}`,
    parameters: '',
    template: '',
    system: '',
    details: {
      parent_model: '',
      format: 'gguf',
      family,
      families: family === 'unknown' ? [] : [family],
      parameter_size: inferParameterSize(modelRecord.displayName),
      quantization_level: inferQuantization(modelRecord.displayName),
    },
    model_info: {
      'proxy.backend': 'vllm',
      'proxy.upstream_url': VLLM_URL,
      'proxy.upstream_model_id': modelRecord.upstreamId,
    },
    capabilities: ['completion'],
  };
}

function mapToolCallsToOllama(toolCalls) {
  if (!Array.isArray(toolCalls) || toolCalls.length === 0) {
    return undefined;
  }

  return toolCalls.map((toolCall, index) => {
    let args = toolCall?.function?.arguments;
    if (typeof args === 'string') {
      try {
        args = JSON.parse(args);
      } catch {
        args = { raw: args };
      }
    }

    return {
      id: toolCall?.id || `tool_call_${index + 1}`,
      function: {
        name: toolCall?.function?.name || `tool_${index + 1}`,
        arguments: args || {},
      },
    };
  });
}

function buildOllamaStreamChunk(modelId, translatedChunk, streamState) {
  const choice = translatedChunk.choices?.[0];
  if (!choice) {
    return null;
  }

  const delta = choice.delta || {};
  if (choice.finish_reason) {
    streamState.finishReason = choice.finish_reason;
  }

  const visibleContent = sanitizeVisibleContent(delta.content);
  const hasContent = typeof visibleContent === 'string' && visibleContent.length > 0;
  const hasThinking = typeof delta.reasoning_content === 'string' && delta.reasoning_content.length > 0;
  const toolCalls = mapToolCallsToOllama(delta.tool_calls);
  const hasToolCalls = Array.isArray(toolCalls) && toolCalls.length > 0;

  if (!hasContent && !hasThinking && !hasToolCalls) {
    return null;
  }

  const message = {
    role: delta.role || 'assistant',
    content: hasContent ? visibleContent : '',
  };

  if (hasThinking) {
    message.thinking = delta.reasoning_content;
  }
  if (hasToolCalls) {
    message.tool_calls = toolCalls;
  }

  return {
    model: modelId,
    created_at: new Date().toISOString(),
    message,
    done: false,
  };
}

function buildOllamaFinalChunk(modelId, streamState, startedAt) {
  return {
    model: modelId,
    created_at: new Date().toISOString(),
    message: {
      role: 'assistant',
      content: '',
    },
    done: true,
    done_reason: streamState.finishReason || 'stop',
    total_duration: Number(process.hrtime.bigint() - startedAt),
  };
}

// vLLM rejects an over-budget request with a 400 in one of two shapes:
//   1. "...maximum context length is 262144 tokens. However, you requested 200
//       output tokens and your prompt contains at least 261945 input tokens..."
//      — the real one Copilot hits as a conversation grows. Names the exact
//      input count, so we can clamp output to the remaining budget.
//   2. "max_tokens=300000 cannot be greater than max_model_len=...=262144"
//      — the output request alone exceeds the budget (rare). No input count;
//      input is therefore negligible, so we clamp output to ~the full budget.
// Either way we recover instead of bubbling an opaque error up to Copilot,
// which would otherwise retry the identical over-limit request in a loop.
function isContextOverflowError(bodyText) {
  return /maximum context length/i.test(bodyText || '')
    || /max_tokens=\d+\s*cannot be greater than/i.test(bodyText || '');
}

// Only the shape-1 message carries an input-token count ("... N input tokens").
// Deliberately does NOT fall back to the trailing "value=N" — in shape 2 that
// value is the bad max_tokens, not an input count, and mis-reading it would
// suppress a recoverable retry.
function parseOverflowInputTokens(bodyText) {
  const match = /([0-9]+)\s+input tokens/i.exec(bodyText || '');
  return match ? parseInt(match[1], 10) : NaN;
}

// On a clamped retry we shrink only max_tokens (input is unchanged, so vLLM's
// reported count is exact for the retry). Keep a small margin because vLLM
// reports input as "at least N", and a useful floor so the retry can still say
// something meaningful rather than truncating to nothing.
const OVERFLOW_OUTPUT_MARGIN = 256;
const OVERFLOW_MIN_OUTPUT = 256;

// When even the input alone won't fit, emit a well-formed SSE completion with a
// single assistant message so Copilot renders it as a normal reply (clean
// finish_reason 'stop') — no error, no retry storm. The user compacts and
// continues. This is the proxy's last-resort graceful failure.
function writeOverflowMessageStream(res, modelId, requestId, maxModelLen, diagnostics = null) {
  const text = `⚠️ This conversation has reached the model's context window (${maxModelLen.toLocaleString()} tokens) and can't fit another turn. Please compact or summarize the conversation, then try again.`;
  if (!res.headersSent) {
    res.writeHead(200, {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    });
  }
  const id = `chatcmpl-overflow-${requestId}`;
  const created = Math.floor(Date.now() / 1000);
  const base = { id, object: 'chat.completion.chunk', created, model: modelId };
  res.write(`data: ${JSON.stringify({ ...base, choices: [{ index: 0, delta: { role: 'assistant', content: text }, finish_reason: null }] })}\n\n`);
  res.write(`data: ${JSON.stringify({ ...base, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] })}\n\n`);
  res.write('data: [DONE]\n\n');
  res.end();
  diagnostics?.record('context-overflow-graceful-response', {
    maxModelLen,
    text: DIAGNOSTICS_CAPTURE_FULL ? text : previewText(text, DIAGNOSTICS_PREVIEW_CHARS),
  });
  diagnostics?.end({
    outcome: 'context-overflow-graceful',
    maxModelLen,
  });
  console.warn(`[proxy#${requestId}] context overflow: returned graceful in-chat message (input exceeds ${maxModelLen}-token budget).`);
}

async function handleOpenAIChat(req, res) {
  const requestId = nextRequestId();
  const startedAt = process.hrtime.bigint();
  const diagnostics = createDiagnosticsScope({
    requestId,
    transport: 'openai',
    requestPath: '/v1/chat/completions',
    method: req.method,
    headers: req.headers,
    startedAt,
  });
  registerDiagnosticsLifecycle(req, res, diagnostics, {
    transport: 'openai',
    requestPath: '/v1/chat/completions',
  });
  let rawBodyText = '';
  let body;
  try {
    rawBodyText = await readBody(req);
    body = normalizeOpenAIParams(rawBodyText ? JSON.parse(rawBodyText) : {});
  } catch (error) {
    diagnostics?.record('invalid-json', {
      rawBody: DIAGNOSTICS_CAPTURE_FULL ? rawBodyText : previewText(rawBodyText, DIAGNOSTICS_RAW_PREVIEW_CHARS),
      error: summarizeError(error),
    });
    diagnostics?.end({
      outcome: 'invalid-json',
    });
    sendJson(res, 400, { error: 'Invalid JSON' });
    return;
  }

  if (!body.model) {
    diagnostics?.record('missing-model', {
      rawBody: DIAGNOSTICS_CAPTURE_FULL ? rawBodyText : previewText(rawBodyText, DIAGNOSTICS_RAW_PREVIEW_CHARS),
      requestSummary: summarizeChatRequestBody(body),
    });
    diagnostics?.end({
      outcome: 'missing-model',
    });
    sendJson(res, 400, { error: 'Missing model' });
    return;
  }

  const requestedModel = body.model;
  diagnostics?.record('request-body', {
    rawBody: DIAGNOSTICS_CAPTURE_FULL ? rawBodyText : previewText(rawBodyText, DIAGNOSTICS_RAW_PREVIEW_CHARS),
    parsedSummary: summarizeChatRequestBody(body),
    rawBodyBytes: Buffer.byteLength(rawBodyText || ''),
  });
  let models;
  try {
    models = await fetchVllmModels();
  } catch (error) {
    diagnostics?.record('upstream-model-list-failed', {
      error: summarizeError(error),
      elapsedMs: elapsedMs(startedAt),
    });
    diagnostics?.end({
      outcome: 'upstream-model-list-failed',
    });
    sendJson(res, 502, { error: `Bad Gateway: ${error.message}` });
    return;
  }
  const resolvedModel = resolveRequestedModel(models, requestedModel);
  if (!resolvedModel) {
    diagnostics?.record('model-not-found', {
      requestedModel,
      availableModelCount: Array.isArray(models) ? models.length : 0,
    });
    diagnostics?.end({
      outcome: 'model-not-found',
      requestedModel,
    });
    sendJson(res, 404, {
      error: {
        message: `The model \`${requestedModel}\` does not exist.`,
        type: 'NotFoundError',
        param: 'model',
        code: 404,
      },
    });
    return;
  }

  body.model = resolvedModel.upstreamId;
  const appliedDefaults = applyModelRequestDefaults(body);
  body.stream = true;
  warnIfContextLarge(body.messages, requestId);
  const maxModelLen = resolvedModel.maxModelLen || CONTEXT_LIMIT_TOKENS;
  const bodyBytes = Buffer.byteLength(JSON.stringify(body));
  const normalizedSummary = summarizeChatRequestBody(body);
  diagnostics?.record('request-ready', {
    requestedModel,
    upstreamModel: body.model,
    appliedDefaults,
    maxModelLen,
    bodyBytes,
    normalizedSummary,
  });
  console.log(`[proxy#${requestId}] /v1/chat/completions -> ${JSON.stringify({ requestedModel, upstreamModel: body.model, stream: body.stream, appliedDefaults, bodyBytes, messageCount: Array.isArray(body.messages) ? body.messages.length : 0, maxModelLen, traceFile: diagnostics?.filePath || null })}`);

  await streamOpenAIChat(res, body, requestId, startedAt, maxModelLen, 0, diagnostics);
}

// Streams one upstream chat completion to the client, recovering from
// context-overflow 400s. `attempt` guards against infinite retry: 0 = first
// try, 1 = one clamped-output retry. The same `res` is reused across attempts;
// on the non-200 path we never write response headers, so a retry (or the
// graceful message) can still own the response.
async function streamOpenAIChat(res, body, requestId, startedAt, maxModelLen, attempt, diagnostics = null) {
  try {
    diagnostics?.record('stream-attempt-start', {
      attempt,
      model: body.model,
      bodyBytes: Buffer.byteLength(JSON.stringify(body)),
      maxModelLen,
      maxTokens: body.max_tokens,
    });
    await startUpstreamChat(body, (upstreamRes) => {
      const statusCode = upstreamRes.statusCode || 500;
      console.log(`[proxy#${requestId}] upstream responded status=${statusCode} after ${elapsedMs(startedAt)}ms${attempt > 0 ? ` (retry ${attempt})` : ''}`);
      diagnostics?.record('upstream-status', {
        attempt,
        statusCode,
        elapsedMs: elapsedMs(startedAt),
      });

      if (statusCode !== 200) {
        const chunks = [];
        upstreamRes.on('data', (chunk) => chunks.push(chunk));
        upstreamRes.on('end', () => {
          const bodyText = Buffer.concat(chunks).toString('utf8');
          diagnostics?.record('upstream-non-200', {
            attempt,
            statusCode,
            bodyBytes: Buffer.byteLength(bodyText),
            body: DIAGNOSTICS_CAPTURE_FULL ? bodyText : previewText(bodyText, DIAGNOSTICS_RAW_PREVIEW_CHARS),
            isContextOverflow: statusCode === 400 && isContextOverflowError(bodyText),
            inputTokens: parseOverflowInputTokens(bodyText),
          });
          // vLLM's error body usually names the bad parameter or condition.
          // Always log it so a failure isn't reduced to a bare status code.
          console.error(`[proxy#${requestId}] upstream returned non-200 (status=${statusCode}); body: ${bodyText.slice(0, 4000)}`);

          if (statusCode === 400 && isContextOverflowError(bodyText)) {
            const inputTokens = parseOverflowInputTokens(bodyText);
            // Shape 1: clamp to the budget left after the (exact) input count.
            // Shape 2: no input count — input is negligible, so clamp to ~full
            // budget; if input wasn't actually small, the retry surfaces shape 1
            // and gets handled on that pass instead.
            const clamped = Number.isFinite(inputTokens)
              ? maxModelLen - inputTokens - OVERFLOW_OUTPUT_MARGIN
              : maxModelLen - OVERFLOW_OUTPUT_MARGIN;
            if (attempt === 0 && clamped >= OVERFLOW_MIN_OUTPUT) {
              // The requested output alone pushed us over. Shrink it to the
              // remaining budget and retry once — input is unchanged.
              console.warn(`[proxy#${requestId}] context overflow (input≈${inputTokens}); clamping max_tokens to ${clamped} and retrying.`);
              diagnostics?.record('context-overflow-retry', {
                attempt,
                inputTokens,
                clampedMaxTokens: clamped,
              });
              streamOpenAIChat(res, { ...body, max_tokens: clamped }, requestId, startedAt, maxModelLen, attempt + 1, diagnostics)
                .catch((err) => {
                  console.error(`[proxy#${requestId}] clamped retry failed: ${err.message}`);
                  diagnostics?.record('context-overflow-retry-failed', {
                    attempt,
                    error: summarizeError(err),
                  });
                  diagnostics?.end({
                    outcome: 'context-overflow-retry-failed',
                    attempt,
                  });
                  if (!res.headersSent) sendJson(res, 502, { error: `Bad Gateway: ${err.message}` });
                  else try { res.end(); } catch {}
                });
              return;
            }
            // Input alone won't fit (or the clamped retry still overflowed):
            // give Copilot a clean message instead of an error to retry-loop on.
            writeOverflowMessageStream(res, body.model, requestId, maxModelLen, diagnostics);
            return;
          }

          let payload;
          try {
            payload = JSON.parse(bodyText);
          } catch {
            payload = { error: bodyText || 'Upstream error' };
          }
          diagnostics?.record('upstream-non-200-response-sent', {
            attempt,
            statusCode,
            payloadSummary: summarizeOpenAIChunk(payload),
          });
          diagnostics?.end({
            outcome: 'upstream-non-200',
            statusCode,
            attempt,
          });
          if (!res.headersSent) sendJson(res, statusCode, payload);
          else try { res.end(); } catch {}
        });
        return;
      }

      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
        'X-Accel-Buffering': 'no',
      });

      const thinkState = createThinkState();
      // Copilot only treats a stream as successful if some choice finishes with
      // one of these reasons (see extension.js's z6e/"Response contained no
      // choices" path) — anything else, including an empty/unrecognized
      // finish_reason, surfaces to Nathan as that opaque error. Track what
      // vLLM actually sends so a recurrence is diagnosable from proxy logs
      // instead of guesswork.
      const COPILOT_SUCCESS_FINISH_REASONS = new Set(['stop', 'client-trimmed', 'function_call', 'tool_calls']);
      const finishReasonsSeen = new Set();
      let sawChoice = false;
      // vLLM ends the stream with its own `data: [DONE]`; forward exactly one.
      // Emitting a second on 'end' (as a prior version did) is malformed SSE.
      let sawDone = false;
      const streamStats = {
        dataLines: 0,
        doneLines: 0,
        translatedChunks: 0,
        malformedChunks: 0,
      };
      const parser = createLineParser((line) => {
        if (!line.startsWith('data: ')) {
          return;
        }

        const data = line.slice(6);
        streamStats.dataLines += 1;
        if (data === '[DONE]') {
          sawDone = true;
          streamStats.doneLines += 1;
          diagnostics?.record('upstream-done', {
            attempt,
            elapsedMs: elapsedMs(startedAt),
          });
          res.write('data: [DONE]\n\n');
          return;
        }

        try {
          const translated = translateOpenAIChunk(data, thinkState, diagnostics);
          const choice = translated?.choices?.[0];
          if (choice) {
            sawChoice = true;
            if (choice.finish_reason) {
              finishReasonsSeen.add(choice.finish_reason);
            }
          }
          streamStats.translatedChunks += 1;
          res.write(`data: ${JSON.stringify(translated)}\n\n`);
        } catch (error) {
          streamStats.malformedChunks += 1;
          diagnostics?.record('openai-chunk-translate-error', {
            attempt,
            rawBytes: Buffer.byteLength(data),
            rawData: DIAGNOSTICS_CAPTURE_FULL ? data : previewText(data, DIAGNOSTICS_RAW_PREVIEW_CHARS),
            error: summarizeError(error),
          });
          // translateOpenAIChunk only throws on JSON.parse(data) — meaning `data`
          // itself is malformed. Forwarding it would just relocate the parse
          // failure to VS Code's client-side parser, producing the same
          // "request error" symptom. Drop the chunk and keep the stream alive;
          // SSE chunks are independent, so one bad chunk is recoverable.
          console.error(`[proxy] openai translate error, dropping malformed chunk: ${error.message}`);
        }
      });

      upstreamRes.on('data', (chunk) => parser.push(chunk));
      upstreamRes.on('end', () => {
        parser.flush();
        // Close with [DONE] only if vLLM didn't already send one.
        if (!sawDone) { try { res.write('data: [DONE]\n\n'); } catch {} }
        res.end();
        const recognized = [...finishReasonsSeen].some((reason) => COPILOT_SUCCESS_FINISH_REASONS.has(reason));
        diagnostics?.record('stream-ended', {
          attempt,
          sawChoice,
          sawDone,
          recognized,
          finishReasonsSeen: [...finishReasonsSeen],
          streamStats,
          elapsedMs: elapsedMs(startedAt),
        });
        diagnostics?.end({
          outcome: recognized && sawChoice ? 'complete' : 'complete-unrecognized',
          attempt,
          sawChoice,
          recognized,
        });
        if (!sawChoice || !recognized) {
          console.warn(`[proxy#${requestId}] stream ended without a Copilot-recognized finish_reason — this is what produces "Response contained no choices" client-side; sawChoice=${sawChoice}, finishReasonsSeen=${JSON.stringify([...finishReasonsSeen])}`);
        }
        console.log(`[proxy#${requestId}] stream completed normally after ${elapsedMs(startedAt)}ms`);
      });
      upstreamRes.on('error', (error) => {
        console.error(`[proxy#${requestId}] upstream stream error after ${elapsedMs(startedAt)}ms: ${error.message} (code=${error.code || 'n/a'})`);
        diagnostics?.record('upstream-stream-error', {
          attempt,
          error: summarizeError(error),
          elapsedMs: elapsedMs(startedAt),
        });
        diagnostics?.end({
          outcome: 'upstream-stream-error',
          attempt,
        });
        // Try to close cleanly so VS Code doesn't hang
        if (!sawDone) { try { res.write('data: [DONE]\n\n'); } catch {} }
        res.end();
      });
    });
  } catch (error) {
    // Previously silent — this is where connection-level failures land
    // (ECONNREFUSED, ETIMEDOUT, socket hang up, DNS errors, etc.). If the
    // proxy can't even reach vLLM, this is the only place that's visible.
    console.error(`[proxy#${requestId}] upstream request failed after ${elapsedMs(startedAt)}ms: ${error.message} (code=${error.code || 'n/a'})`);
    diagnostics?.record('upstream-request-failed', {
      attempt,
      error: summarizeError(error),
      elapsedMs: elapsedMs(startedAt),
    });
    diagnostics?.end({
      outcome: 'upstream-request-failed',
      attempt,
    });
    if (!res.headersSent) sendJson(res, 502, { error: `Bad Gateway: ${error.message}` });
    else try { res.end(); } catch {}
  }
}

async function handleOllamaTags(res) {
  const models = await fetchVllmModels();
  sendJson(res, 200, { models: models.map(toOllamaModel) });
}

async function handleOllamaShow(req, res) {
  let body;
  try {
    body = await readJsonBody(req);
  } catch {
    sendJson(res, 400, { error: 'Invalid JSON' });
    return;
  }

  const requestedModelId = body.name || body.model;
  if (!requestedModelId) {
    sendJson(res, 400, { error: 'Missing model name' });
    return;
  }

  const models = await fetchVllmModels();
  const found = resolveRequestedModel(models, requestedModelId);
  if (!found) {
    sendJson(res, 404, { error: `model '${requestedModelId}' not found` });
    return;
  }

  sendJson(res, 200, buildOllamaShowPayload(found));
}

async function handleOllamaChat(req, res) {
  const requestId = nextRequestId();
  const startedAt = process.hrtime.bigint();
  const diagnostics = createDiagnosticsScope({
    requestId,
    transport: 'ollama',
    requestPath: '/api/chat',
    method: req.method,
    headers: req.headers,
    startedAt,
  });
  registerDiagnosticsLifecycle(req, res, diagnostics, {
    transport: 'ollama',
    requestPath: '/api/chat',
  });
  let rawBodyText = '';
  let body;
  try {
    rawBodyText = await readBody(req);
    body = rawBodyText ? JSON.parse(rawBodyText) : {};
  } catch (error) {
    diagnostics?.record('invalid-json', {
      rawBody: DIAGNOSTICS_CAPTURE_FULL ? rawBodyText : previewText(rawBodyText, DIAGNOSTICS_RAW_PREVIEW_CHARS),
      error: summarizeError(error),
    });
    diagnostics?.end({
      outcome: 'invalid-json',
    });
    sendJson(res, 400, { error: 'Invalid JSON' });
    return;
  }

  diagnostics?.record('request-body', {
    rawBody: DIAGNOSTICS_CAPTURE_FULL ? rawBodyText : previewText(rawBodyText, DIAGNOSTICS_RAW_PREVIEW_CHARS),
    parsedSummary: summarizeChatRequestBody(body),
    rawBodyBytes: Buffer.byteLength(rawBodyText || ''),
  });

  const mapped = mapOllamaRequest(body);
  if (!mapped.model) {
    diagnostics?.record('missing-model', {
      requestSummary: summarizeChatRequestBody(body),
      mappedSummary: summarizeChatRequestBody(mapped),
    });
    diagnostics?.end({
      outcome: 'missing-model',
    });
    sendJson(res, 400, { error: 'Missing model' });
    return;
  }

  warnIfContextLarge(mapped.messages, requestId);

  let models;
  try {
    models = await fetchVllmModels();
  } catch (error) {
    diagnostics?.record('upstream-model-list-failed', {
      error: summarizeError(error),
      elapsedMs: elapsedMs(startedAt),
    });
    diagnostics?.end({
      outcome: 'upstream-model-list-failed',
    });
    sendJson(res, 502, { error: `Bad Gateway: ${error.message}` });
    return;
  }
  const resolvedModel = resolveRequestedModel(models, mapped.model);
  if (!resolvedModel) {
    diagnostics?.record('model-not-found', {
      requestedModel: mapped.model,
      availableModelCount: Array.isArray(models) ? models.length : 0,
    });
    diagnostics?.end({
      outcome: 'model-not-found',
      requestedModel: mapped.model,
    });
    sendJson(res, 404, { error: `model '${mapped.model}' not found` });
    return;
  }

  const displayModel = resolvedModel.displayName;
  mapped.model = resolvedModel.upstreamId;
  const appliedDefaults = applyModelRequestDefaults(mapped);

  const bodyBytes = Buffer.byteLength(JSON.stringify(mapped));
  diagnostics?.record('request-ready', {
    requestedModel: body.model || body.name,
    upstreamModel: mapped.model,
    appliedDefaults,
    bodyBytes,
    normalizedSummary: summarizeChatRequestBody(mapped),
  });
  console.log(`[proxy#${requestId}] /api/chat -> ${JSON.stringify({ requestedModel: body.model || body.name, upstreamModel: mapped.model, stream: mapped.stream, appliedDefaults, bodyBytes, messageCount: Array.isArray(mapped.messages) ? mapped.messages.length : 0, traceFile: diagnostics?.filePath || null })}`);

  if (mapped.stream === false) {
    try {
      const response = await requestUpstream('POST', '/v1/chat/completions', JSON.stringify({ ...mapped, stream: false }), {
        'Content-Type': 'application/json',
      });

      console.log(`[proxy#${requestId}] upstream responded status=${response.statusCode} after ${elapsedMs(startedAt)}ms (non-streaming)`);
      diagnostics?.record('upstream-non-streaming-response', {
        statusCode: response.statusCode,
        elapsedMs: elapsedMs(startedAt),
        bodyBytes: Buffer.byteLength(response.body || ''),
        body: DIAGNOSTICS_CAPTURE_FULL ? response.body : previewText(response.body, DIAGNOSTICS_RAW_PREVIEW_CHARS),
      });

      let payload;
      try {
        payload = JSON.parse(response.body);
      } catch (error) {
        console.error(`[proxy#${requestId}] invalid upstream response body: ${response.body.slice(0, 4000)}`);
        diagnostics?.record('invalid-upstream-response', {
          statusCode: response.statusCode,
          error: summarizeError(error),
          body: DIAGNOSTICS_CAPTURE_FULL ? response.body : previewText(response.body, DIAGNOSTICS_RAW_PREVIEW_CHARS),
        });
        diagnostics?.end({
          outcome: 'invalid-upstream-response',
          statusCode: response.statusCode,
        });
        sendJson(res, 502, { error: `Invalid upstream response: ${error.message}` });
        return;
      }

      if (response.statusCode !== 200) {
        console.error(`[proxy#${requestId}] upstream returned non-200 (status=${response.statusCode}); body: ${response.body.slice(0, 4000)}`);
        diagnostics?.record('upstream-non-200', {
          statusCode: response.statusCode,
          payloadSummary: summarizeOllamaChunk(payload),
        });
        diagnostics?.end({
          outcome: 'upstream-non-200',
          statusCode: response.statusCode,
        });
        sendJson(res, response.statusCode, payload);
        return;
      }

      const choice = payload?.choices?.[0] || {};
      const message = choice.message || {};
      const existingReasoning = [message.reasoning_content, message.reasoning]
        .filter((value) => typeof value === 'string' && value.length > 0)
        .join('');
      const extracted = extractVisibleAndThinking(message.content || '', existingReasoning);
      const upstreamToolCalls = [
        ...normalizeOpenAIToolCalls(message.tool_calls),
        ...normalizeOpenAIToolCalls(message.function_call),
      ];
      const responseToolCalls = [...upstreamToolCalls, ...extracted.toolCalls];
      const responseMessage = {
        role: message.role || 'assistant',
        content: extracted.content || '',
      };
      if (extracted.reasoning) {
        responseMessage.thinking = extracted.reasoning;
      }
      if (responseToolCalls.length > 0) {
        responseMessage.tool_calls = responseToolCalls;
      }
      const responseHasOutput = Boolean(
        (typeof responseMessage.content === 'string' && responseMessage.content.length > 0)
        || (typeof responseMessage.thinking === 'string' && responseMessage.thinking.length > 0)
        || responseToolCalls.length > 0,
      );
      const finalPayload = {
        model: displayModel,
        created_at: typeof payload.created === 'number' ? new Date(payload.created * 1000).toISOString() : new Date().toISOString(),
        message: responseMessage,
        done: true,
        done_reason: normalizeAssistantFinishReason(choice.finish_reason, responseHasOutput, responseToolCalls.length > 0) || 'stop',
        prompt_eval_count: payload?.usage?.prompt_tokens,
        eval_count: payload?.usage?.completion_tokens,
      };
      diagnostics?.record('response-sent', {
        payloadSummary: summarizeOllamaChunk(finalPayload),
      });
      diagnostics?.end({
        outcome: 'complete-non-streaming',
        doneReason: finalPayload.done_reason,
      });
      sendJson(res, 200, finalPayload);
      return;
    } catch (error) {
      diagnostics?.record('upstream-request-failed', {
        error: summarizeError(error),
        elapsedMs: elapsedMs(startedAt),
      });
      diagnostics?.end({
        outcome: 'upstream-request-failed',
      });
      sendJson(res, 502, { error: `Bad Gateway: ${error.message}` });
      return;
    }
  }

  try {
    diagnostics?.record('stream-attempt-start', {
      model: mapped.model,
      bodyBytes,
      stream: true,
    });

    await startUpstreamChat({ ...mapped, stream: true }, (upstreamRes) => {
      const statusCode = upstreamRes.statusCode || 500;
      console.log(`[proxy#${requestId}] upstream responded status=${statusCode} after ${elapsedMs(startedAt)}ms`);
      diagnostics?.record('upstream-status', {
        statusCode,
        elapsedMs: elapsedMs(startedAt),
      });

      if (statusCode !== 200) {
        const chunks = [];
        upstreamRes.on('data', (chunk) => chunks.push(chunk));
        upstreamRes.on('end', () => {
          let payload;
          const bodyText = Buffer.concat(chunks).toString('utf8');
          console.error(`[proxy#${requestId}] upstream returned non-200 (status=${statusCode}); body: ${bodyText.slice(0, 4000)}`);
          diagnostics?.record('upstream-non-200', {
            statusCode,
            bodyBytes: Buffer.byteLength(bodyText),
            body: DIAGNOSTICS_CAPTURE_FULL ? bodyText : previewText(bodyText, DIAGNOSTICS_RAW_PREVIEW_CHARS),
            isContextOverflow: statusCode === 400 && isContextOverflowError(bodyText),
            inputTokens: parseOverflowInputTokens(bodyText),
          });
          try {
            payload = JSON.parse(bodyText);
          } catch {
            payload = { error: bodyText || 'Upstream error' };
          }
          diagnostics?.end({
            outcome: 'upstream-non-200',
            statusCode,
          });
          sendJson(res, statusCode, payload);
        });
        return;
      }

      res.writeHead(200, {
        'Content-Type': 'application/x-ndjson; charset=utf-8',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
        'X-Accel-Buffering': 'no',
      });

      const thinkState = createThinkState();
      const streamState = { finishReason: 'stop' };
      // Separate from the outer `startedAt` (full request lifecycle) — this
      // one feeds `total_duration` in the Ollama final chunk, which is
      // conventionally generation time from the moment streaming began.
      const streamStartedAt = process.hrtime.bigint();
      // Ollama's protocol ends with a single `done:true` chunk; emit exactly
      // one (on [DONE] OR on stream end), never both.
      let sentFinal = false;
      let sawUpstreamDone = false;
      const streamStats = {
        dataLines: 0,
        doneLines: 0,
        translatedChunks: 0,
        emittedChunks: 0,
        malformedChunks: 0,
      };
      const writeFinalChunk = () => {
        if (sentFinal) return;
        sentFinal = true;
        const finalChunk = buildOllamaFinalChunk(displayModel, streamState, streamStartedAt);
        diagnostics?.record('ollama-final-chunk', {
          chunk: DIAGNOSTICS_CAPTURE_FULL ? finalChunk : summarizeOllamaChunk(finalChunk),
        });
        try {
          res.write(`${JSON.stringify(finalChunk)}\n`);
        } catch {}
      };
      const parser = createLineParser((line) => {
        if (!line.startsWith('data: ')) {
          return;
        }

        const data = line.slice(6);
        streamStats.dataLines += 1;
        if (data === '[DONE]') {
          sawUpstreamDone = true;
          streamStats.doneLines += 1;
          writeFinalChunk();
          return;
        }

        try {
          const translated = translateOpenAIChunk(data, thinkState, diagnostics);
          streamStats.translatedChunks += 1;
          const ollamaChunk = buildOllamaStreamChunk(displayModel, translated, streamState);
          if (ollamaChunk) {
            streamStats.emittedChunks += 1;
            diagnostics?.record('ollama-stream-chunk', {
              chunk: DIAGNOSTICS_CAPTURE_FULL ? ollamaChunk : summarizeOllamaChunk(ollamaChunk),
            });
            res.write(`${JSON.stringify(ollamaChunk)}\n`);
          }
        } catch (error) {
          streamStats.malformedChunks += 1;
          diagnostics?.record('ollama-chunk-translate-error', {
            rawBytes: Buffer.byteLength(data),
            rawData: DIAGNOSTICS_CAPTURE_FULL ? data : previewText(data, DIAGNOSTICS_RAW_PREVIEW_CHARS),
            error: summarizeError(error),
          });
          console.error(`[proxy#${requestId}] ollama translate error, dropping malformed chunk: ${error.message}`);
        }
      });

      upstreamRes.on('data', (chunk) => parser.push(chunk));
      upstreamRes.on('end', () => {
        parser.flush();
        // Ensure clean close with final chunk (no-op if [DONE] already sent it)
        writeFinalChunk();
        res.end();
        diagnostics?.record('stream-ended', {
          sawDone: sawUpstreamDone,
          finalChunkSent: sentFinal,
          streamStats,
          elapsedMs: elapsedMs(startedAt),
        });
        diagnostics?.end({
          outcome: 'complete',
        });
        console.log(`[proxy#${requestId}] stream completed normally after ${elapsedMs(startedAt)}ms`);
      });
      upstreamRes.on('error', (error) => {
        console.error(`[proxy#${requestId}] upstream stream error after ${elapsedMs(startedAt)}ms: ${error.message} (code=${error.code || 'n/a'})`);
        diagnostics?.record('upstream-stream-error', {
          error: summarizeError(error),
          elapsedMs: elapsedMs(startedAt),
        });
        diagnostics?.end({
          outcome: 'upstream-stream-error',
        });
        // Ensure clean close even on upstream error (idempotent)
        writeFinalChunk();
        res.end();
      });
    });
  } catch (error) {
    console.error(`[proxy#${requestId}] upstream request failed after ${elapsedMs(startedAt)}ms: ${error.message} (code=${error.code || 'n/a'})`);
    diagnostics?.record('upstream-request-failed', {
      error: summarizeError(error),
      elapsedMs: elapsedMs(startedAt),
    });
    diagnostics?.end({
      outcome: 'upstream-request-failed',
    });
    sendJson(res, 502, { error: `Bad Gateway: ${error.message}` });
  }
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://localhost:${PORT}`);

  try {
    logIncomingRequest(req);

    if (req.method === 'GET' && url.pathname === '/') {
      sendJson(res, 200, {
        ok: true,
        proxy: 'vllm-proxy',
        version: PROXY_VERSION,
        startedAt: PROXY_STARTED_AT,
        upstream: VLLM_URL,
        diagnostics: {
          requested: DIAGNOSTICS_ENABLED,
          active: diagnosticsAvailable,
          mode: diagnosticsAvailable ? DIAGNOSTICS_MODE : 'off',
          dir: diagnosticsAvailable ? DIAGNOSTICS_DIR : null,
          sessionPath: diagnosticsSession?.sessionPath || null,
        },
        endpoints: ['/api/version', '/api/tags', '/api/show', '/api/chat', '/v1/models', '/v1/chat/completions'],
      });
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/version') {
      sendJson(res, 200, { version: OLLAMA_VERSION });
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/tags') {
      await handleOllamaTags(res);
      return;
    }

    if (req.method === 'POST' && url.pathname === '/api/show') {
      await handleOllamaShow(req, res);
      return;
    }

    if (req.method === 'POST' && url.pathname === '/api/chat') {
      await handleOllamaChat(req, res);
      return;
    }

    if (req.method === 'GET' && url.pathname === '/v1/models') {
      const response = await requestUpstream('GET', '/v1/models');
      res.writeHead(response.statusCode, {
        'Content-Type': response.headers['content-type'] || 'application/json',
      });
      res.end(response.body);
      return;
    }

    if (req.method === 'POST' && url.pathname === '/v1/chat/completions') {
      await handleOpenAIChat(req, res);
      return;
    }

    sendText(res, 404, 'Not found');
  } catch (error) {
    console.error(`[proxy] request failed: ${error.message}`);
    sendJson(res, 500, { error: error.message });
  }
});

server.on('error', (error) => {
  console.error(`[proxy] startup failed: ${error.message}`);
  process.exit(1);
});

async function startServer() {
  await ensurePortAvailable(PORT);
  server.listen(PORT, () => {
    console.log(`vLLM proxy v${PROXY_VERSION} listening on port ${PORT}`);
    console.log(`Forwarding to ${VLLM_URL}`);
    console.log(`Ollama-compatible endpoint: http://localhost:${PORT}/api`);
    console.log(`OpenAI-compatible endpoint: http://localhost:${PORT}/v1`);
    if (DIAGNOSTICS_ENABLED) {
      if (diagnosticsAvailable && diagnosticsSession?.sessionPath) {
        console.log(`Diagnostics: ${DIAGNOSTICS_MODE} -> ${DIAGNOSTICS_DIR} (session ${diagnosticsSession.sessionPath})`);
      } else {
        console.log(`Diagnostics: requested ${DIAGNOSTICS_MODE} but unavailable; traces disabled`);
      }
    } else {
      console.log('Diagnostics: off');
    }
  });
}

startServer().catch((error) => {
  console.error(`[proxy] startup failed: ${error.message}`);
  process.exit(1);
});

process.on('SIGINT', () => {
  console.log('\nShutting down proxy...');
  server.close(() => process.exit(0));
});

process.on('SIGTERM', () => {
  server.close(() => process.exit(0));
});
