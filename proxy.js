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
const { URL } = require('url');
const { createHash } = require('crypto');
const { execFile } = require('child_process');

function getArgValue(flag) {
  const index = process.argv.indexOf(flag);
  return index >= 0 && index + 1 < process.argv.length ? process.argv[index + 1] : undefined;
}

const PORT = parseInt(getArgValue('--port') || '30002', 10);
const VLLM_URL = getArgValue('--vllm-url') || 'http://localhost:30001';
const OLLAMA_VERSION = getArgValue('--ollama-version') || '0.18.2';
const PROXY_STARTED_AT = new Date().toISOString();
const THINK_OPEN = '<think>';
const THINK_CLOSE = '</think>';
const MODEL_REQUEST_DEFAULTS = [
  {
    pattern: /qwopus/i,
    id: 'disable_qwopus_thinking',
    chatTemplateKwargs: { enable_thinking: false },
    minMaxTokens: 1024,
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
    }, (response) => {
      onResponse(response);
      resolve();
    });

    request.on('error', reject);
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

function createThinkState() {
  return { state: 0, buffer: '' };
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
  const visible = sanitizeVisibleContent(processed.content || '');
  const reasoning = `${existingReasoning}${processed.reasoning || ''}`;

  return {
    content: visible,
    reasoning,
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

function translateOpenAIChunk(data, thinkState) {
  const chunk = JSON.parse(data);
  const choice = chunk.choices?.[0];
  if (!choice) {
    return chunk;
  }

  const delta = choice.delta || {};
  const reasoningParts = [];

  if (typeof delta.reasoning === 'string' && delta.reasoning.length > 0) {
    reasoningParts.push(delta.reasoning);
  }

  if (typeof delta.reasoning_content === 'string' && delta.reasoning_content.length > 0) {
    reasoningParts.push(delta.reasoning_content);
  }

  if (typeof delta.content === 'string' && delta.content.length > 0) {
    const processed = processContentChunk(delta.content, thinkState);
    if (processed.reasoning) {
      reasoningParts.push(processed.reasoning);
    }
    delta.content = sanitizeVisibleContent(processed.content);
  }

  if (typeof delta.content === 'string' && delta.content.length > 0 && !delta.role) {
    delta.role = 'assistant';
  }

  if (reasoningParts.length > 0) {
    addReasoningAliases(delta, reasoningParts.join(''));
  }

  choice.delta = delta;
  chunk.choices[0] = choice;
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

  if (body.thinking_token_budget !== undefined) {
    return null;
  }

  const existingKwargs = body.chat_template_kwargs;
  if (existingKwargs && typeof existingKwargs === 'object' && !Array.isArray(existingKwargs) && existingKwargs.enable_thinking !== undefined) {
    return null;
  }

  const safeKwargs = existingKwargs && typeof existingKwargs === 'object' && !Array.isArray(existingKwargs)
    ? existingKwargs
    : {};

  body.chat_template_kwargs = {
    ...safeKwargs,
    ...matchedDefaults.chatTemplateKwargs,
  };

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

async function handleOpenAIChat(req, res) {
  let body;
  try {
    body = normalizeOpenAIParams(await readJsonBody(req));
  } catch {
    sendJson(res, 400, { error: 'Invalid JSON' });
    return;
  }

  if (!body.model) {
    sendJson(res, 400, { error: 'Missing model' });
    return;
  }

  const requestedModel = body.model;
  const models = await fetchVllmModels();
  const resolvedModel = resolveRequestedModel(models, requestedModel);
  if (!resolvedModel) {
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
  console.log(`[proxy] /v1/chat/completions ${JSON.stringify({ requestedModel, upstreamModel: body.model, stream: body.stream, appliedDefaults })}`);

  try {
    await startUpstreamChat(body, (upstreamRes) => {
      if ((upstreamRes.statusCode || 500) !== 200) {
        const chunks = [];
        upstreamRes.on('data', (chunk) => chunks.push(chunk));
        upstreamRes.on('end', () => {
          let payload;
          const bodyText = Buffer.concat(chunks).toString('utf8');
          try {
            payload = JSON.parse(bodyText);
          } catch {
            payload = { error: bodyText || 'Upstream error' };
          }
          sendJson(res, upstreamRes.statusCode || 500, payload);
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
      const parser = createLineParser((line) => {
        if (!line.startsWith('data: ')) {
          return;
        }

        const data = line.slice(6);
        if (data === '[DONE]') {
          res.write('data: [DONE]\n\n');
          return;
        }

        try {
          const translated = translateOpenAIChunk(data, thinkState);
          res.write(`data: ${JSON.stringify(translated)}\n\n`);
        } catch (error) {
          console.log(`[proxy] openai translate error: ${error.message}`);
        }
      });

      upstreamRes.on('data', (chunk) => parser.push(chunk));
      upstreamRes.on('end', () => {
        parser.flush();
        res.end();
      });
      upstreamRes.on('error', (error) => {
        console.error(`[proxy] upstream stream error: ${error.message}`);
        res.end();
      });
    });
  } catch (error) {
    sendJson(res, 502, { error: `Bad Gateway: ${error.message}` });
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
  let body;
  try {
    body = await readJsonBody(req);
  } catch {
    sendJson(res, 400, { error: 'Invalid JSON' });
    return;
  }

  const mapped = mapOllamaRequest(body);
  if (!mapped.model) {
    sendJson(res, 400, { error: 'Missing model' });
    return;
  }

  const models = await fetchVllmModels();
  const resolvedModel = resolveRequestedModel(models, mapped.model);
  if (!resolvedModel) {
    sendJson(res, 404, { error: `model '${mapped.model}' not found` });
    return;
  }

  const displayModel = resolvedModel.displayName;
  mapped.model = resolvedModel.upstreamId;
  const appliedDefaults = applyModelRequestDefaults(mapped);

  console.log(`[proxy] /api/chat ${JSON.stringify({ requestedModel: body.model || body.name, upstreamModel: mapped.model, stream: mapped.stream, appliedDefaults })}`);

  if (mapped.stream === false) {
    try {
      const response = await requestUpstream('POST', '/v1/chat/completions', JSON.stringify({ ...mapped, stream: false }), {
        'Content-Type': 'application/json',
      });

      let payload;
      try {
        payload = JSON.parse(response.body);
      } catch (error) {
        sendJson(res, 502, { error: `Invalid upstream response: ${error.message}` });
        return;
      }

      if (response.statusCode !== 200) {
        sendJson(res, response.statusCode, payload);
        return;
      }

      const choice = payload?.choices?.[0] || {};
      const message = choice.message || {};
        const extracted = extractVisibleAndThinking(message.content || '', message.reasoning_content || '');
        const upstreamReasoning = [message.reasoning_content, message.reasoning]
          .filter((value) => typeof value === 'string' && value.length > 0)
          .join('');
      const responseMessage = {
        role: message.role || 'assistant',
        content: extracted.content || '',
          ...(upstreamReasoning ? { thinking: upstreamReasoning } : {}),
      };
      if (extracted.reasoning) {
        responseMessage.thinking = extracted.reasoning;
      }
      sendJson(res, 200, {
        model: displayModel,
        created_at: typeof payload.created === 'number' ? new Date(payload.created * 1000).toISOString() : new Date().toISOString(),
        message: responseMessage,
        done: true,
        done_reason: choice.finish_reason || 'stop',
        prompt_eval_count: payload?.usage?.prompt_tokens,
        eval_count: payload?.usage?.completion_tokens,
      });
      return;
    } catch (error) {
      sendJson(res, 502, { error: `Bad Gateway: ${error.message}` });
      return;
    }
  }

  try {
    await startUpstreamChat({ ...mapped, stream: true }, (upstreamRes) => {
      if ((upstreamRes.statusCode || 500) !== 200) {
        const chunks = [];
        upstreamRes.on('data', (chunk) => chunks.push(chunk));
        upstreamRes.on('end', () => {
          let payload;
          const bodyText = Buffer.concat(chunks).toString('utf8');
          try {
            payload = JSON.parse(bodyText);
          } catch {
            payload = { error: bodyText || 'Upstream error' };
          }
          sendJson(res, upstreamRes.statusCode || 500, payload);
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
      const startedAt = process.hrtime.bigint();
      const parser = createLineParser((line) => {
        if (!line.startsWith('data: ')) {
          return;
        }

        const data = line.slice(6);
        if (data === '[DONE]') {
          res.write(`${JSON.stringify(buildOllamaFinalChunk(displayModel, streamState, startedAt))}\n`);
          return;
        }

        try {
          const translated = translateOpenAIChunk(data, thinkState);
          const ollamaChunk = buildOllamaStreamChunk(displayModel, translated, streamState);
          if (ollamaChunk) {
            res.write(`${JSON.stringify(ollamaChunk)}\n`);
          }
        } catch (error) {
          console.log(`[proxy] ollama translate error: ${error.message}`);
        }
      });

      upstreamRes.on('data', (chunk) => parser.push(chunk));
      upstreamRes.on('end', () => {
        parser.flush();
        res.end();
      });
      upstreamRes.on('error', (error) => {
        console.error(`[proxy] upstream stream error: ${error.message}`);
        res.end();
      });
    });
  } catch (error) {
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
        upstream: VLLM_URL,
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
    console.log(`vLLM proxy listening on port ${PORT}`);
    console.log(`Forwarding to ${VLLM_URL}`);
    console.log(`Ollama-compatible endpoint: http://localhost:${PORT}/api`);
    console.log(`OpenAI-compatible endpoint: http://localhost:${PORT}/v1`);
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
