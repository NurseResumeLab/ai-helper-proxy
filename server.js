// server.js
import 'dotenv/config';
import express from 'express';
import fetch from 'node-fetch';
import Bottleneck from 'bottleneck';

const app = express();
app.use(express.json({ limit: '2mb' }));

// Model + your account limits (we'll set the real numbers in Render env vars)
const MODEL = process.env.OPENAI_MODEL || 'gpt-4o-mini';
const ORG_RPM = Number(process.env.OPENAI_RPM || 300);     // requests per minute
const ORG_TPM = Number(process.env.OPENAI_TPM || 100000);  // tokens per minute

// Support one or more keys, comma-separated
let KEY_POOL = (process.env.OPENAI_KEYS || '')
  .split(',')
  .map(s => s.trim())
  .filter(Boolean);
if (KEY_POOL.length === 0) {
  console.error('No OPENAI_KEYS provided.');
  process.exit(1);
}

// Rough token estimator (good enough to pace requests)
function estimateTokensFromText(txt = '') {
  const chars = typeof txt === 'string' ? txt.length : JSON.stringify(txt).length;
  return Math.max(1, Math.ceil(chars / 4));
}
function estimateTokensFromMessages(messages = []) {
  let sum = 0;
  for (const m of messages || []) {
    if (typeof m?.content === 'string') sum += estimateTokensFromText(m.content);
    else sum += estimateTokensFromText(JSON.stringify(m?.content));
    sum += 6; // small overhead per message
  }
  sum += 128; // room for model's reply
  return sum;
}

// Space out requests (RPM) + budget tokens (TPM)
const rpmMinTime = Math.ceil(60000 / Math.max(1, ORG_RPM));
const tpmLimiter = new Bottleneck({
  reservoir: ORG_TPM,
  reservoirRefreshAmount: ORG_TPM,
  reservoirRefreshInterval: 60_000,
  maxConcurrent: 1,    // serialize = safest
  minTime: rpmMinTime, // add spacing
});

// Key rotation on 429 (cool one key, try another)
const keyState = KEY_POOL.map(k => ({ key: k, coolingUntil: 0 }));
function getAvailableKey() {
  const now = Date.now();
  const ready = keyState.filter(k => k.coolingUntil <= now);
  if (ready.length) return ready[0].key;
  keyState.sort((a,b)=>a.coolingUntil-b.coolingUntil);
  return keyState[0].key;
}
function coolKey(theKey, ms) {
  const k = keyState.find(x => x.key === theKey);
  if (k) k.coolingUntil = Date.now() + ms;
}

// Call OpenAI (Responses API). If you use Chat Completions, you can swap later.
async function callOpenAI({ apiKey, model, messages, max_output_tokens }) {
  const url = 'https://api.openai.com/v1/responses';
  const body = {
    model,
    input: messages,
    max_output_tokens: max_output_tokens || 512,
  };
  const res = await fetch(url, {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
  });
  const text = await res.text();
  let json = null;
  try { json = JSON.parse(text); } catch {}
  return { status: res.status, headers: res.headers, text, json };
}

async function resilientOpenAIRequest({ messages, model = MODEL, desired_tokens }) {
  const estTokens = desired_tokens ?? estimateTokensFromMessages(messages);
  const maxAttempts = Math.max(3, KEY_POOL.length + 1);
  let attempt = 0, lastErr;

  while (attempt < maxAttempts) {
    attempt++;
    const apiKey = getAvailableKey();
    try {
      return await tpmLimiter.schedule(
        { weight: Math.min(estTokens, Math.max(1, ORG_TPM - 1)) },
        async () => {
          const { status, headers, json, text } = await callOpenAI({
            apiKey, model, messages, max_output_tokens: 512,
          });

          if (status === 200) return { ok: true, status, data: json || text };

          if (status === 429) {
            const retryAfterHeader = headers.get('retry-after');
            const retryMs = retryAfterHeader ? Number(retryAfterHeader) * 1000 : 120_000;
            coolKey(apiKey, Math.max(60_000, retryMs)); // cool at least 1 min
            throw new Error(json?.error?.message || '429 rate limit');
          }

          if (status >= 500) throw new Error(`OpenAI ${status}: ${text}`);
          return { ok: false, status, error: json || text };
        }
      );
    } catch (err) {
      lastErr = err;
      const sleep = Math.min(20_000, 1500 * Math.pow(2, attempt));
      await new Promise(r => setTimeout(r, sleep));
      continue;
    }
  }
  return { ok: false, status: 429, error: { message: String(lastErr || 'Rate limited') } };
}

// Your single endpoint the website will call
app.post('/api/ai', async (req, res) => {
  try {
    const { messages, desired_tokens } = req.body || {};
    if (!Array.isArray(messages) || messages.length === 0) {
      return res.status(400).json({ error: 'Body must include messages: [{role, content}, ...]' });
    }
    const result = await resilientOpenAIRequest({ messages, desired_tokens });
    if (result.ok) return res.status(200).json(result.data);
    return res.status(result.status || 500).json({ error: result.error || 'Unknown error' });
  } catch (e) {
    console.error('Proxy error:', e);
    return res.status(500).json({ error: 'Proxy crashed' });
  }
});

const port = Number(process.env.PORT || 8787);
app.listen(port, () => console.log(`AI proxy listening on :${port}`));
