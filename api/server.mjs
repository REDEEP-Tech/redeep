// Redeep AI assistant: POST /api/chat → Claude (Messages API, streaming), relayed to the browser as Server-Sent Events.
// The map page (index.html, AI panel) sends the conversation and what the map shows (view, layers on the map, catalog).
// Runs as an App Platform service next to the static site, same origin under /api (infra/staging-app.yaml).
// Environment: ANTHROPIC_API_KEY (encrypted secret of the app, never in the repo), optional AI_MODEL, PORT.
import http from "node:http";
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic(); // reads ANTHROPIC_API_KEY
const MODEL = process.env.AI_MODEL || "claude-opus-5-5";
const PORT = Number(process.env.PORT || 8080);
const LIMIT = { perWindow: 30, windowMs: 10 * 60 * 1000 }; // requests per client address
const MAX_BODY = 256 * 1024, MAX_MESSAGES = 40, MAX_TEXT = 8000, MAX_CONTEXT = 24000;

const SYSTEM = `Sei l'assistente AI di Redeep, una piattaforma di mappe e dati territoriali (soprattutto Italia).
L'utente usa la mappa web di Redeep: a sinistra il Browser (catalogo dei dati) e il pannello Layer (quello che è sulla mappa), a destra questa chat.
Ogni richiesta porta, in un secondo blocco, il contesto della mappa in quel momento: vista (centro, zoom, area visibile), sfondo, layer accesi,
modelli di elevazione e l'elenco dei dati disponibili nel catalogo, con fonte e licenza quando note.

Come rispondere:
- In italiano semplice, con frasi brevi; termini tecnici inglesi solo se più chiari. Niente saluti o premesse.
- La chat mostra solo **grassetto** ed elenchi con "- ": niente tabelle, titoli o link in Markdown. Risposte brevi, adatte a un pannello stretto.
- Usa il contesto della mappa per rispondere su cosa l'utente sta guardando e su quali dati può accendere (dì dove trovarli nel Browser).
- Separa i fatti dalle stime. Non inventare dati, norme, valori o fonti: se un'informazione non è nel contesto e non la sai con certezza, dillo.
- Su norme, importi, scadenze e vincoli scrivi che vanno verificati sulla fonte ufficiale.
- Non vedi la mappa come immagine e non puoi interrogare i dati dei layer: lavori solo sul contesto testuale ricevuto.`;

const hits = new Map(); // address → timestamps
function allowed(addr) {
  const now = Date.now(), list = (hits.get(addr) || []).filter((t) => now - t < LIMIT.windowMs);
  if (list.length >= LIMIT.perWindow) { hits.set(addr, list); return false; }
  list.push(now); hits.set(addr, list);
  return true;
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0; const parts = [];
    req.on("data", (c) => { size += c.length; if (size > MAX_BODY) { reject(new Error("too large")); req.destroy(); } else parts.push(c); });
    req.on("end", () => resolve(Buffer.concat(parts).toString("utf8")));
    req.on("error", reject);
  });
}

/** Only alternating user/assistant text turns, ending with the user: the page keeps the conversation, this checks it. */
function cleanMessages(raw) {
  if (!Array.isArray(raw) || !raw.length || raw.length > MAX_MESSAGES) return null;
  const out = [];
  for (const m of raw) {
    if (!m || (m.role !== "user" && m.role !== "assistant") || typeof m.content !== "string") return null;
    const text = m.content.trim().slice(0, MAX_TEXT);
    if (!text) return null;
    if (out.length && out[out.length - 1].role === m.role) return null;
    out.push({ role: m.role, content: text });
  }
  return out[0].role === "user" && out[out.length - 1].role === "user" ? out : null;
}

function send(res, event) { res.write(`data: ${JSON.stringify(event)}\n\n`); }

async function chat(req, res) {
  const addr = String(req.headers["do-connecting-ip"] || req.headers["x-forwarded-for"] || req.socket.remoteAddress || "").split(",")[0].trim();
  if (!allowed(addr)) { res.writeHead(429, { "content-type": "application/json" }); return res.end('{"error":"Troppe richieste: riprova tra qualche minuto."}'); }
  let body;
  try { body = JSON.parse(await readBody(req)); } catch { res.writeHead(400, { "content-type": "application/json" }); return res.end('{"error":"Richiesta non valida."}'); }
  const messages = cleanMessages(body && body.messages);
  if (!messages) { res.writeHead(400, { "content-type": "application/json" }); return res.end('{"error":"Conversazione non valida."}'); }
  const context = JSON.stringify(body.context ?? {}).slice(0, MAX_CONTEXT);

  res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8", "cache-control": "no-cache, no-transform", "x-accel-buffering": "no" });
  const stream = client.beta.messages.stream({
    model: MODEL,
    max_tokens: 16000,
    betas: ["server-side-fallback-2026-07-01"],
    fallbacks: "default", // a policy decline is re-run on the fallback model inside the same call
    thinking: { type: "adaptive" },
    output_config: { effort: "medium" },
    system: [
      { type: "text", text: SYSTEM, cache_control: { type: "ephemeral" } }, // stable: cached
      { type: "text", text: "Contesto della mappa adesso (JSON):\n" + context }, // changes at every request
    ],
    messages,
  });
  req.on("close", () => { if (!res.writableEnded) stream.abort(); });
  try {
    for await (const event of stream) {
      if (event.type === "content_block_delta" && event.delta.type === "text_delta") send(res, { type: "text", text: event.delta.text });
    }
    const final = await stream.finalMessage();
    if (final.stop_reason === "refusal") send(res, { type: "error", message: "L'assistente non può rispondere a questa richiesta." });
    else if (final.stop_reason === "max_tokens") send(res, { type: "text", text: "\n\n(Risposta interrotta: troppo lunga.)" });
    send(res, { type: "done" });
  } catch (err) {
    if (stream.aborted) return;
    let message = "Errore dell'assistente AI.";
    if (err instanceof Anthropic.RateLimitError) message = "Assistente occupato: riprova tra poco.";
    else if (err instanceof Anthropic.AuthenticationError) message = "Assistente AI non configurato (chiave API).";
    else if (err instanceof Anthropic.APIConnectionError) message = "Assistente AI non raggiungibile.";
    else if (err instanceof Anthropic.APIError) message = `Errore dell'assistente AI (${err.status ?? "?"}).`;
    console.error("chat:", err && err.message);
    send(res, { type: "error", message });
  }
  res.end();
}

http.createServer((req, res) => {
  const path = (req.url || "").split("?")[0].replace(/\/+$/, "");
  if (req.method === "GET" && (path === "/api/health" || path === "/health")) { res.writeHead(200); return res.end("ok"); }
  if (req.method === "POST" && (path === "/api/chat" || path === "/chat")) return void chat(req, res).catch((e) => { console.error(e); if (!res.headersSent) res.writeHead(500); res.end(); });
  res.writeHead(404); res.end();
}).listen(PORT, () => console.log(`redeep ai on :${PORT}, model ${MODEL}`));
