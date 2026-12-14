// Redeep AI assistant: POST /api/chat → Claude (Messages API, streaming), relayed to the browser as Server-Sent Events.
// GET /api/info → models, system prompt and tools, shown in the AI panel ("Info").
// The assistant can act on the map through client tools (move the view, add/remove/style layers, change basemap):
// the server streams one model turn; when the model asks for tools, the page runs them on the map and sends the
// results back as the next request (the page keeps the conversation, this server keeps nothing).
// Runs as an App Platform service next to the static site, same origin under /api (infra/staging-app.yaml).
// GET /api/quota?lat=&lon= → height of a point read from the original 5 m DTM (Cloud Optimized GeoTIFF on Spaces,
// one 512 px block per request through HTTP ranges): the value of the 5 m cell and the bilinear value between cells.
// GET /api/range?f=&o=&l=[&v=] → a byte range of a PMTiles archive of the map, read from Spaces over HTTP/1.1 (see range()).
// Environment: ANTHROPIC_API_KEY (encrypted secret of the app, never in the repo), optional AI_MODEL, PORT,
// optional DTM_COG_URL.
import http from "node:http";
import Anthropic from "@anthropic-ai/sdk";
import { fromUrl } from "geotiff";
import proj4 from "proj4";

const client = new Anthropic(); // reads ANTHROPIC_API_KEY
const PORT = Number(process.env.PORT || 8080);

// Models offered in the panel (prices per million tokens input/output, from the Anthropic model list).
const MODELS = [
  { id: "claude-haiku-5-5", label: "Claude Haiku 5.5", note: "veloce ed economico (0,10 $ / 0,50 $ per milione di token)" },
  { id: "claude-sonnet-5-5", label: "Claude Sonnet 5.5", note: "equilibrato (2 $ / 10 $ per milione di token)" },
  { id: "claude-opus-5-5", label: "Claude Opus 5.5", note: "predefinito, ragionamento più accurato (4 $ / 20 $ per milione di token)" },
  { id: "claude-fable-5-2", label: "Claude Fable 5.2", note: "il più capace, il più costoso (8 $ / 40 $ per milione di token)" },
];
const DEFAULT_MODEL = MODELS.some((m) => m.id === process.env.AI_MODEL) ? process.env.AI_MODEL : "claude-opus-5-5";
// Server-side refusal fallbacks exist for these models only.
const WITH_FALLBACK = new Set(["claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"]);

const LIMIT = { perWindow: 80, windowMs: 10 * 60 * 1000 }; // requests per client address (one question can take several)
const MAX_BODY = 2 * 1024 * 1024, MAX_MESSAGES = 120, MAX_TEXT = 30000, MAX_CATALOG = 60000;

const SYSTEM = `Sei l'assistente AI di Redeep, una piattaforma di mappe e dati territoriali (soprattutto Italia).
L'utente usa la mappa web di Redeep: a sinistra il Browser (catalogo dei dati) e il pannello Layer (quello che è sulla mappa), a destra questa chat.
Ogni domanda dell'utente arriva con lo stato della mappa in quel momento (blocco <stato_mappa>): vista (centro, zoom, area visibile),
sfondo, layer sul pannello, rilievo. Il catalogo dei dati disponibili (id, nome, tipo, fonte, licenza, area coperta) è nel blocco di sistema che segue.

Puoi agire sulla mappa con gli strumenti:
- vai_a: sposta la vista su un luogo (cercato per nome su OpenStreetMap) o su coordinate; anche inclinazione e rotazione per il 3D.
- aggiungi_layer, togli_layer, imposta_layer (acceso/spento, opacità, colore, rilievo 3D), inquadra_layer: usa sempre gli id del catalogo.
- cambia_sfondo: cambia la mappa di base.
Quando l'utente chiede di vedere, andare, accendere, spegnere, colorare: fallo con gli strumenti, poi conferma in una riga cosa hai fatto.
Se un dato non copre la zona richiesta (guarda l'area coperta nel catalogo), dillo. Non dire che non puoi spostare la mappa: puoi.

Come rispondere:
- In italiano semplice, con frasi brevi; termini tecnici inglesi solo se più chiari. Niente saluti o premesse.
- La chat mostra solo **grassetto** ed elenchi con "- ": niente tabelle, titoli o link in Markdown. Risposte brevi, adatte a un pannello stretto.
- Separa i fatti dalle stime. Non inventare dati, norme, valori o fonti: se un'informazione non è nel contesto e non la sai con certezza, dillo.
- Su norme, importi, scadenze e vincoli scrivi che vanno verificati sulla fonte ufficiale.
- Non vedi la mappa come immagine e non puoi leggere i singoli elementi dei layer (attributi, valori): lavori sul contesto testuale e sugli strumenti.`;

const TOOLS = [
  {
    name: "vai_a",
    description: "Sposta la vista della mappa. Dai 'luogo' (indirizzo, città, provincia, regione, montagna…: cercato su OpenStreetMap Nominatim, la mappa inquadra il primo risultato e lo strumento restituisce anche gli altri trovati) oppure 'lat' e 'lon' in gradi decimali. zoom: 2 mondo, 5 Italia, 8 regione, 11 provincia, 13 città, 16 quartiere/strada, 18 edificio. inclinazione 0–85 gradi (vista 3D), rotazione in gradi da nord.",
    input_schema: {
      type: "object",
      properties: {
        luogo: { type: "string", description: "Nome del luogo o indirizzo, per esempio 'Torino' o 'Via Roma 1, Milano'." },
        lat: { type: "number" }, lon: { type: "number" },
        zoom: { type: "number", minimum: 0, maximum: 20 },
        inclinazione: { type: "number", minimum: 0, maximum: 85 },
        rotazione: { type: "number", minimum: -180, maximum: 360 },
      },
      additionalProperties: false,
    },
  },
  {
    name: "aggiungi_layer",
    description: "Aggiunge al pannello Layer e accende un dato del catalogo (dato tematico o modello di elevazione). Per un modello di elevazione accende l'ombreggiatura; il 3D si attiva con imposta_layer.",
    input_schema: { type: "object", properties: { id: { type: "string", description: "id del catalogo" } }, required: ["id"], additionalProperties: false },
  },
  {
    name: "togli_layer",
    description: "Toglie un dato dal pannello Layer (resta nel catalogo).",
    input_schema: { type: "object", properties: { id: { type: "string" } }, required: ["id"], additionalProperties: false },
  },
  {
    name: "imposta_layer",
    description: "Cambia un layer già sul pannello (se non c'è lo aggiunge): acceso o spento, opacità da 0 a 1, colore '#rrggbb' (solo dati tematici), rilievo_3d (solo modelli di elevazione: un solo modello alla volta).",
    input_schema: {
      type: "object",
      properties: {
        id: { type: "string" },
        acceso: { type: "boolean" },
        opacita: { type: "number", minimum: 0, maximum: 1 },
        colore: { type: "string", pattern: "^#[0-9a-fA-F]{6}$" },
        rilievo_3d: { type: "boolean" },
      },
      required: ["id"],
      additionalProperties: false,
    },
  },
  {
    name: "inquadra_layer",
    description: "Sposta la vista sull'area coperta da un dato del catalogo.",
    input_schema: { type: "object", properties: { id: { type: "string" } }, required: ["id"], additionalProperties: false },
  },
  {
    name: "cambia_sfondo",
    description: "Cambia la mappa di base: dark (scura, per i dati), positron (chiara e neutra), liberty (classica, edifici 3D), liberty-verde (verde, alberi, edifici chiari 3D), bright (colori vivaci), fiord (blu notte).",
    input_schema: {
      type: "object",
      properties: { stile: { type: "string", enum: ["dark", "positron", "liberty", "liberty-verde", "bright", "fiord"] } },
      required: ["stile"],
      additionalProperties: false,
    },
  },
];

const hits = new Map(); // address → timestamps
function allowed(addr, perWindow = LIMIT.perWindow) {
  const now = Date.now(), list = (hits.get(addr) || []).filter((t) => now - t < LIMIT.windowMs);
  if (list.length >= perWindow) { hits.set(addr, list); return false; }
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

// Blocks the page may send back. Assistant turns are replayed verbatim (thinking blocks included, as the API requires
// within a tool loop); the user sends text and tool results.
const USER_BLOCKS = new Set(["text", "tool_result"]);
const ASSISTANT_BLOCKS = new Set(["text", "thinking", "redacted_thinking", "tool_use"]);
function cleanMessages(raw) {
  if (!Array.isArray(raw) || !raw.length || raw.length > MAX_MESSAGES) return null;
  let prev = null;
  for (const m of raw) {
    if (!m || (m.role !== "user" && m.role !== "assistant") || m.role === prev) return null;
    prev = m.role;
    if (typeof m.content === "string") { if (!m.content.trim() || m.content.length > MAX_TEXT) return null; continue; }
    if (!Array.isArray(m.content) || !m.content.length) return null;
    const ok = m.role === "user" ? USER_BLOCKS : ASSISTANT_BLOCKS;
    for (const b of m.content) {
      if (!b || !ok.has(b.type)) return null;
      if (b.type === "text" && (typeof b.text !== "string" || b.text.length > MAX_TEXT)) return null;
      if (b.type === "tool_result" && (typeof b.tool_use_id !== "string" || (typeof b.content !== "string" && b.content !== undefined))) return null;
    }
  }
  return raw[0].role === "user" && raw[raw.length - 1].role === "user" ? raw : null;
}

function send(res, event) { res.write(`data: ${JSON.stringify(event)}\n\n`); }
function json(res, status, body) { res.writeHead(status, { "content-type": "application/json; charset=utf-8" }); res.end(JSON.stringify(body)); }

async function chat(req, res) {
  const addr = String(req.headers["do-connecting-ip"] || req.headers["x-forwarded-for"] || req.socket.remoteAddress || "").split(",")[0].trim();
  if (!allowed(addr)) return json(res, 429, { error: "Troppe richieste: riprova tra qualche minuto." });
  let body;
  try { body = JSON.parse(await readBody(req)); } catch { return json(res, 400, { error: "Richiesta non valida." }); }
  const messages = cleanMessages(body && body.messages);
  if (!messages) return json(res, 400, { error: "Conversazione non valida." });
  const model = MODELS.some((m) => m.id === body.model) ? body.model : DEFAULT_MODEL;
  const catalog = String(body.catalog ?? "").slice(0, MAX_CATALOG);

  res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8", "cache-control": "no-cache, no-transform", "x-accel-buffering": "no" });
  const params = {
    model,
    max_tokens: 16000,
    betas: ["thinking-binding-controls-2026-08-01"],
    // A changed model or history drops the thinking blocks that no longer match instead of failing the request.
    thinking: { type: "adaptive", block_binding: { prefix_mismatch_behavior: "drop_block" } },
    output_config: { effort: "medium" },
    // System prompt, catalog and tools stay the same through a conversation: cached, and thinking blocks stay valid.
    system: [
      { type: "text", text: SYSTEM },
      { type: "text", text: "Catalogo dei dati disponibili (una riga per dato: id | nome | tipo | fonte | licenza | area coperta ovest,sud,est,nord):\n" + (catalog || "(catalogo non caricato)"), cache_control: { type: "ephemeral" } },
    ],
    tools: TOOLS,
    messages,
  };
  if (WITH_FALLBACK.has(model)) {
    params.betas.push("server-side-fallback-2026-07-01");
    params.fallbacks = "default"; // a policy decline is re-run on the fallback model inside the same call
  }
  const stream = client.beta.messages.stream(params);
  req.on("close", () => { if (!res.writableEnded) stream.abort(); });
  try {
    for await (const event of stream) {
      if (event.type === "content_block_delta" && event.delta.type === "text_delta") send(res, { type: "text", text: event.delta.text });
      else if (event.type === "content_block_start" && event.content_block.type === "tool_use") send(res, { type: "tool", name: event.content_block.name });
    }
    const final = await stream.finalMessage();
    if (final.stop_reason === "refusal") send(res, { type: "error", message: "L'assistente non può rispondere a questa richiesta." });
    else {
      if (final.stop_reason === "max_tokens") send(res, { type: "text", text: "\n\n(Risposta interrotta: troppo lunga.)" });
      // The whole turn goes back to the page, which replays it in the next request (tool loop and later questions).
      send(res, { type: "message", content: final.content, stop_reason: final.stop_reason, model: final.model });
    }
    send(res, { type: "done" });
  } catch (err) {
    if (stream.aborted) return;
    let message = "Errore dell'assistente AI.";
    if (err instanceof Anthropic.RateLimitError) message = "Assistente occupato: riprova tra poco.";
    else if (err instanceof Anthropic.AuthenticationError) message = "Assistente AI non configurato (chiave API).";
    else if (err instanceof Anthropic.APIConnectionError) message = "Assistente AI non raggiungibile.";
    else if (err instanceof Anthropic.APIError) message = `Errore dell'assistente AI (${err.status ?? "?"}).`;
    else if (/authentication method/i.test(String(err && err.message))) message = "Assistente AI non configurato (chiave API).";
    console.error("chat:", err && err.message);
    send(res, { type: "error", message });
  }
  res.end();
}

// ---- heights from the original DTM (HRDTM5m, Zenodo 18872933): Float32, 5 m cells, EPSG:6875 (RDN2008 / Italy zone)
const DTM_URL = process.env.DTM_COG_URL || "https://redeep-storage.ams3.digitaloceanspaces.com/layers/op/dtm_italia_hrdtm5m/zenodo-18872933/hrdtm5m.tif";
proj4.defs("EPSG:6875", "+proj=tmerc +lat_0=0 +lon_0=12 +k=0.9985 +x_0=7000000 +y_0=0 +ellps=GRS80 +units=m +no_defs +type=crs");
const DTM_NODATA = -9999;
let dtmImage = null; // header and block index read once, blocks cached by geotiff
function dtm() {
  if (!dtmImage) dtmImage = fromUrl(DTM_URL, { cacheSize: 256 }).then((t) => t.getImage(0)).catch((e) => { dtmImage = null; throw e; });
  return dtmImage;
}
const valid = (v) => Number.isFinite(v) && v !== DTM_NODATA && v > -1000;
async function quota(req, res, url) {
  const addr = String(req.headers["do-connecting-ip"] || req.headers["x-forwarded-for"] || req.socket.remoteAddress || "").split(",")[0].trim();
  if (!allowed("q:" + addr, 600)) return json(res, 429, { error: "Troppe richieste: riprova tra qualche minuto." });
  const lat = Number(url.searchParams.get("lat")), lon = Number(url.searchParams.get("lon"));
  if (!(lat >= 35 && lat <= 48 && lon >= 6 && lon <= 19.5)) return json(res, 400, { error: "Punto fuori dall'Italia." });
  try {
    const img = await dtm();
    const [x0, y0] = img.getOrigin(), [rx, ry] = img.getResolution(), W = img.getWidth(), H = img.getHeight();
    const [e, n] = proj4("EPSG:4326", "EPSG:6875", [lon, lat]);
    const col = (e - x0) / rx, row = (n - y0) / ry; // ry < 0
    const ci = Math.floor(col), cj = Math.floor(row);
    if (ci < 0 || cj < 0 || ci >= W || cj >= H) return json(res, 200, { fonte: "DTM 5 m originale", fuori: true });
    // 3x3 cells around the point: its own cell and the four centres around it for the bilinear value
    const i0 = Math.max(0, ci - 1), j0 = Math.max(0, cj - 1), i1 = Math.min(W, ci + 2), j1 = Math.min(H, cj + 2);
    const [band] = await img.readRasters({ window: [i0, j0, i1, j1], samples: [0] });
    const w = i1 - i0, at = (i, j) => band[(j - j0) * w + (i - i0)];
    const cell = at(ci, cj);
    const fx = col - 0.5, fy = row - 0.5, bi = Math.floor(fx), bj = Math.floor(fy), tx = fx - bi, ty = fy - bj;
    const q = [[bi, bj], [bi + 1, bj], [bi, bj + 1], [bi + 1, bj + 1]].map(([i, j]) => (i >= i0 && i < i1 && j >= j0 && j < j1 ? at(i, j) : NaN));
    const bil = q.every(valid) ? (q[0] * (1 - tx) + q[1] * tx) * (1 - ty) + (q[2] * (1 - tx) + q[3] * tx) * ty : null;
    json(res, 200, {
      fonte: "DTM 5 m originale (HRDTM5m, Zenodo 18872933)",
      cella: valid(cell) ? +cell.toFixed(3) : null,
      interpolata: bil == null ? null : +bil.toFixed(3),
      cella_rdn2008: { est: x0 + ci * rx + rx / 2, nord: y0 + cj * ry + ry / 2 },
    });
  } catch (err) {
    console.error("quota:", err && err.message);
    json(res, 502, { error: "DTM originale non raggiungibile." });
  }
}

// ---- byte ranges of the map's PMTiles archives (planet, overlays, terrain) on the redeep-tiles Space
// Spaces serves the browser over HTTP/2 and there many parallel range requests crawl (measured 2026-12-14: a 3D view
// of Turin took 17-19 s over HTTP/2, about 2 s with the same requests over HTTP/1.1). The page's PMTiles reader asks
// here instead (GET /api/range?f=<file>&o=<offset>&l=<length>[&v=<etag>], same origin) and this service reads the
// range from Spaces over HTTP/1.1 (Node's fetch: a pool of keep-alive connections). Each range becomes a plain
// GET with its own URL, cacheable by the browser and in front of the service; with the archive's ETag in the URL
// (v, every read after the header) the answer never changes and is kept a week. A small memory cache is shared by
// all visitors. Only .pmtiles files of the redeep-tiles Space, at most RANGE_MAX bytes per read.
const TILES_ORIGIN = "https://redeep-tiles.ams3.digitaloceanspaces.com";
const RANGE_MAX = 8 * 1024 * 1024, RANGE_FILE = /^(?!.*\.\.)[A-Za-z0-9_\-./]+\.pmtiles$/;
const RANGE_CACHE = { max: 64 * 1024 * 1024, size: 0, map: new Map() }; // key → { buf, etag }
const rangeHits = new Map(); // address → { minute, n }: at most RANGE_PER_MIN reads a minute per address
const RANGE_PER_MIN = 3000;
function rangeAllowed(addr) {
  const m = Math.floor(Date.now() / 60000), h = rangeHits.get(addr);
  if (!h || h.minute !== m) { if (rangeHits.size > 5000) rangeHits.clear(); rangeHits.set(addr, { minute: m, n: 1 }); return true; }
  return ++h.n <= RANGE_PER_MIN;
}
function rangeCacheGet(key) {
  const e = RANGE_CACHE.map.get(key);
  if (e) { RANGE_CACHE.map.delete(key); RANGE_CACHE.map.set(key, e); } // most recent last
  return e;
}
function rangeCachePut(key, e) {
  if (e.buf.length > RANGE_CACHE.max / 8) return;
  RANGE_CACHE.map.set(key, e); RANGE_CACHE.size += e.buf.length;
  for (const [k, old] of RANGE_CACHE.map) { if (RANGE_CACHE.size <= RANGE_CACHE.max) break; RANGE_CACHE.map.delete(k); RANGE_CACHE.size -= old.buf.length; }
}
async function range(req, res, url) {
  const addr = String(req.headers["do-connecting-ip"] || req.headers["x-forwarded-for"] || req.socket.remoteAddress || "").split(",")[0].trim();
  if (!rangeAllowed(addr)) return json(res, 429, { error: "Troppe richieste." });
  const f = url.searchParams.get("f") || "", o = Number(url.searchParams.get("o")), l = Number(url.searchParams.get("l")), v = url.searchParams.get("v") || "";
  if (!RANGE_FILE.test(f) || f.startsWith("/") || !Number.isSafeInteger(o) || o < 0 || !Number.isSafeInteger(l) || l < 1 || l > RANGE_MAX || v.length > 200)
    return json(res, 400, { error: "Richiesta non valida." });
  const reply = (e) => {
    if (v && e.etag && e.etag !== v) { res.writeHead(412, { "x-pmtiles-etag": e.etag, "cache-control": "no-store" }); return res.end(); }
    res.writeHead(200, {
      "content-type": "application/octet-stream", "content-length": e.buf.length,
      "x-pmtiles-etag": e.etag || "",
      // with the ETag in the URL the bytes are fixed; the header read (no v) is checked again after 5 minutes
      "cache-control": v ? "public, max-age=604800, immutable" : "public, max-age=300",
    });
    res.end(e.buf);
  };
  const key = f + "|" + o + "|" + l;
  const hit = rangeCacheGet(key);
  if (hit && (!v || hit.etag === v)) return reply(hit);
  try {
    const r = await fetch(TILES_ORIGIN + "/" + f.split("/").map(encodeURIComponent).join("/"), {
      headers: { range: `bytes=${o}-${o + l - 1}` }, signal: AbortSignal.timeout(30000) });
    if (r.status === 404 || r.status === 403) { await r.body?.cancel(); return json(res, 404, { error: "File non trovato." }); }
    if (r.status === 416) { await r.body?.cancel(); res.writeHead(416, { "content-range": r.headers.get("content-range") || "" }); return res.end(); }
    if (r.status !== 206) { await r.body?.cancel(); return json(res, 502, { error: "Risposta inattesa dall'archivio (" + r.status + ")." }); } // 200 = the whole file: never relayed
    const e = { buf: Buffer.from(await r.arrayBuffer()), etag: r.headers.get("etag") || "" };
    rangeCachePut(key, e);
    reply(e);
  } catch (err) {
    console.error("range:", f, o, l, err && err.message);
    if (!res.headersSent) json(res, 502, { error: "Archivio non raggiungibile." });
  }
}

const INFO = JSON.stringify({ models: MODELS, default: DEFAULT_MODEL, system: SYSTEM, tools: TOOLS.map((t) => ({ name: t.name, description: t.description })) });

http.createServer((req, res) => {
  const path = (req.url || "").split("?")[0].replace(/\/+$/, "");
  if (req.method === "GET" && (path === "/api/quota" || path === "/quota")) return void quota(req, res, new URL(req.url, "http://x")).catch((e) => { console.error(e); if (!res.headersSent) res.writeHead(500); res.end(); });
  if (req.method === "GET" && (path === "/api/range" || path === "/range")) return void range(req, res, new URL(req.url, "http://x")).catch((e) => { console.error(e); if (!res.headersSent) res.writeHead(500); res.end(); });
  if (req.method === "GET" && (path === "/api/health" || path === "/health")) { res.writeHead(200); return res.end("ok"); }
  if (req.method === "GET" && (path === "/api/info" || path === "/info")) { res.writeHead(200, { "content-type": "application/json; charset=utf-8" }); return res.end(INFO); }
  if (req.method === "POST" && (path === "/api/chat" || path === "/chat")) return void chat(req, res).catch((e) => { console.error(e); if (!res.headersSent) res.writeHead(500); res.end(); });
  res.writeHead(404); res.end();
}).listen(PORT, () => console.log(`redeep ai on :${PORT}, default model ${DEFAULT_MODEL}`));
