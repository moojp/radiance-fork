// The Radiance nodes' frontend: the model lists, filled from the server's GET /v1/models; the size
// a request will carry, in the image and video nodes' titles; and three buttons, "refresh model
// list", "model info" and "list adapters" (image and video only, GET /v1/loras?model=ID). Both
// lists come through ComfyUI's own routes /radiance/models and /radiance/loras (nodes.py), which
// ask the server from the ComfyUI host.
// Everything here is cosmetic: execute() in nodes.py builds the request, and the server decides.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// The capability that marks a model as usable by each node.
const NODE_CAPS = {
  RadianceImage: "image_generation",
  RadianceVideo: "video_generation",
  RadianceSpeech: "audio_generation",
  RadianceText: "chat",
  RadianceShape: "shape_generation",
};
// A card with none of these is a model the server knows nothing about yet: listed, never hidden.
const KIND_CAPS = ["image_generation", "video_generation", "audio_generation", "shape_generation",
                   "chat"];
const ADAPTER_NODES = new Set(["RadianceImage", "RadianceVideo"]);
const SIZED_NODES = new Set(["RadianceImage", "RadianceVideo"]);
const FETCH_TIMEOUT_MS = 8000;
const DEBOUNCE_MS = 600;
const LOG = "[Radiance]";

const widget = (node, name) => node.widgets?.find((w) => w.name === name);
const baseUrl = (node) => String(widget(node, "server_url")?.value ?? "").trim().replace(/\/+$/, "");
const capsOf = (card) => (card && typeof card.capabilities === "object" && card.capabilities) || {};

function parseJson(text) {
  try {
    return JSON.parse(text);
  } catch (e) {
    return null;  // not JSON: the caller shows the text
  }
}

// GET one of ComfyUI's Radiance routes. Resolves to { ok, status, body, text } for any HTTP answer
// (body is null when it is not JSON), or to null when no answer comes within FETCH_TIMEOUT_MS.
// Never rejects.
function getJson(route) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), FETCH_TIMEOUT_MS);
  return api.fetchApi(route, { signal: ctl.signal })
    .then((r) => r.text().then((text) => ({
      ok: r.ok, status: r.status, body: parseJson(text), text,
    })))
    .catch((e) => {
      console.warn(`${LOG} cannot fetch ${route}:`, e);
      return null;
    })
    .finally(() => clearTimeout(timer));
}

// One of the server's lists ("models", or "loras" for a model), asked through ComfyUI's routes
// /radiance/models and /radiance/loras, which reach the server from the ComfyUI host. A refusal
// that comes back is the answer.
function getList(kind, base, model) {
  let route = `/radiance/${kind}?server_url=${encodeURIComponent(base)}`;
  if (kind === "loras") route += `&model=${encodeURIComponent(model)}`;
  return getJson(route);
}

// The server's own words for a refusal, as radiance_client.Client reads them.
function serverMessage(res) {
  const err = res.body?.error;
  const msg = (err && typeof err === "object") ? err.message : err;
  return String(msg || res.text?.slice(0, 400) || `HTTP ${res.status}`);
}

// The server's model cards, kept on the node for the title; null when they cannot be read, with
// the reason in node._radianceFailure.
function fetchCards(node) {
  const base = baseUrl(node);
  if (!base) return Promise.resolve(null);
  return getList("models", base).then((res) => {
    if (!res) {
      node._radianceFailure =
        `no answer (unreachable, or nothing within ${FETCH_TIMEOUT_MS / 1000} s)`;
      return null;
    }
    if (!res.ok || !Array.isArray(res.body?.data)) {
      node._radianceFailure = `HTTP ${res.status}: ${serverMessage(res)}`;
      console.warn(`${LOG} ${base}/v1/models answered ${node._radianceFailure}`);
      return null;
    }
    node._radianceFailure = "";
    node._radianceCards = res.body.data;
    return node._radianceCards;
  });
}

// Ids for one node: the cards that declare its capability, then the cards that declare none.
function modelIds(cards, cap) {
  const ids = [
    ...cards.filter((c) => capsOf(c)[cap]),
    ...cards.filter((c) => !KIND_CAPS.some((k) => capsOf(c)[k])),
  ].map((c) => c?.id).filter((id) => typeof id === "string" && id);
  return [...new Set(ids)];
}

// A combo keeps its options as an array or as { values }, by frontend version.
function setOptions(w, values) {
  if (Array.isArray(w.options)) w.options.splice(0, w.options.length, ...values);
  else (w.options ??= {}).values = values;
}

// Rebuild the model list. The current value stays, listed or not, so a saved workflow never
// silently changes model; on failure the options stay as they are.
function refreshModels(node, announce) {
  const base = baseUrl(node);
  return fetchCards(node)
    .then((cards) => {
      const w = widget(node, "model");
      let ids = [];
      if (cards && w) {
        ids = modelIds(cards, node._radianceCap);
        if (w.value && !ids.includes(w.value)) ids.push(w.value);
        if (ids.length) setOptions(w, ids);
      }
      refreshTitle(node);
      node.setDirtyCanvas?.(true, true);
      if (!announce) return;
      if (!base) alert("server_url is empty: give http://<host>:<port>");
      else if (!cards) {
        alert(`cannot list models from ${base}:\n${node._radianceFailure}\n\n(the ComfyUI host ` +
              "must reach the server at server_url; see the console)");
      } else alert(`the model list now holds ${ids.length} model(s) from ${base}:\n\n${ids.join("\n")}`);
    })
    .catch((e) => console.warn(`${LOG} model list:`, e));
}

function scheduleModels(node, delay) {
  clearTimeout(node._radianceTimer);
  node._radianceTimer = setTimeout(() => refreshModels(node, false), delay);
}

function showModelInfo(node) {
  const base = baseUrl(node);
  const id = widget(node, "model")?.value;
  fetchCards(node)
    .then((cards) => {
      refreshTitle(node);
      if (!cards) {
        alert(base
          ? `cannot read the model list of ${base}:\n${node._radianceFailure}\n\n(the ComfyUI ` +
            "host must reach the server at server_url; see the console)"
          : "server_url is empty: give http://<host>:<port>");
        return;
      }
      const card = cards.find((c) => c?.id === id);
      if (!card) {
        alert(`${base} lists no model "${id}".\nA run sends it anyway, and the server answers.`);
        return;
      }
      const caps = capsOf(card);
      const head = `${id}${card.state ? ` (${card.state})` : ""}`;
      const keys = Object.keys(caps).sort();
      alert(keys.length
        ? `${head}\n\n${keys.map((k) => `${k}: ${JSON.stringify(caps[k])}`).join("\n")}`
        : `${head}\n\ncapabilities not known until this model loads: the node leaves every ` +
          "check to the server");
    })
    .catch((e) => console.warn(`${LOG} model info:`, e));
}

function showAdapters(node) {
  const base = baseUrl(node);
  const id = String(widget(node, "model")?.value ?? "");
  if (!base || !id) {
    alert("set server_url and model first");
    return;
  }
  // Always name the model: a server that serves several refuses a request that names none.
  getList("loras", base, id)
    .then((res) => {
      if (!res) {
        alert(`no answer for the adapters of ${id} from ${base}\n(the ComfyUI host must reach ` +
              "the server at server_url; see the console)");
        return;
      }
      if (!res.ok) {
        alert(`the adapters of ${id} from ${base}: HTTP ${res.status}\n\n${serverMessage(res)}`);
        return;
      }
      const names = (Array.isArray(res.body?.data) ? res.body.data : [])
        .map((d) => d?.id).filter((n) => typeof n === "string" && n);
      alert(names.length
        ? `${id} offers ${names.length} adapter(s). Put them in lora as name or name:strength, ` +
          `comma-separated:\n\n${names.join("\n")}`
        : `${base} lists no adapters for ${id}`);
    })
    .catch((e) => console.warn(`${LOG} adapters:`, e));
}

// ---------------------------------------------------------------- the size in the title

// parse_size in radiance_client.py: "WxH" in any casing and spacing; null when it is not a size.
function parseSize(text) {
  const parts = String(text ?? "").trim().toLowerCase().replaceAll("*", "x").split("x");
  if (parts.length !== 2) return null;
  const sides = parts.map((p) => (/^\s*[+-]?\d+\s*$/.test(p) ? parseInt(p, 10) : NaN));
  return sides.every((s) => Number.isFinite(s) && s >= 1) ? sides : null;
}

// snap_size in radiance_client.py, step for step: a multiple a side (a small side rounds up to one
// grid step), then the area cap. Written twice on purpose; the Python result is what is sent.
function snapSize(w, h, caps) {
  const mult = Math.trunc(Number(caps.image_size_multiple) || 0);
  const maxPx = Math.trunc(Number(caps.image_max_output_pixels) || 0);
  const grid = (v) => Math.max(mult, Math.floor(v / mult) * mult);
  if (mult > 1) [w, h] = [grid(w), grid(h)];
  if (maxPx && w * h > maxPx) {
    const scale = Math.sqrt(maxPx / (w * h));
    w = Math.max(1, Math.trunc(w * scale));
    h = Math.max(1, Math.trunc(h * scale));
    if (mult > 1) [w, h] = [grid(w), grid(h)];
    while (mult > 1 && w * h > maxPx && Math.max(w, h) > mult) {
      if (w >= h) w -= mult;
      else h -= mult;
    }
  }
  return maxPx && w * h > maxPx ? null : [w, h];
}

// What the request's size will be: image sizes follow the selected card's declared law; video
// cards declare none, so the typed size goes as it is.
function sizeTail(node) {
  const text = String(widget(node, "size")?.value ?? "").trim() || "auto";
  if (text.toLowerCase() === "auto") return "auto";
  const wh = parseSize(text);
  if (!wh) return "not a size";
  const typed = `${wh[0]}x${wh[1]}`;
  if (node._radianceKind !== "RadianceImage") return typed;
  const id = widget(node, "model")?.value;
  const card = (node._radianceCards || []).find((c) => c?.id === id);
  const snapped = snapSize(wh[0], wh[1], capsOf(card));
  if (!snapped) return "too large";
  const sent = `${snapped[0]}x${snapped[1]}`;
  return sent === typed ? sent : `${typed} \u2192 ${sent}`;
}

// Only a tail this file wrote is replaced, so a renamed node keeps its name.
const TAIL = / \u2014 (?:auto|\d+x\d+(?: \u2192 \d+x\d+)?|not a size|too large)$/;

function refreshTitle(node) {
  if (!SIZED_NODES.has(node._radianceKind)) return;
  const base = String(node.title ?? "").replace(TAIL, "") || node._radianceDisplay;
  node.title = `${base} \u2014 ${sizeTail(node)}`;
  node.setDirtyCanvas?.(true, false);
}

// ---------------------------------------------------------------- wiring

const WATCHED = {
  server_url: (node) => scheduleModels(node, DEBOUNCE_MS),
  model: (node) => refreshTitle(node),
  size: (node) => refreshTitle(node),
};

function wrap(node, w) {
  const after = w && WATCHED[w.name];
  if (!after || w._radianceWrapped) return;
  w._radianceWrapped = true;
  const inner = w.callback;
  w.callback = function (...args) {
    const r = inner?.apply(this, args);
    after(node);
    return r;
  };
}

function addButton(node, name, action) {
  if (node.widgets?.some((w) => w.name === name)) return;
  const w = node.addWidget("button", name, null, () => action(node));
  w.serialize = false;  // not an input of the node
}

// Runs on creation and again on configure, since buttons are not saved with the workflow.
function setup(node, kind, display) {
  node._radianceKind = kind;
  node._radianceCap = NODE_CAPS[kind];
  node._radianceDisplay = display;
  for (const w of node.widgets || []) wrap(node, w);
  addButton(node, "refresh model list", (n) => refreshModels(n, true));
  addButton(node, "model info", showModelInfo);
  if (ADAPTER_NODES.has(kind)) addButton(node, "list adapters", showAdapters);
  if (!node._radianceWidgetHook) {  // widgets that appear after creation
    node._radianceWidgetHook = true;
    const added = node.onWidgetAdded;
    node.onWidgetAdded = function (w) {
      const r = added?.apply(this, arguments);
      wrap(this, w);
      refreshTitle(this);
      return r;
    };
  }
  refreshTitle(node);
  scheduleModels(node, 0);  // creation and configure in one tick fetch once
}

app.registerExtension({
  name: "Comfy.Radiance.Models",
  beforeRegisterNodeDef(nodeType, nodeData) {
    const kind = nodeData.name;
    if (!NODE_CAPS[kind]) return;
    const display = nodeData.display_name || kind;
    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      setup(this, kind, display);
      return r;
    };
    const onConfigured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigured?.apply(this, arguments);
      setup(this, kind, display);
      return r;
    };
  },
});
