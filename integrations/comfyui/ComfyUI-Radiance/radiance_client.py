"""Radiance: ComfyUI nodes that call a radiance server, one node per modality, every model.

This module is the pure part: HTTP client, capability lookup, size law, request builders,
job-progress helpers and media converters. It imports without ComfyUI or torch, so it is
unit-tested anywhere. The ComfyUI node classes live in nodes.py. Model ids, edit support, size
laws and adapter lists come from the server itself (GET /v1/models, GET /v1/loras?model=ID), so
a model the server learns tomorrow works here without a node change.
"""
from __future__ import annotations

import base64
import io
import time
import wave
from urllib.parse import quote, urlsplit

import numpy as np
import requests
from PIL import Image

LOG = "Radiance"
DEFAULT_TIMEOUT = 1800.0
MODELS_TIMEOUT = 10.0
MAX_SEED = 2**53 - 1  # the server reads a seed as a double: the largest exact integer


class RadianceError(RuntimeError):
    """A radiance server refusal, with its message and field so the node can show them."""

    def __init__(self, msg, status=0, param=None):
        super().__init__(msg)
        self.status, self.param = status, param


# The only upstream paths the ComfyUI routes /radiance/models and /radiance/loras proxy.
PROXY_PATHS = {"models": "/v1/models", "loras": "/v1/loras"}


def proxy_target(kind, server_url, model=None) -> str:
    """The upstream URL for one of ComfyUI's list routes: `<server_url>/v1/models`, or
    `<server_url>/v1/loras?model=<model>`, which always names the model (a server with several
    refuses a bare /v1/loras). ValueError for an unknown kind, a missing model, or a server_url
    that is not a plain http(s)://host[:port][/path] address."""
    if kind not in PROXY_PATHS:
        raise ValueError(f"unknown list {kind!r}: only {', '.join(sorted(PROXY_PATHS))}")
    base = str(server_url or "").strip().rstrip("/")
    parts = urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"server_url must be http://<host>:<port> or https://..., not {base!r}")
    if "?" in base or "#" in base:
        raise ValueError(f"server_url must not carry a query or fragment: {base!r}")
    url = base + PROXY_PATHS[kind]
    if kind == "loras":
        model = str(model or "").strip()
        if not model:
            raise ValueError("listing adapters needs a model")
        url += "?model=" + quote(model, safe="")
    return url


def caps_of(cards, model) -> dict | None:
    """The capabilities of `model` among the server's /v1/models cards ({} for a card that has
    none yet), or None when the server lists no such model."""
    for card in cards:
        if card.get("id") == model:
            return dict(card.get("capabilities") or {})
    return None


# ---------------------------------------------------------------- size law

def parse_size(text: str) -> tuple[int, int]:
    """'WxH' in any casing/spacing."""
    parts = str(text or "").strip().lower().replace("*", "x").split("x")
    if len(parts) != 2:
        raise ValueError('size must be "WIDTHxHEIGHT", such as 1024x1024, or "auto"')
    try:
        w, h = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f'"{text}" is not a size: give WIDTHxHEIGHT, such as 1024x1024') from None
    if w < 1 or h < 1:
        raise ValueError("each side must be at least 1 pixel")
    return w, h


def snap_size(w: int, h: int, caps: dict) -> tuple[int, int]:
    """The largest size at about the requested ratio inside the model's declared law (a
    multiple a side, an area cap). Sides below one grid step round up to it. (0, 0) passes
    through as 'auto'. The server re-validates; this only avoids a request it would refuse."""
    if not w or not h:
        return 0, 0
    mult = int(caps.get("image_size_multiple") or 0)
    max_px = int(caps.get("image_max_output_pixels") or 0)
    if mult > 1:
        w = max(mult, w // mult * mult)
        h = max(mult, h // mult * mult)
    if max_px and w * h > max_px:
        scale = (max_px / float(w * h)) ** 0.5
        w = max(1, int(w * scale))
        h = max(1, int(h * scale))
        if mult > 1:
            w = max(mult, w // mult * mult)
            h = max(mult, h // mult * mult)
        while mult > 1 and w * h > max_px and max(w, h) > mult:
            if w >= h:
                w -= mult
            else:
                h -= mult
    if max_px and w * h > max_px:
        raise ValueError(f"{w}x{h} needs {w * h} px, this model makes at most {max_px}")
    return w, h


# ---------------------------------------------------------------- request builders

def _seed(seed):
    """None or a negative value means 'let the server draw one'."""
    if seed is None:
        return None
    s = int(seed)
    if s < 0:
        return None
    if s > MAX_SEED:
        raise ValueError(f"seed must be at most {MAX_SEED}")
    return s


def _split_loras(text) -> list[str]:
    return [x.strip() for x in str(text or "").split(",") if x.strip()]


def _prompt(text, what="prompt") -> str:
    text = (text or "").strip()
    if not text:
        raise ValueError(f"the {what} is empty")
    return text


def _size_field(size, caps=None) -> str:
    """The request's `size`: "auto", or WIDTHxHEIGHT, snapped to the card's size law when
    `caps` is given."""
    size = str(size or "auto").strip()
    if size.lower() == "auto":
        return "auto"
    w, h = parse_size(size)
    if caps is not None:
        w, h = snap_size(w, h, caps)
    return f"{w}x{h}"


def image_request(model, prompt, size, n, seed, negative, cfg, steps, loras, caps,
                  refs=(), mask=None, output_format="", background=""):
    """(body, files, path) for one image job. `refs` is a list of (name, bytes, mime); empty
    means generation. Checks run only for capabilities the card declares, so a card with no
    capabilities yet passes straight to the server, which has the last word."""
    caps = caps or {}
    refs = list(refs or [])
    body = {"model": model, "prompt": _prompt(prompt), "size": _size_field(size, caps)}

    n = int(n or 1)
    limit = caps.get("image_max_batch")
    if limit and n > int(limit):
        raise ValueError(f"this model makes at most {limit} pictures a request")
    if n > 1:
        body["n"] = n

    s = _seed(seed)
    if s is not None:
        body["seed"] = s

    negative = (negative or "").strip()
    if negative:
        if caps.get("image_negative_prompt") is False:
            raise ValueError("this model takes no negative prompt: it is guidance-distilled")
        body["negative_prompt"] = negative
    if cfg and float(cfg) > 0:
        if not negative:
            raise ValueError("cfg/guidance needs a negative_prompt")
        body["true_cfg_scale"] = float(cfg)

    steps = int(steps or 0)
    fixed = caps.get("image_fixed_steps")
    if steps > 0:
        if fixed and steps != int(fixed):
            raise ValueError(f"this model always runs {fixed} steps: leave steps at 0")
        if not fixed:
            body["num_inference_steps"] = steps

    if output_format:
        if output_format not in ("png", "jpeg", "webp"):
            raise ValueError("output_format is png, jpeg or webp")
        body["output_format"] = output_format
    if background and background != "auto":
        if background == "transparent" and caps and not caps.get("image_transparent"):
            raise ValueError("this model cannot make a transparent background")
        body["background"] = background

    adapters = _split_loras(loras)
    if adapters:
        body["loras"] = adapters

    if mask is not None and not refs:
        raise ValueError("a mask needs image_1: it marks the area of that picture to repaint")
    if not refs:
        return body, None, "/v1/images/generations"
    if caps and not caps.get("image_edit"):
        raise ValueError(f"{model} does not support edits: use /v1/images/generations "
                         "or another model")
    max_refs = caps.get("image_max_ref_images")
    if max_refs is not None and len(refs) > int(max_refs):
        raise ValueError(f"this model takes at most {max_refs} reference pictures")
    if mask is not None and caps and not caps.get("image_edit_mask"):
        raise ValueError(f"{model} cannot repaint with a mask")
    field = "image" if len(refs) == 1 else "image[]"
    files = [(field, r) for r in refs]
    if mask is not None:
        files.append(("mask", mask))
    return body, files, "/v1/images/edits"


def video_request(model, prompt, size, seconds, seed, steps, sampler, shift, audio_shift,
                  loras, negative, caps, refs=(), task="", first_frame=None, last_frame=None):
    """(body, files, path) for one /v1/videos job. `refs` are (name, bytes, mime) pictures."""
    caps = caps or {}
    refs = list(refs or [])
    if task in ("", "auto", None):
        if refs:
            task = "ref2va"
        elif first_frame is not None and last_frame is not None:
            task = "fl2va"
        elif first_frame is not None:
            task = "i2va"
        elif last_frame is not None:
            task = "l2va"
        else:
            task = "t2va"
    body = {"model": model, "task": task, "prompt": _prompt(prompt), "size": _size_field(size)}
    if seconds and float(seconds) > 0:
        body["seconds"] = float(seconds)
    s = _seed(seed)
    if s is not None:
        body["seed"] = s
    if steps and int(steps) > 0:
        body["num_inference_steps"] = int(steps)
    if sampler:
        offered = caps.get("video_samplers") or []
        if offered and sampler not in offered:
            if len(offered) != 1:
                raise ValueError(f"sampler {sampler} is not offered by this model: "
                                 f"{', '.join(offered)}")
            sampler = offered[0]
        body["sampler"] = sampler
    if shift and float(shift) > 0 and (not caps or "video_shift" in caps):
        body["shift"] = float(shift)
    if audio_shift and float(audio_shift) > 0 and (not caps or "video_audio_shift" in caps):
        body["audio_shift"] = float(audio_shift)
    negative = (negative or "").strip()
    if negative:
        if caps and not caps.get("video_negative_prompt"):
            raise ValueError("this model takes no negative prompt: it is guidance-distilled")
        body["negative_prompt"] = negative
    adapters = _split_loras(loras)
    if adapters:
        body["loras"] = adapters

    files = []
    if first_frame is not None or last_frame is not None:
        if caps and not caps.get("video_keyframes"):
            raise ValueError(f"{model} cannot pin a first or last frame")
        if first_frame is not None:
            files.append(("first_frame", first_frame))
        if last_frame is not None:
            files.append(("last_frame", last_frame))
    if refs:
        if caps:
            limit = caps.get("video_max_ref_images")
            if not limit:
                raise ValueError(f"{model} takes no reference pictures")
            if len(refs) > int(limit):
                raise ValueError(f"{model} takes at most {limit} reference pictures")
        files += [(f"ref_image_{i + 1}", r) for i, r in enumerate(refs)]
    return body, (files or None), "/v1/videos"


def speech_request(model, input_text, voice, instructions, speed, duration, seed=None):
    """(body, path) for /v1/audio/speech. Only what is non-empty or not the default is sent:
    models with their own tempo refuse any speed but exactly 1."""
    body = {"model": model, "input": _prompt(input_text, "input"), "response_format": "wav"}
    if (voice or "").strip():
        body["voice"] = voice.strip()
    if (instructions or "").strip():
        body["instructions"] = instructions.strip()
    if speed and float(speed) != 1.0:
        body["speed"] = float(speed)
    if duration and float(duration) > 0:
        body["duration"] = float(duration)
    s = _seed(seed)
    if s is not None:
        body["seed"] = s
    return body, "/v1/audio/speech"


def chat_request(model, prompt, system, max_tokens, temperature):
    """(body, path) for /v1/chat/completions. A negative temperature means the model's own."""
    messages = []
    if (system or "").strip():
        messages.append({"role": "system", "content": system.strip()})
    messages.append({"role": "user", "content": _prompt(prompt)})
    body = {"model": model, "messages": messages}
    if max_tokens and int(max_tokens) > 0:
        body["max_tokens"] = int(max_tokens)
    if temperature is not None and float(temperature) >= 0:
        body["temperature"] = float(temperature)
    return body, "/v1/chat/completions"


def chat_text(reply) -> str:
    """The reply's text. A thinking model can spend all of max_tokens on its reasoning and
    stop with no answer; that is an error the user can fix, not an empty string."""
    try:
        choice = reply["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        raise RadianceError("the server returned no message") from None
    if not text and choice.get("finish_reason") == "length":
        details = ((reply.get("usage") or {}).get("completion_tokens_details") or {})
        spent = details.get("reasoning_tokens")
        on = "most likely on its reasoning"
        if spent:
            on += f" ({spent} reasoning tokens)"
        raise RadianceError(f"the model used all of max_tokens before answering, {on}: "
                            f"raise max_tokens")
    return text


def shape_request(model, image_png, seed, resolution, steps, guidance, ftype, caps):
    """(body, path) for one /generate shape job. `image_png` is the picture's PNG bytes; the
    server reads base64. Checks run only for capabilities the card declares, so a card with no
    capabilities yet passes straight to the server, which has the last word."""
    caps = caps or {}
    body = {"model": model, "image": base64.b64encode(image_png).decode("ascii")}
    s = _seed(seed)
    if s is not None:
        body["seed"] = s
    if steps and int(steps) > 0:
        st = int(steps)
        max_steps = caps.get("shape_max_steps")
        if max_steps and st > int(max_steps):
            raise ValueError(f"this model runs at most {max_steps} steps")
        body["num_inference_steps"] = st
    if resolution and int(resolution) > 0:
        r = int(resolution)
        rng = caps.get("shape_resolutions")
        if rng and not (int(rng[0]) <= r <= int(rng[1])):
            raise ValueError(f"octree_resolution must be {rng[0]}..{rng[1]} on this model")
        body["octree_resolution"] = r
    if guidance and float(guidance) > 0:
        body["guidance_scale"] = float(guidance)
    if ftype:
        offered = caps.get("shape_formats")
        if offered and ftype not in offered:
            raise ValueError(f"type {ftype!r} is not one this model writes: "
                             f"{', '.join(offered)}")
        body["type"] = ftype
    return body, "/generate"


# ---------------------------------------------------------------- HTTP client

class Client:
    """One server's HTTP face: JSON, multipart, bytes, and a job poller. No model, no VRAM."""

    def __init__(self, base_url, timeout=DEFAULT_TIMEOUT):
        self.base = (base_url or "").strip().rstrip("/")
        self.timeout = float(timeout or DEFAULT_TIMEOUT)
        self.sess = requests.Session()

    def _send(self, method, path, timeout=None, **kw):
        if not self.base:
            raise RadianceError("server_url is empty: give http://<host>:<port>")
        try:
            r = self.sess.request(method, self.base + path, timeout=timeout or self.timeout, **kw)
        except requests.ConnectionError as e:
            raise RadianceError(f"cannot reach the radiance server at {self.base}: {e}") from e
        except requests.Timeout as e:
            raise TimeoutError(f"the radiance server at {self.base} did not answer {path} "
                               f"in {timeout or self.timeout:g} s") from e
        return self._check(r)

    @staticmethod
    def _check(r):
        if r.status_code < 400:
            return r
        msg, param = r.text[:400], None
        try:
            data = r.json()
        except ValueError:
            data = None
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            msg, param = err.get("message") or msg, err.get("param")
        elif err:
            msg = str(err)
        raise RadianceError(msg or f"HTTP {r.status_code}", r.status_code, param)

    def get_json(self, path, timeout=None):
        return self._send("GET", path, timeout).json()

    def get_bytes(self, path, timeout=None):
        return self._send("GET", path, timeout).content

    def post_json(self, path, body):
        return self._send("POST", path, json=body).json()

    def post_form(self, path, fields, files):
        return self._send("POST", path, data=fields, files=files).json()

    def post_json_bytes(self, path, body):
        """POST JSON, return the raw body (speech answers with audio bytes)."""
        return self._send("POST", path, json=body).content

    def delete(self, path):
        return self._send("DELETE", path, timeout=30)

    def models(self) -> list[dict]:
        return list(self.get_json("/v1/models", timeout=MODELS_TIMEOUT).get("data") or [])

    @staticmethod
    def images_b64(reply) -> list[bytes]:
        out = [base64.b64decode(item["b64_json"])
               for item in (reply or {}).get("data", []) if item.get("b64_json")]
        if not out:
            raise RadianceError("the server returned no picture")
        return out

    def poll_job(self, path, fetch=None, timeout=None, interval=3.0, on_progress=None):
        """Poll a {status, progress} job until it is done. `fetch` is injectable for tests;
        `on_progress(progress, job)` may raise to stop (the node cancels the job then)."""
        limit = float(timeout) if timeout else self.timeout
        deadline = time.time() + limit
        while True:
            job = fetch() if fetch else self.get_json(path, timeout=60)
            status = job.get("status")
            prog = job.get("progress")
            if on_progress:
                on_progress(float(prog) if isinstance(prog, (int, float)) else None, job)
            if status == "completed":
                return job
            if status in ("failed", "cancelled"):
                err = job.get("error")
                msg = err.get("message", "") if isinstance(err, dict) else str(err or "")
                raise RadianceError(f"the job {status}: {msg or 'no reason given'}",
                                    param=job.get("err_code"))
            if time.time() > deadline:
                raise TimeoutError(f"the job is still {status} after {int(limit)} s")
            time.sleep(interval)


# ---------------------------------------------------------------- job progress
# What the video node shows while it polls a job, and the order rule for numbered inputs.

def leading(items, prefix):
    """The number of connected inputs at the front of `items`; a gap is refused, since the
    input's number is the reference's number in the request."""
    n = 0
    while n < len(items) and items[n] is not None:
        n += 1
    for i in range(n, len(items)):
        if items[i] is not None:
            raise ValueError(f"{prefix}_{i + 1} is connected but {prefix}_{n + 1} is not: "
                             "fill the inputs in order")
    return n


def fmt_secs(s):
    """Whole seconds, or minutes and seconds from 90 s up."""
    s = int(max(0.0, float(s)) + 0.5)
    return f"{s}s" if s < 90 else f"{s // 60}m {s % 60:02d}s"


class Pace:
    """Seconds a step, measured from the job's steps_done between polls. A poll every 3 s sees a
    longer step as a single increment, so the time between two polls is not a step's time: the
    rate is taken over at least two steps, then smoothed so it follows a change of pace."""

    def __init__(self):
        self.t = None
        self.done = None
        self.sps = None

    def update(self, job, now):
        done = job.get("steps_done")
        if not isinstance(done, int):
            return self.sps
        if self.t is None:
            if done > 0:  # from the first finished step, so the encoders' time is not a step's
                self.t, self.done = now, done
        elif done - self.done >= 2:
            rate = (now - self.t) / (done - self.done)
            if rate > 0:
                self.sps = rate if self.sps is None else 0.4 * rate + 0.6 * self.sps
            self.t, self.done = now, done
        return self.sps


def progress_line(job, elapsed, sps):
    """The console line for a poll: progress, steps, pace, time left and time taken."""
    if job.get("status") == "queued":
        return f"queued, elapsed {fmt_secs(elapsed)}"
    p = job.get("progress")
    p = float(p) if isinstance(p, (int, float)) else 0.0
    parts = [f"{p:.0f}%"]
    done, total = job.get("steps_done"), job.get("steps_total")
    steps = isinstance(done, int) and isinstance(total, int) and total > 0
    if steps:
        parts.append(f"step {done}/{total}")
    if sps:
        parts.append(f"{sps:.1f} s/step")
    if steps and sps and 0 < done < total:
        parts.append(f"eta ~{fmt_secs((total - done) * sps)} and the decode")
    elif steps and done == total:
        parts.append("decoding")
    parts.append(f"elapsed {fmt_secs(elapsed)}")
    return ", ".join(parts)


# ---------------------------------------------------------------- media converters
# numpy + PIL only; a torch tensor is accepted on the way in and returned on the way out when
# torch is importable (inside ComfyUI it always is), so these run and are tested without torch.

def _as_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _to_comfy(arr):
    """A float32 numpy array as a torch tensor when torch exists (ComfyUI), else unchanged."""
    try:
        import torch
    except ImportError:
        return arr
    return torch.from_numpy(np.ascontiguousarray(arr))


def png_from_image_tensor(image) -> bytes:
    """The first frame of a ComfyUI IMAGE [B, H, W, C] (0..1) as RGB PNG bytes."""
    arr = _as_numpy(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"expected an IMAGE [B, H, W, C], got shape {tuple(arr.shape)}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    arr = (np.clip(arr[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def image_tensor_from_png(raw: bytes):
    """PNG/JPEG/WEBP bytes as a ComfyUI IMAGE [1, H, W, 3] float32 in 0..1. A transparent
    background is composited on white."""
    im = Image.open(io.BytesIO(raw))
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        im = bg
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return _to_comfy(arr[None, ...])


def mask_png(mask, size=None) -> bytes:
    """A ComfyUI MASK ([B, H, W] or [H, W], 1 = repaint) as the PNG radiance reads: it repaints
    where the mask is transparent, so alpha = (1 - mask) * 255. `size` (w, h) resizes it to the
    reference picture, which the server requires."""
    arr = _as_numpy(mask)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"expected a MASK [B, H, W], got shape {tuple(arr.shape)}")
    alpha = ((1.0 - np.clip(arr, 0.0, 1.0)) * 255.0 + 0.5).astype(np.uint8)
    a = Image.fromarray(alpha, "L")
    if size and a.size != tuple(size):
        a = a.resize(tuple(size), Image.NEAREST)
    im = Image.new("RGBA", a.size, (255, 255, 255, 255))
    im.putalpha(a)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def rgba_png(image, mask=None) -> bytes:
    """The first frame of a ComfyUI IMAGE [B, H, W, C] (0..1) as an RGBA PNG for the shape
    routes. A fourth channel is the alpha; otherwise an optional MASK (1 = cut away, as
    LoadImage outputs it) becomes alpha = 1 - mask, resized to the picture when their sizes
    differ; with neither, the PNG is opaque."""
    arr = _as_numpy(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"expected an IMAGE [B, H, W, C] with 3 or 4 channels, "
                         f"got shape {tuple(arr.shape)}")
    rgb = (np.clip(arr[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if arr.shape[-1] == 4:
        alpha = (np.clip(arr[..., 3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    elif mask is not None:
        m = _as_numpy(mask)
        if m.ndim == 3:
            m = m[0]
        if m.ndim != 2:
            raise ValueError(f"expected a MASK [B, H, W], got shape {tuple(m.shape)}")
        alpha = ((1.0 - np.clip(m, 0.0, 1.0)) * 255.0 + 0.5).astype(np.uint8)
        if alpha.shape != (rgb.shape[0], rgb.shape[1]):
            a = Image.fromarray(alpha, "L").resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)
            alpha = np.asarray(a)
    else:
        alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    im = Image.fromarray(rgb, "RGB").convert("RGBA")
    im.putalpha(Image.fromarray(alpha, "L"))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def audio_from_wav(raw: bytes) -> dict:
    """WAV bytes (8/16/32-bit PCM) as a ComfyUI AUDIO {'waveform': [1, C, N], 'sample_rate'}."""
    with wave.open(io.BytesIO(raw), "rb") as w:
        ch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        frames = w.readframes(w.getnframes())
    if width == 1:
        x = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise RadianceError(f"the server sent {8 * width}-bit WAV, which this node cannot read")
    wf = x.reshape(-1, ch).T[None, ...]  # [1, C, N]
    return {"waveform": _to_comfy(np.ascontiguousarray(wf)), "sample_rate": rate}
