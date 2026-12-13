"""Radiance: the five ComfyUI node classes (image, video, speech and music, text, 3-D shape).

Each node is a thin HTTP client of a radiance server (/v1/images/*, /v1/videos, /v1/audio/speech,
/v1/chat/completions or /generate): it reads the model's capabilities, builds the request with
the builders in radiance_client.py, sends it through Client, converts the media and saves it.
The model runs in the server process; the nodes hold no model and no VRAM.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import time

import folder_paths
import requests
import torch
from comfy_api.latest import Types, io, ui
from comfy_api.input_impl import VideoFromFile

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:  # outside ComfyUI
    PromptServer = None

from .radiance_client import (LOG, MAX_SEED, Client, Pace, RadianceError, audio_from_wav,
                              caps_of, chat_request, chat_text, image_request,
                              image_tensor_from_png, leading, mask_png, png_from_image_tensor,
                              progress_line, proxy_target, rgba_png, shape_request,
                              speech_request, video_request)

KEEPALIVE_SECONDS = 30.0
POLL_SECONDS = 3.0
SERVER_URL = "http://127.0.0.1:8084"
SAVE_PREFIX = "radiance/Radiance"


# ---------------------------------------------------------------- helpers

def _progress_bar(node_cls):
    """ComfyUI's progress bar for this node over 0..100, or None outside ComfyUI's executor."""
    uid = getattr(getattr(node_cls, "hidden", None), "unique_id", None)
    try:
        from comfy.utils import ProgressBar
        return ProgressBar(100.0, node_id=uid)
    except Exception:
        return None


def _caps(client, model, node):
    """The model's capabilities from the server's /v1/models. A model the server does not list
    goes on with none, so the server answers with its own refusal."""
    caps = caps_of(client.models(), model)
    if caps is None:
        logging.warning(f"[{LOG}] {node}: the server lists no model {model!r}; sending the "
                        "request anyway, the server has the last word")
        return {}
    return caps


def _send(client, path, body, files):
    """POST a builder's request: multipart (list fields as JSON text) when it has files, else
    JSON."""
    if files:
        form = {k: json.dumps(v) if isinstance(v, list) else str(v) for k, v in body.items()}
        return client.post_form(path, form, files)
    return client.post_json(path, body)


def _png_part(name, image):
    return (f"{name}.png", png_from_image_tensor(image), "image/png")


def _save(data, ext):
    """Write `data` under radiance/ in the output folder; (path, file, subfolder)."""
    folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
        SAVE_PREFIX, folder_paths.get_output_directory(), 0, 0)
    file = f"{name}_{counter:05}_.{ext}"
    path = os.path.join(folder, file)
    with open(path, "wb") as f:
        f.write(data)
    return path, file, subfolder


def _server_inputs(default_model):
    return [
        io.String.Input("server_url", default=SERVER_URL,
                        tooltip="the radiance server, http://<host>:<port>"),
        io.Combo.Input("model", options=[default_model], default=default_model,
                       tooltip="a model the server serves (GET /v1/models); the list is "
                               "filled from the server"),
    ]


def _seed_input():
    return io.Int.Input("seed", default=1234, min=0, max=MAX_SEED, step=1,
                        tooltip="up to 2^53 - 1, the largest seed the server holds exactly")


def _lora_input():
    return io.String.Input("lora", default="", advanced=True,
                           tooltip="adapters the server offers (GET /v1/loras?model=ID): "
                                   "name or name:strength, comma-separated")


def _timeout_input():
    return io.Int.Input("timeout", default=1800, min=30, max=7200, step=30, advanced=True,
                        tooltip="seconds to wait for the server")


# ---------------------------------------------------------------- nodes

class RadianceImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        images = [io.Image.Input(f"image_{i}", optional=True,
                                 tooltip="a picture to edit or a reference; fill in order")
                  for i in range(1, 5)]
        return io.Schema(
            node_id="RadianceImage",
            display_name="Radiance Image",
            category="image/radiance",
            is_output_node=True,
            description=(
                "Makes or edits pictures on a radiance server (POST /v1/images/generations, "
                "or /v1/images/edits when image_1 is connected). The node is an HTTP client: "
                "the model runs in the server process and the node holds no VRAM. The model "
                "list and each model's sizes, steps and edit support come from the server. "
                "0 in cfg or steps means the model's own. A mask (1 = repaint) needs image_1 "
                "and makes the request image_1's size."),
            inputs=[
                *_server_inputs("qwen-image-turbo"),
                io.String.Input("prompt", multiline=True, default=""),
                io.String.Input("size", default="1024x1024",
                                tooltip='WIDTHxHEIGHT or "auto"; adjusted to the model\'s '
                                        "declared size law"),
                io.Int.Input("n", default=1, min=1, max=16, step=1,
                             tooltip="pictures in one request"),
                _seed_input(),
                io.String.Input("negative", multiline=True, default="",
                                tooltip="the negative prompt; cfg needs one"),
                io.Float.Input("cfg", default=0.0, min=0.0, max=30.0, step=0.1,
                               tooltip="true cfg scale; 0 = the model's own"),
                io.Int.Input("steps", default=0, min=0, max=200, step=1,
                             tooltip="0 = the model's own"),
                io.Combo.Input("output_format", options=["png", "jpeg", "webp"], default="png"),
                io.Combo.Input("background", options=["auto", "transparent", "opaque"],
                               default="auto", advanced=True),
                _lora_input(),
                *images,
                io.Mask.Input("mask", optional=True,
                              tooltip="the area of image_1 to repaint (1 = repaint)"),
                _timeout_input(),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[
                io.Image.Output("image"),
                io.String.Output("info", tooltip="model, size, seed and route as JSON"),
            ],
        )

    @classmethod
    def validate_inputs(cls, model=None, lora=None):
        """The model list is the server's, filled in by the frontend, so a chosen model is not
        among the schema's options. ComfyUI checks an input against its options only when
        validate_inputs does not take it; the server checks the names."""
        return True

    @classmethod
    def execute(cls, server_url, model, prompt, size, n, seed, negative, cfg, steps,
                output_format, background="auto", lora="", timeout=1800, image_1=None,
                image_2=None, image_3=None, image_4=None, mask=None):
        t0 = time.time()
        client = Client(server_url, timeout)
        caps = _caps(client, model, "RadianceImage")

        images = [image_1, image_2, image_3, image_4]
        refs = [_png_part(f"image_{i + 1}", images[i]) for i in range(leading(images, "image"))]
        mask_part = None
        if mask is not None:
            if image_1 is not None:
                w, h = int(image_1.shape[2]), int(image_1.shape[1])
                mask_part = ("mask.png", mask_png(mask, size=(w, h)), "image/png")
                if str(size).strip().lower() != f"{w}x{h}":
                    logging.info(f"[{LOG}] RadianceImage: size {size} replaced by image_1's "
                                 f"{w}x{h}, since a mask repaints that picture")
                size = f"{w}x{h}"
            else:  # the builder refuses it with the reason
                mask_part = ("mask.png", mask_png(mask), "image/png")

        body, files, path = image_request(model, prompt, size, n, seed, negative, cfg, steps,
                                          lora, caps, refs=refs, mask=mask_part,
                                          output_format=output_format, background=background)
        reply = _send(client, path, body, files)

        tensors = [image_tensor_from_png(raw) for raw in client.images_b64(reply)]
        shapes = {tuple(t.shape[1:]) for t in tensors}
        if len(shapes) > 1:
            raise RadianceError("the server returned pictures of different sizes ("
                                + ", ".join(f"{s[1]}x{s[0]}" for s in sorted(shapes))
                                + "), which one IMAGE batch cannot hold: ask for n=1")
        images_out = torch.cat(tensors, dim=0)

        info = {"model": model, "size": body["size"], "path": path}
        for key in ("seed", "size"):
            if key in (reply or {}):
                info[f"reply_{key}"] = reply[key]
        logging.info(f"[{LOG}] RadianceImage: model={model} size={body['size']} "
                     f"n={len(tensors)} route={path} in {time.time() - t0:.1f}s")
        return io.NodeOutput(images_out, json.dumps(info),
                             ui=ui.PreviewImage(images_out, cls=cls))


class RadianceVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        refs = [io.Image.Input(f"ref_image_{i}", optional=True,
                               tooltip="a reference picture (ref2va); fill in order")
                for i in range(1, 4)]
        return io.Schema(
            node_id="RadianceVideo",
            display_name="Radiance Video",
            category="video/radiance",
            is_output_node=True,
            description=(
                "Renders a clip on a radiance server (POST /v1/videos, then polls the job). "
                "The node is an HTTP client: the model runs in the server process and the "
                "node holds no VRAM. The model list and each model's samplers, keyframe and "
                "reference support come from the server. 0 in seconds, steps, shift or "
                "audio_shift means the model's own; task auto picks it from the connected "
                "pictures. The clip is saved under radiance/ in the output folder; a cancelled "
                "run cancels the server's job."),
            inputs=[
                *_server_inputs("minimax-h3"),
                io.String.Input("prompt", multiline=True, default=""),
                io.String.Input("size", default="1024x576",
                                tooltip='WIDTHxHEIGHT or "auto"; the server applies its size law'),
                io.Float.Input("seconds", default=0.0, min=0.0, max=120.0, step=0.5,
                               tooltip="0 = the model's own"),
                _seed_input(),
                io.Int.Input("steps", default=0, min=0, max=200, step=1,
                             tooltip="0 = the model's own"),
                io.Combo.Input("sampler", options=["", "euler", "res_multistep", "unipc"],
                               default="", tooltip="empty = the model's own"),
                io.Float.Input("shift", default=0.0, min=0.0, max=100.0, step=0.5,
                               tooltip="0 = the model's own"),
                io.Float.Input("audio_shift", default=0.0, min=0.0, max=100.0, step=0.5,
                               tooltip="0 = the model's own"),
                io.String.Input("negative", multiline=True, default="", advanced=True,
                                tooltip="the negative prompt, for models that take one"),
                io.Combo.Input("task", options=["auto", "t2va", "i2va", "l2va", "fl2va",
                                                "ref2va"], default="auto",
                               tooltip="auto picks it from the connected pictures"),
                _lora_input(),
                io.Image.Input("first_frame", optional=True, tooltip="pin the first frame"),
                io.Image.Input("last_frame", optional=True, tooltip="pin the last frame"),
                *refs,
                _timeout_input(),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[
                io.Video.Output("video"),
                io.String.Output("file", tooltip="the saved clip's path in the output folder"),
                io.String.Output("job_id", display_name="job id"),
            ],
        )

    @classmethod
    def validate_inputs(cls, model=None, sampler=None, lora=None):
        """The model and sampler lists are the server's, filled in by the frontend, so a chosen
        value is not among the schema's options. ComfyUI checks an input against its options
        only when validate_inputs does not take it; the server checks the names."""
        return True

    @classmethod
    def execute(cls, server_url, model, prompt, size, seconds, seed, steps, sampler, shift,
                audio_shift, negative="", task="auto", lora="", timeout=1800, first_frame=None,
                last_frame=None, ref_image_1=None, ref_image_2=None, ref_image_3=None):
        t0 = time.time()
        client = Client(server_url, timeout)
        caps = _caps(client, model, "RadianceVideo")

        ref_images = [ref_image_1, ref_image_2, ref_image_3]
        refs = [_png_part(f"ref_image_{i + 1}", ref_images[i])
                for i in range(leading(ref_images, "ref_image"))]
        first = _png_part("first_frame", first_frame) if first_frame is not None else None
        last = _png_part("last_frame", last_frame) if last_frame is not None else None

        body, files, route = video_request(model, prompt, size, seconds, seed, steps, sampler,
                                           shift, audio_shift, lora, negative, caps, refs=refs,
                                           task=task, first_frame=first, last_frame=last)
        bar = _progress_bar(cls)
        if bar is not None:
            bar.update_absolute(0.0)
        logging.info(f"[{LOG}] RadianceVideo: sending the job to {client.base} (model={model}); "
                     f"a server that has to load the model first answers only once it is loaded")
        job_id = _send(client, route, body, files)["id"]
        logging.info(f"[{LOG}] RadianceVideo: job {job_id} queued, model={model} "
                     f"task={body['task']} size={body['size']}")

        import comfy.model_management

        pace = Pace()
        state = {"key": None, "line": 0.0}

        def on_progress(progress, job):
            if progress is not None and bar is not None:
                bar.update_absolute(min(max(progress, 0.0), 100.0))
            # A line when a step finishes or the status changes, and every 30 s otherwise.
            now = time.time()
            sps = pace.update(job, now)
            key = (job.get("status"), job.get("steps_done"))
            if key != state["key"] or now - state["line"] >= KEEPALIVE_SECONDS:
                logging.info(f"[{LOG}] {job_id}: {progress_line(job, now - t0, sps)}")
                state["key"], state["line"] = key, now
            comfy.model_management.throw_exception_if_processing_interrupted()

        try:
            client.poll_job(f"/v1/videos/{job_id}", timeout=timeout, interval=POLL_SECONDS,
                            on_progress=on_progress)
        except BaseException:
            # A failed, timed-out or cancelled wait frees the server's GPU.
            try:
                client.delete(f"/v1/videos/{job_id}")
            except Exception as e:
                logging.warning(f"[{LOG}] {job_id}: could not cancel the job: {e}")
            raise

        data = client.get_bytes(f"/v1/videos/{job_id}/content", timeout=600)
        path, file, subfolder = _save(data, "mp4")
        if bar is not None:
            bar.update_absolute(100.0)
        logging.info(f"[{LOG}] RadianceVideo: model={model} task={body['task']} "
                     f"size={body['size']} job={job_id} file={file} "
                     f"in {time.time() - t0:.1f}s")
        return io.NodeOutput(
            VideoFromFile(path),
            os.path.join(subfolder, file) if subfolder else file,
            job_id,
            ui=ui.PreviewVideo([ui.SavedResult(file, subfolder, io.FolderType.output)]),
        )


class RadianceSpeech(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RadianceSpeech",
            display_name="Radiance Speech & Music",
            category="audio/radiance",
            is_output_node=True,
            description=(
                "Speaks a text or sings lyrics on a radiance server (POST /v1/audio/speech, "
                "WAV). The node is an HTTP client: the model runs in the server process and "
                "the node holds no VRAM. The model list comes from the server. A speed of 1 "
                "and a duration of 0 mean the model's own. The WAV is saved under radiance/ in "
                "the output folder."),
            inputs=[
                *_server_inputs("breeze-tts2-clone"),
                io.String.Input("input", multiline=True, default="",
                                tooltip="the text to speak, or the lyrics"),
                io.String.Input("voice", default="", tooltip="a voice the model offers"),
                io.String.Input("instructions", multiline=True, default="",
                                tooltip="the direction, such as a song's style"),
                io.Float.Input("speed", default=1.0, min=0.25, max=4.0, step=0.05,
                               tooltip="1 = the model's own tempo"),
                io.Float.Input("duration", default=0.0, min=0.0, max=600.0, step=1.0,
                               tooltip="seconds; 0 = the model's own"),
                _seed_input(),
                _timeout_input(),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[io.Audio.Output("audio")],
        )

    @classmethod
    def validate_inputs(cls, model=None):
        """The model list is the server's, filled in by the frontend, so a chosen model is not
        among the schema's options. ComfyUI checks an input against its options only when
        validate_inputs does not take it; the server checks the names."""
        return True

    @classmethod
    def execute(cls, server_url, model, input, voice, instructions, speed, duration, seed,
                timeout=1800):
        t0 = time.time()
        client = Client(server_url, timeout)
        # No capability is checked for speech. The lookup still runs: it fails within seconds
        # on a server that cannot be reached, and warns about a model the server does not list.
        _caps(client, model, "RadianceSpeech")
        body, path = speech_request(model, input, voice, instructions, speed, duration,
                                    seed=seed)
        raw = client.post_json_bytes(path, body)
        audio = audio_from_wav(raw)
        _, file, _ = _save(raw, "wav")
        samples = int(audio["waveform"].shape[-1])
        logging.info(f"[{LOG}] RadianceSpeech: model={model} "
                     f"length={samples / audio['sample_rate']:.1f}s file={file} "
                     f"in {time.time() - t0:.1f}s")
        return io.NodeOutput(audio, ui=ui.PreviewAudio(audio, cls=cls))


class RadianceText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RadianceText",
            display_name="Radiance Text",
            category="text/radiance",
            is_output_node=True,
            description=(
                "Answers a prompt on a radiance server (POST /v1/chat/completions). The node "
                "is an HTTP client: the model runs in the server process and the node holds no "
                "VRAM. The model list comes from the server. A temperature below 0 means the "
                "model's own."),
            inputs=[
                *_server_inputs("qwen4-35b-a3b"),
                io.String.Input("prompt", multiline=True, default=""),
                io.String.Input("system_prompt", multiline=True, default=""),
                io.Int.Input("max_tokens", default=1024, min=16, max=32768, step=16),
                io.Float.Input("temperature", default=-1.0, min=-1.0, max=2.0, step=0.05,
                               advanced=True, tooltip="below 0 = the model's own"),
                _timeout_input(),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[
                io.String.Output("text"),
                io.String.Output("usage", tooltip="the reply's token usage as JSON"),
            ],
        )

    @classmethod
    def validate_inputs(cls, model=None):
        """The model list is the server's, filled in by the frontend, so a chosen model is not
        among the schema's options. ComfyUI checks an input against its options only when
        validate_inputs does not take it; the server checks the names."""
        return True

    @classmethod
    def execute(cls, server_url, model, prompt, system_prompt, max_tokens, temperature=-1.0,
                timeout=1800):
        t0 = time.time()
        client = Client(server_url, timeout)
        # No capability is checked for text. The lookup still runs: it fails within seconds
        # on a server that cannot be reached, and warns about a model the server does not list.
        _caps(client, model, "RadianceText")
        body, path = chat_request(model, prompt, system_prompt, max_tokens, temperature)
        reply = client.post_json(path, body) or {}
        text = chat_text(reply)
        usage = reply.get("usage") or {}
        logging.info(f"[{LOG}] RadianceText: model={model} chars={len(text)} "
                     f"tokens={usage.get('total_tokens', '?')} in {time.time() - t0:.1f}s")
        return io.NodeOutput(text, json.dumps(usage), ui=ui.PreviewText(text))


class RadianceShape(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RadianceShape",
            display_name="Radiance Shape",
            category="3d/radiance",
            is_output_node=True,
            description=(
                "Makes a 3-D mesh from one picture on a radiance server (POST /generate, "
                "Hunyuan3D-2). The node is an HTTP client: the model runs in the server process "
                "and the node holds no VRAM. An alpha channel, or a connected mask (1 = cut "
                "away), marks the object; without one the whole picture is taken. The mesh is "
                "saved under radiance/ in the output folder and shown in the node; 0 in "
                "resolution, steps or guidance means the model's own."),
            inputs=[
                *_server_inputs("hunyuan3d-2"),
                io.Image.Input("image", tooltip="the picture; a cut-out marks the object"),
                io.Mask.Input("mask", optional=True,
                              tooltip="1 = cut away, as LoadImage outputs it"),
                io.Combo.Input("type", options=["glb", "obj", "ply", "stl"], default="glb",
                               tooltip="the mesh file format"),
                _seed_input(),
                io.Int.Input("octree_resolution", default=0, min=0, max=512, step=16,
                             tooltip="0 = the model's own; finer is slower"),
                io.Int.Input("steps", default=0, min=0, max=200, step=1,
                             tooltip="0 = the model's own"),
                io.Float.Input("guidance", default=0.0, min=0.0, max=30.0, step=0.5,
                               tooltip="0 = the model's own"),
                _timeout_input(),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[
                io.File3DAny.Output("mesh"),
                io.String.Output("info", tooltip="model, type, seed and path as JSON"),
            ],
        )

    @classmethod
    def validate_inputs(cls, model=None):
        """The model list is the server's, filled in by the frontend, so a chosen model is not
        among the schema's options. ComfyUI checks an input against its options only when
        validate_inputs does not take it; the server checks the names."""
        return True

    @classmethod
    def execute(cls, server_url, model, image, mask=None, type="glb", seed=1234,
                octree_resolution=0, steps=0, guidance=0.0, timeout=1800):
        t0 = time.time()
        client = Client(server_url, timeout)
        caps = _caps(client, model, "RadianceShape")
        png = rgba_png(image, mask)
        body, route = shape_request(model, png, seed, octree_resolution, steps, guidance,
                                    type, caps)
        logging.info(f"[{LOG}] RadianceShape: model={model} type={type} route={route}; a "
                     f"server that has to load the model first answers only once it is loaded")
        data = client.post_json_bytes(route, body)
        ftype = body.get("type", "glb")
        path, file, subfolder = _save(data, ftype)
        info = {"model": model, "type": ftype, "path": path, "seed": body.get("seed")}
        logging.info(f"[{LOG}] RadianceShape: model={model} type={ftype} bytes={len(data)} "
                     f"file={file} in {time.time() - t0:.1f}s")
        return io.NodeOutput(
            Types.File3D(path),
            json.dumps(info),
            ui=ui.Saved3DModels([ui.SavedResult(file, subfolder, io.FolderType.output)]),
        )


NODE_CLASS_MAPPINGS = {
    "RadianceImage": RadianceImage,
    "RadianceShape": RadianceShape,
    "RadianceVideo": RadianceVideo,
    "RadianceSpeech": RadianceSpeech,
    "RadianceText": RadianceText,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RadianceImage": "Radiance Image",
    "RadianceShape": "Radiance Shape",
    "RadianceVideo": "Radiance Video",
    "RadianceSpeech": "Radiance Speech & Music",
    "RadianceText": "Radiance Text",
}


# ---------------------------------------------------------------- list routes
# The model and adapter lists reach the browser through ComfyUI itself, so server_url is the
# address as seen from the ComfyUI host, and the radiance server needs no CORS setting.

PROXY_TIMEOUT = 8.0


def _proxy_error(status, message):
    return web.json_response({"error": {"message": message}}, status=status)


async def _proxy(kind, request):
    """GET <server_url>/v1/models or /v1/loras?model=ID and hand back its status and body as
    they are; 400 for a request proxy_target refuses, 502 when the server cannot be reached."""
    query = request.rel_url.query
    server_url = query.get("server_url")
    try:
        url = proxy_target(kind, server_url, query.get("model"))
    except ValueError as e:
        return _proxy_error(400, str(e))
    get = functools.partial(requests.get, url, timeout=PROXY_TIMEOUT, allow_redirects=False)
    try:
        r = await asyncio.get_running_loop().run_in_executor(None, get)
    except requests.RequestException as e:
        base = str(server_url).strip().rstrip("/")
        logging.warning(f"[{LOG}] cannot reach {url}: {e}")
        return _proxy_error(502, f"cannot reach the radiance server at {base}: {e}")
    mime = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
    is_json = mime == "application/json" or mime.endswith("+json")
    return web.Response(body=r.content, status=r.status_code,
                        content_type="application/json" if is_json else "text/plain")


if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    @PromptServer.instance.routes.get("/radiance/models")
    async def radiance_models(request):
        return await _proxy("models", request)

    @PromptServer.instance.routes.get("/radiance/loras")
    async def radiance_loras(request):
        return await _proxy("loras", request)
