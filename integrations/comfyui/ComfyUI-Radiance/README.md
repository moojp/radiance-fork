# ComfyUI-Radiance

Four ComfyUI nodes, one per kind of output, that run any model a radiance server serves:
**Radiance Image**, **Radiance Video**, **Radiance Speech & Music** and **Radiance Text**. The
nodes are HTTP clients of the server's OpenAI-style routes (`/v1/images/generations` and
`/v1/images/edits`, `/v1/videos`, `/v1/audio/speech`, `/v1/chat/completions`). The model runs in
the radiance server process, on the same machine or another one; nothing is loaded into
ComfyUI's process, and the nodes hold no model and no VRAM.

Nothing here is written for one model. Each node reads the model list and each model's limits
(sizes, steps, edit and mask support, samplers) from the server's `GET /v1/models`, checks only
what a model's card declares, and leaves the rest to the server, which answers a request it will
not run with a precise message. A model added to the server needs no change here.

Written against radiance 2.9.0 and ComfyUI 0.42.0.

## Install

Copy this folder into `ComfyUI/custom_nodes/`, or `git clone` the repository that holds it into
`ComfyUI/custom_nodes/`, and restart ComfyUI. To update, replace the folder (or `git pull` in it)
and restart again. The nodes need nothing beyond what ComfyUI ships: `requests`, `numpy`,
`Pillow` and `torch`. There is no `pip install` step.

The nodes appear under `image/radiance`, `video/radiance`, `audio/radiance` and
`text/radiance`. Each node's description (the **?** in its header) summarizes its inputs.

## The server

    # radiance.yaml
    server:
      host: 0.0.0.0
      port: 8000
    models:
      qwen-image:
        model: /path/to/qwen-image.rad

    radiance --config radiance.yaml

Run radiance with its HTTP server where ComfyUI can reach it. `host` defaults to `127.0.0.1`,
which is enough when ComfyUI runs on the same machine; `host: 0.0.0.0` makes the server
reachable from other machines. Set each node's `server_url` to the server's address,
`http://<host>:<port>`. The nodes' default is `http://127.0.0.1:8084`, while radiance listens on
port 8000 unless `server.port` says otherwise, so check it.

The nodes send no API key, so they drive a server without `api-key`, which takes any request:
keep that server on a trusted network.

The model and adapter lists come through ComfyUI: the page asks ComfyUI's own routes
`/radiance/models` and `/radiance/loras`, and ComfyUI asks the server (`GET /v1/models`,
`GET /v1/loras?model=ID`). So `server_url` is the server's address as seen from the ComfyUI
host, the same one the nodes use when they run, and the server needs no CORS setting.
Reading the model list does not load a cold model. When the ComfyUI host cannot reach the
server, the list keeps what it had, and a workflow queued through ComfyUI's API with any model id
still runs: the nodes accept every model name and let the server judge it.

### A server with several models

A radiance server with several entries under `models:` loads each one on demand:

- A request for a model that is not loaded makes the server load it, and that can park or
  unload other models to free their cards. Queue one render at a time, so that two jobs on
  different models do not make the server swap them back and forth.
- `GET /v1/loras` needs `?model=ID` on such a server; without it the server answers 400 and asks
  for a model. The **list adapters** button always names the selected model.
- Listing adapters loads no model when the server can answer from its configuration: the
  model's entry has `lora-dir` or `lora`, and its capabilities are known (declared, cached or
  from an earlier load). For any other model that is not loaded, **list adapters** makes the
  server load it, as a request for work would, and that can park or unload other models. The
  list route waits 8 seconds for the server, less than a load takes, so the button then reports
  that the server did not answer.
- A model that has never loaded may list no capabilities. It is still offered, after the models
  that declare the node's kind, and the node then leaves every check to the server. A
  `capabilities:` mapping on the model's entry, or `server.capabilities-cache`, gives a cold card
  its capabilities (see radiance's `docs/MULTIMODEL.md`).

## Adapters (LoRAs)

The image and video nodes take adapters in `lora`: `name` or `name:strength`, comma-separated,
strength 1 when none is given. The server decides which adapters a model offers:

- Give the model's entry `lora-dir:`, a folder of `.safetensors` files. The file name without
  `.safetensors` is the adapter's name, and **list adapters** shows them.
- Adapter slots are sized when the model loads, for rank 64 by default. A file of a higher rank
  needs `max-lora-rank:` on the entry, and `max-loras:` sets how many slots there are. Slots take
  VRAM for as long as the model is loaded, more with a higher rank: two rank-80 slots on
  Qwen-Image 2.1 hold about 0.8 GiB a card.
- Files in diffusers/PEFT, ComfyUI and kohya layouts all load. An adapter only fits the model
  family it was trained for.

Tested on radiance 2.9.0 with seven image models: Qwen-Image 2.1, Qwen-Image 2.1 Turbo, a
Qwen-Image 2.1 finetune, FLUX.3 klein and klein base, Krea 2 Turbo and Krea 2 Raw. The adapters
ranged from rank 32 to 512 and covered all three file layouts. Every one bound all of its modules
and changed the picture the way its card describes, at the same seed. The video node passes
adapters the same way, but that is not verified: on 32 GB cards, MiniMax-H3 and LTX-2.5 left no
room for an adapter slot, and the server refused to load them with one.

## The nodes

Every node takes:

- `server_url`: the radiance server, `http://<host>:<port>`. Default `http://127.0.0.1:8084`.
- `model`: a model the server serves. The list is filled from the server: first the models whose
  capabilities serve this node, then the ones whose capabilities are not known yet. The default
  shown before the list arrives is only a placeholder (`qwen-image-turbo`, `minimax-h3`,
  `breeze-tts2-clone`, `qwen4-35b-a3b`). A saved workflow keeps its model even when the server
  no longer lists it; the server then answers with its own refusal.
- `timeout` (advanced): seconds to wait for the server, 30 to 7200, default 1800. For a video
  this bounds the whole job.

Buttons, which are not saved with the workflow:

- **refresh model list**: fetches the list again.
- **model info**: shows the selected model's capabilities as the server reports them, or says
  that they are not known until the model loads.
- **list adapters** (image and video only): asks `GET /v1/loras?model=<model>` and shows the
  adapter names, or the server's own message when it has none.

A refused request, a failed job or an unreachable server stops the node with the server's
message.

Each node is an output node, so it runs on its own: a workflow of a single Radiance node is
valid, and a node whose outputs are not connected still runs. No Save node is needed. The video
and the WAV are saved under `radiance/` in ComfyUI's output folder; the text shows on the node;
pictures go to the node's preview only, so connect a Save Image node to keep them.

### Radiance Image

Makes pictures with `POST /v1/images/generations`, or edits them with `POST /v1/images/edits`
when `image_1` is connected.

| input | meaning | default |
|---|---|---|
| `prompt` | what to draw | empty (refused: a prompt is required) |
| `size` | `WIDTHxHEIGHT` or `auto` (the model's own) | `1024x1024` |
| `n` | pictures in one request, 1 to 16 | 1 |
| `seed` | 0 to 2^53 - 1 | 1234 |
| `negative` | the negative prompt | empty: none |
| `cfg` | true cfg scale, 0 to 30 | 0: the model's own guidance |
| `steps` | 0 to 200 | 0: the model's own |
| `output_format` | `png`, `jpeg` or `webp` | `png` |
| `background` (advanced) | `auto`, `transparent` or `opaque` | `auto` |
| `lora` (advanced) | adapters: `name` or `name:strength`, comma-separated | empty: none |
| `image_1` to `image_4` | pictures to edit or reference, filled in order | none: generation |
| `mask` | the area of `image_1` to repaint | none |

The size is adjusted to the selected model's declared law before it is sent: each side down to a
multiple of `image_size_multiple` (a side below one step rounds up to it), then the whole picture
scaled under `image_max_output_pixels`. The node's title shows the size the request will carry,
such as `Radiance Image — 1000x1000 → 992x992`.

`n` above the model's `image_max_batch`, more pictures than `image_max_ref_images`, an edit on a
model without `image_edit` and a transparent background on a model without `image_transparent`
are refused before anything is sent. A gap in the picture inputs (`image_3` without `image_2`) is
refused too.

The mask follows ComfyUI's convention, 1 for the area to repaint, and is converted for the
server, which repaints where its mask is transparent. It needs `image_1` and a model with
`image_edit_mask`, and it makes the request `image_1`'s size, since the server requires the mask
to match that picture.

Outputs: `image`, the pictures as one `IMAGE` batch (a reply with pictures of different sizes is
refused: ask for `n` 1), and `info`, a JSON string with the model, the size and route requested,
and the seed and size the server reports.

### Radiance Video

Renders a clip with `POST /v1/videos` and polls the job until it is done.

| input | meaning | default |
|---|---|---|
| `prompt` | what happens | empty (refused: a prompt is required) |
| `size` | `WIDTHxHEIGHT` or `auto`, sent as typed | `1024x576` |
| `seconds` | 0 to 120 | 0: the model's own |
| `seed` | 0 to 2^53 - 1 | 1234 |
| `steps` | 0 to 200 | 0: the model's own |
| `sampler` | `euler`, `res_multistep` or `unipc` | empty: the model's own |
| `shift` | the video schedule's shift, 0 to 100 | 0: the model's own |
| `audio_shift` | the soundtrack schedule's shift, 0 to 100 | 0: the model's own |
| `negative` (advanced) | the negative prompt | empty: none |
| `task` | `auto`, `t2va`, `i2va`, `l2va`, `fl2va` or `ref2va` | `auto` |
| `lora` (advanced) | adapters: `name` or `name:strength`, comma-separated | empty: none |
| `first_frame`, `last_frame` | pictures to pin as the first or last frame | none |
| `ref_image_1` to `ref_image_3` | reference pictures, filled in order | none |

`auto` picks the task from what is connected: `ref2va` with a reference picture, `fl2va` with both
frames, `i2va` with a first frame, `l2va` with a last frame, `t2va` with none. Video cards declare
no size law, so the title shows the typed size and the server applies its own.

A sampler the model does not offer is refused, unless the model offers exactly one, which is then
used. `shift` and `audio_shift` are sent only to a model whose card declares them. Pinned frames
need `video_keyframes`, and reference pictures `video_max_ref_images`.

`negative` is sent only to a model whose card declares `video_negative_prompt`. Radiance 2.9.0
cards do not declare it, so for now the node refuses a video negative prompt unless the model's
card lists no capabilities.

While the job runs the node drives ComfyUI's progress bar and prints a console line for each
finished step. Cancelling the run, a failed job or a timeout cancels the server's job
(`DELETE /v1/videos/<id>`), which frees its GPU.

Outputs: `video`, the clip as a `VIDEO`; `file`, its path under `radiance/` in ComfyUI's output
folder; and `job id`, the server's job id (`GET /v1/videos/<id>`).

### Radiance Shape (3-D)

`RadianceShape` posts one picture to the server's `POST /generate` (Hunyuan3D-2) and gets a
mesh file back: `glb`, `obj`, `ply` or `stl`. The picture's alpha channel marks the object —
connect `LoadImage`'s mask output (its second output, `1 = cut away`) or use a picture that
already has one; an opaque picture is taken whole (the server does not remove backgrounds).
`octree_resolution` (0 = the model's own, 256), `steps` (0 = its own, 50) and `guidance`
(0 = its own, 5.0) are read from the server's `shape_max_steps`, `shape_resolutions` and
`shape_formats` capabilities when the card declares them. The request blocks until the mesh
is finished — there is no progress feed on this route — and a cancelled run's closed
connection cancels the server's job. The mesh is saved under `radiance/` in the output folder
and previewed in the node; its `mesh` output (a `File3D`) feeds ComfyUI's own `SaveGLB`,
`Preview 3D (Advanced)` and `Get3DComponents`. Texturing and text-to-shape are not served by
the route and are not offered here.

### Radiance Speech & Music

Speaks a text or sings lyrics with `POST /v1/audio/speech` and returns the WAV.

| input | meaning | default |
|---|---|---|
| `input` | the text to speak, or the lyrics | empty (refused: an input is required) |
| `voice` | a voice the model offers (`GET /v1/audio/voices`) | empty: the model's own |
| `instructions` | the direction, such as a song's style | empty: none |
| `speed` | 0.25 to 4 | 1: the model's own tempo, not sent |
| `duration` | seconds, 0 to 600 | 0: the model's own |
| `seed` | 0 to 2^53 - 1 | 1234 |

Some models keep their own tempo and refuse any speed but 1.

Output: `audio`, an `AUDIO`. The WAV is also saved under `radiance/` in ComfyUI's output folder.

### Radiance Text

Answers a prompt with `POST /v1/chat/completions`.

| input | meaning | default |
|---|---|---|
| `prompt` | the user message | empty (refused: a prompt is required) |
| `system_prompt` | the system message | empty: none |
| `max_tokens` | 16 to 32768 | 1024 |
| `temperature` (advanced) | -1 to 2 | -1: below 0 means the model's own |

Outputs: `text`, the reply, and `usage`, the reply's token usage as JSON.

## Model notes

These hold for radiance 2.9.0 and come from the server's own rules, not from any one model:

- A model that runs a fixed number of steps (its card declares `image_fixed_steps`) refuses any
  other step count. Leave `steps` at 0; the node sends nothing for steps equal to the fixed count.
- A model that is not guided by default, as guidance-distilled models are, reports
  `image_negative_prompt: false`, and the node refuses a negative prompt for it.
- `cfg` above 0 needs a negative prompt.
- Prompt weighting such as `(word:1.2)` is not interpreted: the text goes to the model as written.
- A mask marks the area to repaint, in ComfyUI's convention, and is converted for the server.
- A model that has never loaded may list no capabilities; the node then checks nothing and the
  server has the last word.

## Not covered or not verified

- Adapters on the video models: passed to the server like the image ones, not verified (see
  [Adapters](#adapters-loras)).

## Tests

The client, the size law, the request builders and the media converters are plain Python and are
tested without ComfyUI:

    python3 -m unittest discover -s tests

The node classes in `nodes.py` import ComfyUI and are exercised inside ComfyUI only.
