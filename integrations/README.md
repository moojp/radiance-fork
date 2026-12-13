# Integrations

Clients of the radiance server that run inside other tools.

## comfyui/ComfyUI-Radiance-MiniMax

A ComfyUI node that renders a clip on a radiance server serving MiniMax-H3, over
`POST /v1/videos`, and returns it. The folder is a ComfyUI custom node as it stands: copy it into
`ComfyUI/custom_nodes/`. Its README documents the inputs and the server it expects.

## comfyui/ComfyUI-Radiance

ComfyUI nodes for the generative models a radiance server serves: one node per kind of output
(picture, video, speech and music, text, 3-D shape), each a client of the matching route. The
model list, each model's limits and its adapters are read from the server, so a model the server
gains later needs no new node. The folder is a ComfyUI custom node as it stands: copy it into
`ComfyUI/custom_nodes/`. Its README documents the inputs and the server it expects.
