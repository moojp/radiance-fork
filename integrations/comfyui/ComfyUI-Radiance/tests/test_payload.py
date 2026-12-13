import base64, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_client import (RadianceError, chat_request, chat_text, image_request,
                           shape_request, speech_request, video_request)

IMG_CAPS = {"image_generation": True, "image_edit": True, "image_edit_mask": True,
            "image_max_batch": 16, "image_max_ref_images": 3,
            "image_max_output_pixels": 4300800, "image_size_multiple": 32,
            "image_fixed_steps": 8, "image_negative_prompt": False}
VID_CAPS = {"video_generation": True, "video_min_frames": 9, "video_max_frames": 121,
            "video_frame_step": 24, "video_fps_num": 24, "video_fps_den": 1,
            "video_image_cond": True, "video_keyframes": True, "video_max_ref_images": 9,
            "video_samplers": ["euler", "res_multistep"], "video_shift": 12.0,
            "video_audio_shift": 3.0}
PNG = ("a.png", b"\x89PNG", "image/png")


class TestImageRequest(unittest.TestCase):
    def test_plain_generation(self):
        body, files, path = image_request("qwen-image", "a lighthouse", "1024x1024", 1, 7,
                                          "", 0.0, 0, "", IMG_CAPS, refs=[])
        self.assertEqual(path, "/v1/images/generations")
        self.assertIsNone(files)
        # n=1 and steps=0 are the defaults: not sent
        self.assertEqual(body, {"model": "qwen-image", "prompt": "a lighthouse",
                                "size": "1024x1024", "seed": 7})

    def test_batch_sent_when_above_one(self):
        body, _, _ = image_request("q", "p", "auto", 4, None, "", 0.0, 0, "", IMG_CAPS, [])
        self.assertEqual(body["n"], 4)

    def test_size_snapped_to_the_model_grid(self):
        body, _, _ = image_request("q", "p", "1000x1000", 1, None, "", 0.0, 0, "", IMG_CAPS, [])
        self.assertEqual(body["size"], "992x992")
        self.assertNotIn("seed", body)  # None means "let the server draw one"

    def test_negative_seed_means_server_draws(self):
        body, _, _ = image_request("q", "p", "auto", 1, -1, "", 0.0, 0, "", IMG_CAPS, [])
        self.assertNotIn("seed", body)

    def test_auto_size_passes_through(self):
        body, _, _ = image_request("q", "p", "auto", 1, None, "", 0.0, 0, "", IMG_CAPS, [])
        self.assertEqual(body["size"], "auto")

    def test_negative_and_cfg(self):
        caps = dict(IMG_CAPS, image_negative_prompt=True)
        body, _, _ = image_request("q", "p", "1024x1024", 1, None, "blurry", 3.5, 0, "", caps, [])
        self.assertEqual(body["negative_prompt"], "blurry")
        self.assertEqual(body["true_cfg_scale"], 3.5)
        self.assertNotIn("guidance_scale", body)

    def test_negative_refused_on_a_distilled_model(self):
        with self.assertRaises(ValueError) as cm:
            image_request("q", "p", "auto", 1, None, "blurry", 0.0, 0, "", IMG_CAPS, [])
        self.assertIn("guidance-distilled", str(cm.exception))

    def test_cfg_without_negative_is_refused_locally(self):
        with self.assertRaises(ValueError) as cm:
            image_request("q", "p", "1024x1024", 1, None, "", 4.0, 0, "", IMG_CAPS, [])
        self.assertIn("guidance needs a negative_prompt", str(cm.exception))

    def test_fixed_steps_not_sent(self):
        body, _, _ = image_request("q", "p", "1024x1024", 1, None, "", 0.0, 8, "", IMG_CAPS, [])
        self.assertNotIn("num_inference_steps", body)  # equals image_fixed_steps

    def test_steps_sent_when_model_takes_them(self):
        caps = {k: v for k, v in IMG_CAPS.items() if k != "image_fixed_steps"}
        body, _, _ = image_request("q", "p", "1024x1024", 1, None, "", 0.0, 20, "", caps, [])
        self.assertEqual(body["num_inference_steps"], 20)

    def test_steps_wrong_for_fixed_model_raises(self):
        with self.assertRaises(ValueError) as cm:
            image_request("q", "p", "1024x1024", 1, None, "", 0.0, 30, "", IMG_CAPS, [])
        self.assertIn("8", str(cm.exception))

    def test_over_batch_raises(self):
        with self.assertRaises(ValueError):
            image_request("q", "p", "1024x1024", 99, None, "", 0.0, 0, "", IMG_CAPS, [])

    def test_edit_route_and_files(self):
        body, files, path = image_request("q", "p", "1024x1024", 1, None, "", 0.0, 0,
                                          "style/ink", IMG_CAPS, [PNG])
        self.assertEqual(path, "/v1/images/edits")
        self.assertEqual(files, [("image", PNG)])
        self.assertEqual(body["loras"], ["style/ink"])

    def test_loras_split_on_commas(self):
        body, _, _ = image_request("q", "p", "auto", 1, None, "", 0.0, 0,
                                   " a , b:0.5,, ", IMG_CAPS, [])
        self.assertEqual(body["loras"], ["a", "b:0.5"])

    def test_many_refs_use_image_brackets(self):
        refs = [("a.png", b"1", "image/png"), ("b.png", b"2", "image/png")]
        _, files, _ = image_request("q", "p", "auto", 1, None, "", 0.0, 0, "", IMG_CAPS, refs)
        self.assertEqual([f[0] for f in files], ["image[]", "image[]"])

    def test_too_many_refs_raises(self):
        with self.assertRaises(ValueError) as cm:
            image_request("q", "p", "auto", 1, None, "", 0.0, 0, "", IMG_CAPS, [PNG] * 4)
        self.assertIn("3", str(cm.exception))

    def test_mask_goes_with_edit(self):
        body, files, _ = image_request("q", "p", "auto", 1, None, "", 0.0, 0, "",
                                       IMG_CAPS, [PNG], mask=("m.png", b"2", "image/png"))
        self.assertEqual([f[0] for f in files], ["image", "mask"])
        self.assertEqual(body["prompt"], "p")

    def test_mask_without_a_picture_raises(self):
        with self.assertRaises(ValueError) as cm:
            image_request("q", "p", "auto", 1, None, "", 0.0, 0, "", IMG_CAPS, [],
                          mask=("m.png", b"2", "image/png"))
        self.assertIn("image_1", str(cm.exception))

    def test_mask_on_a_model_without_it_raises(self):
        caps = {k: v for k, v in IMG_CAPS.items() if k != "image_edit_mask"}
        with self.assertRaises(ValueError) as cm:
            image_request("q", "p", "auto", 1, None, "", 0.0, 0, "", caps,
                          [PNG], mask=("m", b"2", "image/png"))
        self.assertIn("mask", str(cm.exception))

    def test_edit_on_a_model_without_it_raises(self):
        caps = {k: v for k, v in IMG_CAPS.items() if k != "image_edit"}
        with self.assertRaises(ValueError) as cm:
            image_request("q", "p", "auto", 1, None, "", 0.0, 0, "", caps, [PNG])
        self.assertIn("edits", str(cm.exception))

    def test_capability_less_card_skips_every_local_check(self):
        # A model that has not loaded yet reports no capabilities: the server decides.
        body, files, path = image_request("cold", "p", "1500x1500", 4, None, "x", 3.0, 30,
                                          "", {}, [PNG] * 5, mask=("m", b"2", "image/png"))
        self.assertEqual(path, "/v1/images/edits")
        self.assertEqual(body["size"], "1500x1500")
        self.assertEqual(body["num_inference_steps"], 30)
        self.assertEqual(len(files), 6)

    def test_output_format_and_background(self):
        body, _, _ = image_request("q", "p", "auto", 1, None, "", 0.0, 0, "",
                                   dict(IMG_CAPS, image_transparent=True), [],
                                   output_format="webp", background="transparent")
        self.assertEqual(body["output_format"], "webp")
        self.assertEqual(body["background"], "transparent")

    def test_background_auto_not_sent(self):
        body, _, _ = image_request("q", "p", "auto", 1, None, "", 0.0, 0, "", IMG_CAPS, [],
                                   background="auto")
        self.assertNotIn("background", body)

    def test_transparent_needs_the_capability(self):
        with self.assertRaises(ValueError):
            image_request("q", "p", "auto", 1, None, "", 0.0, 0, "", IMG_CAPS, [],
                          background="transparent")

    def test_empty_prompt_raises(self):
        with self.assertRaises(ValueError):
            image_request("q", "   ", "auto", 1, None, "", 0.0, 0, "", IMG_CAPS, [])


class TestVideoRequest(unittest.TestCase):
    def test_t2va_json(self):
        body, files, path = video_request("minimax-h3", "waves", "1344x768", 5.0, None, 25,
                                          "euler", 12.0, 3.0, "", "", VID_CAPS, [])
        self.assertEqual(path, "/v1/videos")
        self.assertIsNone(files)
        self.assertEqual(body, {"model": "minimax-h3", "task": "t2va", "prompt": "waves",
                                "size": "1344x768", "seconds": 5.0,
                                "num_inference_steps": 25, "sampler": "euler",
                                "shift": 12.0, "audio_shift": 3.0})

    def test_zero_seconds_omitted(self):
        body, _, _ = video_request("m", "p", "1344x768", 0, None, 0, "", 0, 0, "", "",
                                   VID_CAPS, [])
        self.assertNotIn("seconds", body)  # 0 = the model's own default length

    def test_keyframe_becomes_multipart_first_frame(self):
        body, files, _ = video_request("m", "p", "1344x768", 5.0, None, 0, "", 0, 0, "", "",
                                       VID_CAPS, [], first_frame=("f.png", b"1", "image/png"))
        self.assertEqual(body["task"], "i2va")
        self.assertEqual(files, [("first_frame", ("f.png", b"1", "image/png"))])

    def test_first_and_last_frame_is_fl2va(self):
        body, files, _ = video_request("m", "p", "auto", 0, None, 0, "", 0, 0, "", "",
                                       VID_CAPS, [], first_frame=PNG, last_frame=PNG)
        self.assertEqual(body["task"], "fl2va")
        self.assertEqual([f[0] for f in files], ["first_frame", "last_frame"])

    def test_keyframes_need_a_model_that_takes_them(self):
        caps = {k: v for k, v in VID_CAPS.items() if k != "video_keyframes"}
        with self.assertRaises(ValueError):
            video_request("m", "p", "1344x768", 5.0, None, 0, "", 0, 0, "", "", caps, [],
                          first_frame=("f.png", b"1", "image/png"))

    def test_ref_images_become_ref_image_n(self):
        refs = [(f"a{i}.png", b"x", "image/png") for i in range(3)]
        body, files, _ = video_request("m", "p", "1344x768", 5.0, None, 0, "", 0, 0, "", "",
                                       VID_CAPS, refs, task="ref2va")
        self.assertEqual(body["task"], "ref2va")
        self.assertEqual([f[0] for f in files], ["ref_image_1", "ref_image_2", "ref_image_3"])

    def test_refs_without_task_default_to_ref2va(self):
        body, _, _ = video_request("m", "p", "auto", 0, None, 0, "", 0, 0, "", "",
                                   VID_CAPS, [PNG], task="auto")
        self.assertEqual(body["task"], "ref2va")

    def test_too_many_ref_images(self):
        with self.assertRaises(ValueError):
            video_request("m", "p", "1344x768", 5.0, None, 0, "", 0, 0, "", "", VID_CAPS,
                          [PNG] * 10, task="ref2va")

    def test_sampler_not_offered_raises(self):
        with self.assertRaises(ValueError) as cm:
            video_request("m", "p", "1344x768", 5.0, None, 0, "dpmpp_2m", 0, 0, "", "",
                          VID_CAPS, [])
        self.assertIn("res_multistep", str(cm.exception))

    def test_negative_prompt_refused_when_unsupported(self):
        with self.assertRaises(ValueError) as cm:
            video_request("m", "p", "1344x768", 5.0, None, 0, "", 0, 0, "", "no text",
                          VID_CAPS, [])
        self.assertIn("guidance-distilled", str(cm.exception))

    def test_unipc_only_model(self):
        caps = dict(VID_CAPS, video_samplers=["unipc"])
        body, _, _ = video_request("m", "p", "1344x768", 5.0, None, 0, "euler", 0, 0, "", "",
                                   caps, [])
        self.assertEqual(body["sampler"], "unipc")  # only one offered: take it

    def test_audio_shift_omitted_without_soundtrack(self):
        caps = {k: v for k, v in VID_CAPS.items() if k != "video_audio_shift"}
        body, _, _ = video_request("m", "p", "1344x768", 5.0, None, 0, "", 12.0, 3.0, "", "",
                                   caps, [])
        self.assertNotIn("audio_shift", body)
        self.assertEqual(body["shift"], 12.0)

    def test_seed_passthrough(self):
        body, _, _ = video_request("m", "p", "1344x768", 5.0, 42, 0, "", 0, 0, "", "",
                                   VID_CAPS, [])
        self.assertEqual(body["seed"], 42)


class TestOtherRequests(unittest.TestCase):
    def test_speech(self):
        body, path = speech_request("breeze-tts2", "hello", "narrator", "", 1.0, 0)
        self.assertEqual(path, "/v1/audio/speech")
        # speed 1.0 is omitted: models with their own tempo refuse any speed field but 1
        self.assertEqual(body, {"model": "breeze-tts2", "input": "hello", "voice": "narrator",
                                "response_format": "wav"})

    def test_speech_speed_sent_when_not_one(self):
        body, _ = speech_request("m", "hi", "", "", 1.25, 0)
        self.assertEqual(body["speed"], 1.25)

    def test_speech_instructions_only_when_given(self):
        body, _ = speech_request("m", "a song about rain", "", "bright, 90 bpm", 1.0, 0)
        self.assertEqual(body["instructions"], "bright, 90 bpm")
        self.assertNotIn("voice", body)

    def test_speech_duration_and_seed(self):
        body, _ = speech_request("m", "p", "", "", 1.0, 12.5, seed=9)
        self.assertEqual(body["duration"], 12.5)
        self.assertEqual(body["seed"], 9)

    def test_speech_empty_input_raises(self):
        with self.assertRaises(ValueError):
            speech_request("m", "  ", "", "", 1.0, 0)

    def test_chat(self):
        body, path = chat_request("qwen4-35b-a3b", "hi", "", 512, -1)
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body, {"model": "qwen4-35b-a3b",
                                "messages": [{"role": "user", "content": "hi"}],
                                "max_tokens": 512})  # temperature < 0 = the model's own

    def test_chat_system_then_user_and_temperature(self):
        body, _ = chat_request("m", "hi", "be brief", 64, 0.2)
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual(body["temperature"], 0.2)


SHAPE_CAPS = {"shape_generation": True, "shape_max_steps": 200,
              "shape_resolutions": [16, 512], "shape_formats": ["glb", "obj", "ply", "stl"]}


class TestShapeRequest(unittest.TestCase):
    def test_minimal_body_is_base64_image_and_model(self):
        body, route = shape_request("hunyuan3d-2", b"\x89PNG", None, 0, 0, 0.0, "", {})
        self.assertEqual(route, "/generate")
        self.assertEqual(body, {"model": "hunyuan3d-2",
                                "image": base64.b64encode(b"\x89PNG").decode("ascii")})

    def test_seed_sent_when_set(self):
        body, _ = shape_request("m", b"p", 7, 0, 0, 0.0, "", {})
        self.assertEqual(body["seed"], 7)

    def test_negative_seed_is_the_server_default(self):
        body, _ = shape_request("m", b"p", -1, 0, 0, 0.0, "", {})
        self.assertNotIn("seed", body)

    def test_steps_checked_only_against_declared_caps(self):
        body, _ = shape_request("m", b"p", None, 0, 50, 0.0, "", {})
        self.assertEqual(body["num_inference_steps"], 50)
        with self.assertRaises(ValueError) as cm:
            shape_request("m", b"p", None, 0, 201, 0.0, "", SHAPE_CAPS)
        self.assertIn("at most 200", str(cm.exception))

    def test_resolution_checked_only_against_declared_caps(self):
        body, _ = shape_request("m", b"p", None, 256, 0, 0.0, "", {})
        self.assertEqual(body["octree_resolution"], 256)
        with self.assertRaises(ValueError) as cm:
            shape_request("m", b"p", None, 513, 0, 0.0, "", SHAPE_CAPS)
        self.assertIn("16..512", str(cm.exception))

    def test_guidance_sent_only_above_zero(self):
        body, _ = shape_request("m", b"p", None, 0, 0, 5.0, "", {})
        self.assertEqual(body["guidance_scale"], 5.0)
        body, _ = shape_request("m", b"p", None, 0, 0, 0.0, "", {})
        self.assertNotIn("guidance_scale", body)

    def test_type_checked_only_against_declared_caps(self):
        body, _ = shape_request("m", b"p", None, 0, 0, 0.0, "stl", {})
        self.assertEqual(body["type"], "stl")
        with self.assertRaises(ValueError) as cm:
            shape_request("m", b"p", None, 0, 0, 0.0, "usdz", SHAPE_CAPS)
        self.assertIn("glb, obj, ply, stl", str(cm.exception))

    def test_capability_less_card_skips_every_local_check(self):
        body, _ = shape_request("m", b"p", None, 4096, 9999, 99.0, "usdz", {})
        self.assertEqual(body["octree_resolution"], 4096)
        self.assertEqual(body["num_inference_steps"], 9999)
        self.assertEqual(body["type"], "usdz")


class TestChatText(unittest.TestCase):
    @staticmethod
    def reply(content, finish="stop", usage=None):
        r = {"choices": [{"finish_reason": finish,
                          "message": {"role": "assistant", "content": content}}]}
        if usage is not None:
            r["usage"] = usage
        return r

    def test_normal_content(self):
        self.assertEqual(chat_text(self.reply("hello")), "hello")

    def test_null_content_with_stop_is_empty(self):
        self.assertEqual(chat_text(self.reply(None)), "")

    def test_empty_content_with_length_raises(self):
        with self.assertRaises(RadianceError) as cm:
            chat_text(self.reply("", finish="length"))
        self.assertIn("max_tokens", str(cm.exception))

    def test_reasoning_token_count_in_message(self):
        usage = {"completion_tokens": 64,
                 "completion_tokens_details": {"reasoning_tokens": 64}}
        with self.assertRaises(RadianceError) as cm:
            chat_text(self.reply(None, finish="length", usage=usage))
        self.assertIn("64", str(cm.exception))
        self.assertIn("reasoning", str(cm.exception))

    def test_missing_message_raises(self):
        for reply in ({}, {"choices": []}, {"choices": [{"finish_reason": "stop"}]}, None):
            with self.assertRaises(RadianceError) as cm:
                chat_text(reply)
            self.assertEqual(str(cm.exception), "the server returned no message")


if __name__ == "__main__":
    unittest.main()
