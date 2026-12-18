import asyncio
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import av
from PIL import Image
from safetensors.torch import load_file, save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import video_studio_range as ranges
import execution

sequence = ranges.sequence
execution.nodes = sequence.core_nodes


class RangeRenderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        cuda = mock.patch.object(torch.cuda, "is_initialized", return_value=False)
        cuda.start()
        self.addCleanup(cuda.stop)
        media = self.root / "audio.wav"
        media.write_bytes(b"approved guide")
        self.audio_path = self.root / "audio.json"
        self.audio = {"schema": "video_studio.audio.v1", "master_path": str(media), "guide_path": str(media), "delivery_path": str(media), "guide_file_sha256": sequence._file_hash(media), "sample_rate": 48000, "sample_count": 180 * 48000, "excerpt_start_sample": 12000, "excerpt_end_sample": 180 * 48000, "approved": True, "performance_mode": "Dance / music sync"}
        sequence._atomic_json(self.audio_path, self.audio)
        first, last = (self.root / name for name in ("first.png", "last.png"))
        Image.new("RGB", (1920, 1088), "red").save(first)
        Image.new("RGB", (1920, 1088), "blue").save(last)
        image_record = lambda path: {"path": str(path), "sha256": sequence._file_hash(path)}
        self.request = {"schema": "video_studio.range_request.v1", "id": "replacement_1", "fps": 24, "width": 1920, "height": 1088, "start_frame": 545, "end_frame": 665, "prompt": "The girl gently lifts the bunny as leaves swirl.", "source_fingerprint": "a" * 64, "base_fingerprint": "b" * 64, "seed": 42, "audio_descriptor_path": str(self.audio_path), "first_frame": image_record(first), "last_frame": image_record(last)}
        self.path = self.root / "range.json"
        sequence._atomic_json(self.path, self.request)

    def _args(self):
        engine = self.root / "decoder.engine"
        engine.write_bytes(b"test-engine")
        decoder = types.SimpleNamespace(iter_decode_frames=lambda *a, **k: None, first_stage_model=types.SimpleNamespace(decoder_runner=types.SimpleNamespace(model_path=str(engine))))
        names = {"diffusion_model": ranges.FAST_MODEL, "text_encoder": "text.safetensors", "reference_vae": "reference_vae.safetensors"}
        files = []
        for role, name in names.items():
            path = self.root / name
            path.write_bytes(role.encode())
            files.append({"role": role, "path": str(path), "sha256": sequence._file_hash(path)})
        provenance = {"schema": "video_studio.fasth3_range_models.v1", "files": files, "vsa": dict(ranges.VSA_SETTINGS)}
        model = types.SimpleNamespace(get_wrappers=lambda *args: [object()])
        return dict(range_manifest_path=str(self.path), model=model, clip=None, reference_vae=None, decoder_vae=decoder, recipe=ranges.RECIPE_NAME, model_fingerprint=json.dumps(provenance), output_directory=str(self.root / "output"))

    @staticmethod
    def _fake_plate(latent_path, decoder, plate, tail, keep, width, height, timings=None, progress=None):
        value = load_file(str(latent_path))["video"].float().mean().item()
        plate.write_bytes(f"plate-{value}-{keep}".encode())
        save_file({"image": torch.full((1, 2, 2, 3), value)}, str(tail))
        return {"width": width, "height": height, "frame_count": keep, "fps": [24, 1]}

    def test_request_uses_absolute_audio_clock_and_pads_only_native_generation(self):
        request, _ = ranges._range_request(self.path)
        self.assertTrue(request["use_last_frame"])
        self.assertEqual(request["native_frame_count"], 124)
        self.assertEqual(request["end_frame"] - request["start_frame"], 120)
        self.assertEqual(request["audio_start_sample"], 12000 + 545 * 2000)
        self.assertEqual(request["audio_end_sample"] - request["audio_start_sample"], 5 * 48000)
        self.assertEqual(sequence._read(self.path), self.request)
        self.assertTrue(ranges.VideoStudioH3RangeRender.OUTPUT_NODE)

    def test_semantic_bridge_defaults_validation_and_optional_dependencies(self):
        request, _ = ranges._range_request(self.path)
        self.assertFalse(request["semantic_bridge_enabled"])
        self.assertEqual(request["semantic_bridge_strength"], 0.1)
        with mock.patch.object(ranges, "_semantic_bridge_node", side_effect=AssertionError("Bridge is off")):
            self.assertIsNone(ranges._semantic_bridge_fingerprint(request))
            self.assertIsNone(ranges._semantic_bridge_fingerprint({**request, "semantic_bridge_enabled": True, "semantic_bridge_strength": 0}))
        for key, values in (("semantic_bridge_enabled", (1, "true", None)),
                            ("semantic_bridge_strength", (-.1, 1.1, True, "0.1", float("nan"), float("inf")))):
            for value in values:
                self.path.write_text(json.dumps({**self.request, key: value}), encoding="utf-8")
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "Semantic Bridge"):
                    ranges._range_request(self.path)
        request["semantic_bridge_enabled"] = True
        with mock.patch.dict(sequence.core_nodes.NODE_CLASS_MAPPINGS, {}, clear=True), self.assertRaisesRegex(ValueError, "restart ComfyUI.*turn Semantic Bridge off"):
            ranges._semantic_bridge_fingerprint(request)
        with mock.patch.object(ranges, "_semantic_bridge_node", return_value=type(self)), \
             mock.patch.object(sequence.folder_paths, "get_full_path", return_value=None), \
             self.assertRaisesRegex(ValueError, "models/semantic_bridge.*turn Semantic Bridge off"):
            ranges._semantic_bridge_fingerprint(request)

    def test_ending_guidance_can_be_disabled_without_loading_a_last_frame(self):
        Path(self.request["last_frame"]["path"]).unlink()
        sequence._atomic_json(self.path, {**self.request, "use_last_frame": False})
        parsed, _ = ranges._range_request(self.path)
        self.assertFalse(parsed["use_last_frame"])
        self.assertNotIn("last_frame", parsed)
        self.assertEqual(parsed["first_frame"], self.request["first_frame"])
        self.assertEqual(parsed["audio_end_sample"] - parsed["audio_start_sample"], 5 * 48000)
        self.assertNotIn("ending", ranges._range_prompt(parsed))
        self.assertIn("Continue the requested action and camera movement forward", ranges._range_prompt(parsed))
        for invalid in (0, "false", None):
            sequence._atomic_json(self.path, {**self.request, "use_last_frame": invalid})
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Ending-frame guidance must be on or off"):
                ranges._range_request(self.path)
        sequence._atomic_json(self.path, {**self.request, "use_last_frame": True})
        with self.assertRaises((ValueError, FileNotFoundError)):
            ranges._range_request(self.path)

    def test_range_requests_accept_every_generation_size_and_require_matching_anchors(self):
        for aspect_ratio, dimensions in {**sequence.GENERATION_SIZES, "custom portrait": (480, 864), "custom square": (1024, 1024)}.items():
            with self.subTest(aspect_ratio=aspect_ratio):
                request = {**self.request, "width": dimensions[0], "height": dimensions[1]}
                for key, color in (("first_frame", "red"), ("last_frame", "blue")):
                    anchor_path = self.root / f"{key}.png"
                    Image.new("RGB", dimensions, color).save(anchor_path)
                    request[key] = {"path": str(anchor_path), "sha256": sequence._file_hash(anchor_path)}
                sequence._atomic_json(self.path, request)
                parsed, _ = ranges._range_request(self.path)
                self.assertEqual((parsed["width"], parsed["height"]), dimensions)
                self.assertEqual(parsed["audio_end_sample"] - parsed["audio_start_sample"], 5 * 48000)
                request["last_frame"] = self.request["last_frame"]
                if dimensions != (1920, 1088):
                    sequence._atomic_json(self.path, request)
                    with self.assertRaisesRegex(ValueError, "boundary images must match"):
                        ranges._range_request(self.path)

    def test_scene_prompt_only_describes_supplied_boundaries(self):
        for first, last in ((True, True), (True, False), (False, True), (False, False)):
            with self.subTest(first=first, last=last):
                request = {**self.request, "use_first_frame": first, "use_last_frame": last}
                if not first:
                    request.pop("first_frame")
                if not last:
                    request.pop("last_frame")
                sequence._atomic_json(self.path, request)
                parsed, _ = ranges._range_request(self.path)
                prompt = ranges._range_prompt(parsed)
                self.assertEqual("opening" in prompt, first)
                self.assertEqual("ending" in prompt, last)
                self.assertIn(self.request["prompt"], prompt)
                self.assertIn("5.000000 seconds at 24 fps", prompt)
                self.assertEqual(parsed["audio_end_sample"] - parsed["audio_start_sample"], 5 * 48000)
                self.assertEqual(sequence._read(self.path), request)
                if last and not first:
                    self.assertIn("arrives naturally at the supplied ending image", prompt)

    def test_endpoint_alignment_uses_retained_time_and_active_picture_numbering(self):
        both = (
            "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
            "0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the 5.00-second mark of the target video."
        )
        for workflow in ("scene", "camera"):
            for first, last in ((True, True), (True, False), (False, True), (False, False)):
                with self.subTest(workflow=workflow, first=first, last=last):
                    request = {**self.request, "workflow": workflow, "camera": {"mode": "move"},
                               "use_first_frame": first, "use_last_frame": last}
                    sequence._atomic_json(self.path, request)
                    parsed, _ = ranges._range_request(self.path)
                    self.assertEqual(parsed["native_frame_count"], 124)
                    prompt = ranges._range_prompt(parsed)
                    if first and last:
                        self.assertEqual(prompt.splitlines()[0], both)
                    elif first or last:
                        time = "0.00" if first else "5.00"
                        self.assertEqual(prompt.splitlines()[0],
                            f"For the target video, at {time} seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.")
                        self.assertNotIn("Picture 2", prompt)
                    else:
                        self.assertNotIn("Picture", prompt)
                    self.assertNotIn("5.17", prompt)

    def test_camera_can_use_only_ending_guidance_without_reading_opening_frame(self):
        Path(self.request["first_frame"]["path"]).unlink()
        self.request.update(workflow="camera", camera={"mode": "move", "instructions": "Orbit left toward the ending view."},
                            use_first_frame=False, use_last_frame=True)
        sequence._atomic_json(self.path, self.request)
        parsed, _ = ranges._range_request(self.path)
        self.assertNotIn("first_frame", parsed)
        self.assertIn("last_frame", parsed)
        self.assertIn("Orbit left", ranges._range_prompt(parsed))
        self.assertNotIn("supplied opening", ranges._range_prompt(parsed))
        for invalid in (0, "false", None):
            sequence._atomic_json(self.path, {**self.request, "use_first_frame": invalid})
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Opening-frame guidance"):
                ranges._range_request(self.path)

    def test_camera_prompts_distinguish_stationary_movement_and_timeline_cut(self):
        for mode, expected in (("hold", "stationary"), ("move", "continuously"), ("cut", "editor inserts the cut")):
            request = {**self.request, "workflow": "camera", "camera": {"mode": mode}, "use_last_frame": False}
            prompt = ranges._range_prompt(request)
            self.assertIn(expected, prompt)
            self.assertIn(self.request["prompt"], prompt)
            self.assertNotIn("camera framing", prompt)

    def test_linked_range_workflow_passes_comfy_prompt_validation(self):
        (self.root / "decoder.engine").write_bytes(b"test engine")
        prompt = {
            "4": {"class_type": "VideoStudioFastH3RangeModels", "inputs": {
                "recipe": ranges.RECIPE_NAME, "diffusion_model": ranges.FAST_MODEL,
                "text_encoder": "text.safetensors", "reference_vae": "reference.safetensors",
                "decoder_engine": "decoder.engine"}},
            "5": {"class_type": "VideoStudioH3RangeRender", "inputs": {
                "model": ["4", 0], "clip": ["4", 1], "reference_vae": ["4", 2],
                "decoder_vae": ["4", 3], "model_fingerprint": ["4", 4], "recipe": ["4", 5],
                "range_manifest_path": str(self.path), "output_directory": str(self.root / "output")}},
        }
        with mock.patch.dict(sequence.core_nodes.NODE_CLASS_MAPPINGS, ranges.NODE_CLASS_MAPPINGS), \
             mock.patch.object(sequence.folder_paths, "get_filename_list", return_value=["text.safetensors", "reference.safetensors"]), \
             mock.patch.object(sequence.folder_paths, "get_folder_paths", return_value=[str(self.root)]):
            valid, error, outputs, node_errors = asyncio.run(execution.validate_prompt("range-validation", prompt, None))
        self.assertTrue(valid, (error, node_errors))
        self.assertEqual(outputs, ["5"])

    def test_changed_anchor_and_soundtrack_are_rejected_before_sampling(self):
        args = self._args()
        files = [self.request["first_frame"], self.request["last_frame"], {"path": self.audio["guide_path"]}]
        for entry in files:
            path = Path(entry["path"])
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.subTest(path=path.name), mock.patch.object(ranges, "_sample_range") as sample, self.assertRaisesRegex(ValueError, "changed"):
                ranges.VideoStudioH3RangeRender().render(**args)
            sample.assert_not_called()
            path.write_bytes(original)

    def test_invalid_windows_and_unapproved_audio_do_not_generate(self):
        for changes in ({"start_frame": -1}, {"end_frame": 546}, {"end_frame": 906}, {"end_frame": 665.5}, {"seed": -1}, {"source_fingerprint": "not-a-video"}, {"width": 1280}, {"start_frame": 24 * 200, "end_frame": 24 * 205}):
            sequence._atomic_json(self.path, {**self.request, **changes})
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ranges._range_request(self.path)
        sequence._atomic_json(self.path, self.request)
        sequence._atomic_json(self.audio_path, {**self.audio, "approved": False})
        with self.assertRaisesRegex(ValueError, "Approve"):
            ranges._range_request(self.path)

    def test_native_flf_conditioning_retains_both_images_and_moves_last_anchor_before_padding(self):
        self._check_native_flf_conditioning(120)

    def test_one_second_native_conditioning_places_last_anchor_at_frame_23_not_padded_tail(self):
        self._check_native_flf_conditioning(24)

    def test_semantic_bridge_receives_native_keyframes_after_retained_end_correction(self):
        for count in (24, 120):
            with self.subTest(count=count):
                self._check_native_flf_conditioning(count, bridge_enabled=True)

    def test_zero_bridge_strength_does_not_invoke_the_bridge(self):
        self._check_native_flf_conditioning(120, bridge_enabled=True, bridge_strength=0)

    def _check_native_flf_conditioning(self, count, bridge_enabled=False, bridge_strength=0.1):
        self.request["end_frame"] = self.request["start_frame"] + count
        self.request.update(semantic_bridge_enabled=bridge_enabled, semantic_bridge_strength=bridge_strength)
        sequence._atomic_json(self.path, self.request)
        request, _ = ranges._range_request(self.path)
        video = torch.full((1, 24, 2, 1, 1), 0.125, dtype=torch.bfloat16)
        nested = types.SimpleNamespace(unbind=lambda: (video, torch.zeros(1, 32, 2, 2)))
        output = lambda *values: types.SimpleNamespace(result=values)
        clip = types.SimpleNamespace(tokenize=mock.Mock(return_value="tokens"), encode_from_tokens_scheduled=mock.Mock(return_value=[[torch.zeros(1), {}]]))
        vae = types.SimpleNamespace(encode=mock.Mock(side_effect=[torch.ones(1), torch.zeros(1)]))
        applied = []
        class Bridge:
            def apply(self, conditioning, **kwargs):
                applied.append((conditioning, kwargs))
                return ([[embedding + 1, metadata.copy()] for embedding, metadata in conditioning],)
        native_encode = ranges.MiniMaxH3ImageToVideo.execute
        native_outputs = []
        def encode(*args, **kwargs):
            native_outputs.append(native_encode(*args, **kwargs))
            return native_outputs[-1]
        with mock.patch.object(ranges.MiniMaxH3ImageToVideo, "execute", side_effect=encode), mock.patch.dict(sequence.core_nodes.NODE_CLASS_MAPPINGS, {"SenseNovaH3DistilledBridge": Bridge}), mock.patch.object(sequence, "_read_audio_slice", side_effect=AssertionError("FastH3 must not ingest audio")), mock.patch.object(sequence.MiniMaxH3ReferenceToVideo, "execute", side_effect=AssertionError("FastH3 must not use Ref2VA")), mock.patch.object(sequence.MiniMaxH3SigmaShift, "execute", side_effect=AssertionError("FastH3 uses its own schedule")), mock.patch.object(sequence.BasicGuider, "execute", return_value=output("guider")) as guider, mock.patch.object(sequence.RandomNoise, "execute", return_value=output("noise")) as noise, mock.patch.object(sequence.KSamplerSelect, "execute", return_value=output("sampler")) as sampler, mock.patch.object(sequence.BasicScheduler, "execute", return_value=output("sigmas")) as schedule, mock.patch.object(sequence.SamplerCustomAdvanced, "execute", return_value=output({"samples": nested}, {})) as sample:
            result = ranges._sample_range(request, "model", clip, vae, ranges.RECIPE, {})
        self.assertIs(sample.call_args.args[-1], native_outputs[0].result[1])
        images = clip.tokenize.call_args.kwargs["images"]
        self.assertEqual(len(images), 2)
        self.assertEqual([tuple(image.shape) for image in images], [(1, 1088, 1920, 3)] * 2)
        self.assertTrue(torch.equal(images[0][0, 0, 0], torch.tensor([1., 0., 0.])))
        self.assertTrue(torch.equal(images[1][0, 0, 0], torch.tensor([0., 0., 1.])))
        positive = guider.call_args.args[1]
        self.assertEqual([frame["resolved_frame_index"] for frame in positive[0][1]["minimax_keyframes"]], [0, count - 1])
        if bridge_enabled and bridge_strength > 0:
            self.assertEqual(len(applied), 1)
            before, kwargs = applied[0]
            self.assertEqual(kwargs, {"distilled_adapter": ranges.SEMANTIC_BRIDGE_ADAPTER, "alpha": bridge_strength, "magnitude_match": "per_token"})
            self.assertTrue(torch.equal(positive[0][0], before[0][0] + 1))
            self.assertIs(positive[0][1]["minimax_keyframes"], before[0][1]["minimax_keyframes"])
            self.assertNotIn("minimax_refs", before[0][1])
            self.assertTrue(all("audio_latent" not in frame for frame in before[0][1]["minimax_keyframes"]))
        else:
            self.assertEqual(applied, [])
        self.assertEqual(guider.call_args.args[0], "model")
        self.assertEqual(vae.encode.call_count, 2)
        schedule.assert_called_once_with("model", "bong_tangent", 4, 0.85)
        sampler.assert_called_once_with("euler")
        noise.assert_called_once_with(42)
        self.assertEqual(set(result), {"video"})
        self.assertEqual(result["video"].dtype, torch.bfloat16)

    def test_imported_video_dimensions_pad_only_model_guides_and_keep_the_master_request(self):
        self.request.update(width=641, height=359)
        for key, color in (("first_frame", "red"), ("last_frame", "blue")):
            path = Path(self.request[key]["path"])
            Image.new("RGB", (641, 359), color).save(path)
            self.request[key]["sha256"] = sequence._file_hash(path)
        sequence._atomic_json(self.path, self.request)
        request, _ = ranges._range_request(self.path)
        self.assertEqual((request["width"], request["height"]), (641, 359))
        self.assertEqual((request["generation_width"], request["generation_height"], request["crop_left"], request["crop_top"]), (672, 384, 15, 12))
        output = lambda *values: types.SimpleNamespace(result=values)
        positive = [[torch.zeros(1), {"minimax_keyframes": [{"resolved_frame_index": 0}, {"resolved_frame_index": 123}]}]]
        video = torch.zeros((1, 24, 2, 1, 1))
        nested = types.SimpleNamespace(unbind=lambda: (video, torch.zeros(1)))
        with mock.patch.object(ranges.MiniMaxH3ImageToVideo, "execute", return_value=output(positive, {})) as conditioning, \
             mock.patch.object(sequence.BasicGuider, "execute", return_value=output("guider")), \
             mock.patch.object(sequence.RandomNoise, "execute", return_value=output("noise")), \
             mock.patch.object(sequence.KSamplerSelect, "execute", return_value=output("sampler")), \
             mock.patch.object(sequence.BasicScheduler, "execute", return_value=output("sigmas")), \
             mock.patch.object(sequence.SamplerCustomAdvanced, "execute", return_value=output({"samples": nested}, {})):
            ranges._sample_range(request, "model", "clip", "vae", ranges.RECIPE, {})
        self.assertEqual(conditioning.call_args.args[3:5], (672, 384))
        for key, frame_key in (("first_frame", "first_frame"), ("last_frame", "last_frame")):
            padded = conditioning.call_args.kwargs[frame_key]
            self.assertEqual(tuple(padded.shape), (1, 384, 672, 3))
            self.assertTrue(torch.equal(padded[:, 12:371, 15:656], ranges._anchor_image(request[key])))
            self.assertTrue(torch.equal(padded[:, 0, 0], padded[:, 12, 15]))
        self.assertEqual(sequence._read(self.path), self.request)

    def test_native_first_frame_conditioning_keeps_the_only_anchor_at_zero(self):
        self.request.update(use_last_frame=False, width=641, height=359)
        first_path = Path(self.request["first_frame"]["path"])
        Image.new("RGB", (641, 359), "red").save(first_path)
        self.request["first_frame"]["sha256"] = sequence._file_hash(first_path)
        self.request.pop("last_frame")
        sequence._atomic_json(self.path, self.request)
        request, _ = ranges._range_request(self.path)
        video = torch.full((1, 24, 2, 1, 1), 0.125, dtype=torch.bfloat16)
        nested = types.SimpleNamespace(unbind=lambda: (video, torch.zeros(1)))
        output = lambda *values: types.SimpleNamespace(result=values)
        clip = types.SimpleNamespace(tokenize=mock.Mock(return_value="tokens"), encode_from_tokens_scheduled=mock.Mock(return_value=[[torch.zeros(1), {}]]))
        vae = types.SimpleNamespace(encode=mock.Mock(return_value=torch.ones(1)))
        with mock.patch.object(sequence.BasicGuider, "execute", return_value=output("guider")) as guider, \
             mock.patch.object(sequence.RandomNoise, "execute", return_value=output("noise")), \
             mock.patch.object(sequence.KSamplerSelect, "execute", return_value=output("sampler")), \
             mock.patch.object(sequence.BasicScheduler, "execute", return_value=output("sigmas")), \
             mock.patch.object(sequence.SamplerCustomAdvanced, "execute", return_value=output({"samples": nested}, {})):
            result = ranges._sample_range(request, "model", clip, vae, ranges.RECIPE, {})
        images = clip.tokenize.call_args.kwargs["images"]
        self.assertEqual(len(images), 1)
        self.assertEqual(tuple(images[0].shape), (1, 384, 672, 3))
        self.assertTrue(torch.equal(images[0][:, 12:371, 15:656], ranges._anchor_image(request["first_frame"])))
        self.assertEqual(vae.encode.call_count, 1)
        self.assertEqual([frame["resolved_frame_index"] for frame in guider.call_args.args[1][0][1]["minimax_keyframes"]], [0])
        self.assertEqual(result["video"].dtype, torch.bfloat16)
        self.assertEqual(sequence._read(self.path), self.request)

    def test_native_last_frame_only_conditioning_anchors_exact_range_end(self):
        self.request.update(workflow="camera", camera={"mode": "move"}, use_first_frame=False, use_last_frame=True,
                            width=32, height=32)
        last = Path(self.request["last_frame"]["path"])
        Image.new("RGB", (32, 32), "blue").save(last)
        self.request["last_frame"]["sha256"] = sequence._file_hash(last)
        self.request.pop("first_frame")
        sequence._atomic_json(self.path, self.request)
        request, _ = ranges._range_request(self.path)
        output = lambda *values: types.SimpleNamespace(result=values)
        video = torch.zeros((1, 24, 2, 1, 1))
        nested = types.SimpleNamespace(unbind=lambda: (video, torch.zeros(1)))
        clip = types.SimpleNamespace(tokenize=mock.Mock(return_value="tokens"), encode_from_tokens_scheduled=mock.Mock(return_value=[[torch.zeros(1), {}]]))
        vae = types.SimpleNamespace(encode=mock.Mock(return_value=torch.ones(1)))
        with mock.patch.object(sequence.BasicGuider, "execute", return_value=output("guider")) as guider, \
             mock.patch.object(sequence.RandomNoise, "execute", return_value=output("noise")), \
             mock.patch.object(sequence.KSamplerSelect, "execute", return_value=output("sampler")), \
             mock.patch.object(sequence.BasicScheduler, "execute", return_value=output("sigmas")), \
             mock.patch.object(sequence.SamplerCustomAdvanced, "execute", return_value=output({"samples": nested}, {})):
            ranges._sample_range(request, "model", clip, vae, ranges.RECIPE, {})
        self.assertEqual(len(clip.tokenize.call_args.kwargs["images"]), 1)
        self.assertEqual(vae.encode.call_count, 1)
        self.assertEqual([frame["resolved_frame_index"] for frame in guider.call_args.args[1][0][1]["minimax_keyframes"]], [119])

    def test_range_decoder_removes_only_generation_padding_and_closes_stream(self):
        request = {"width": 35, "height": 37, "generation_width": 64, "generation_height": 64, "crop_left": 14, "crop_top": 13}
        decoded = torch.full((8, 64, 64, 3), .9)
        decoded[:, 13:50, 14:49] = .25
        closed = []
        def frames(*args, **kwargs):
            try:
                yield decoded
                yield decoded
            finally:
                closed.append(True)
        wrapper = ranges._RangeCropDecoder(types.SimpleNamespace(iter_decode_frames=frames), request)
        iterator = wrapper.iter_decode_frames(torch.zeros(1))
        cropped = next(iterator)
        self.assertEqual(tuple(cropped.shape), (8, 37, 35, 3)); self.assertTrue(cropped.is_contiguous())
        self.assertTrue(torch.equal(cropped, torch.full((8, 37, 35, 3), .25)))
        iterator.close(); self.assertEqual(closed, [True])

    def test_range_decoder_rejects_unexpected_padded_dimensions(self):
        def frames(*args, **kwargs):
            yield torch.zeros((1, 32, 64, 3))
        request = {"width": 35, "height": 37, "generation_width": 64, "generation_height": 64, "crop_left": 14, "crop_top": 13}
        with self.assertRaisesRegex(ValueError, "padded generation canvas"):
            next(ranges._RangeCropDecoder(types.SimpleNamespace(iter_decode_frames=frames), request).iter_decode_frames(torch.zeros(1)))

    def test_prompt_does_not_claim_audio_or_clean_reference_conditioning(self):
        request, _ = ranges._range_request(self.path)
        prompt = ranges._range_prompt(request)
        self.assertIn(self.request["prompt"], prompt)
        self.assertIn("opening and ending images", prompt)
        self.assertNotIn("<Audio", prompt)
        self.assertNotIn("<Picture", prompt)
        self.assertNotIn("soundtrack", prompt)

    def test_same_attempt_resumes_and_alternate_seed_preserves_first_plate(self):
        args = self._args()
        calls = []
        def sample(request, *unused):
            calls.append(request["seed"])
            return {"video": torch.full((1, 24, 2, 1, 1), float(request["seed"])), "audio": torch.zeros(1, 32, 2, 2)}
        probe = lambda path, keep, width, height, decode_frames=True: {"width": width, "height": height, "frame_count": keep, "fps": [24, 1]}
        with mock.patch.object(ranges, "_sample_range", side_effect=sample), mock.patch.object(sequence, "_clean_plate", side_effect=self._fake_plate) as decode, mock.patch.object(sequence, "_probe_clean_plate", side_effect=probe):
            output = ranges.VideoStudioH3RangeRender().render(**args)
            first = sequence._read(output["result"][0], "video_studio.range_take.v1")
            first_bytes = Path(first["path"]).read_bytes()
            self.assertEqual(output["ui"]["video_studio"][0]["range_descriptor_path"], output["result"][0])
            self.assertEqual(first["frame_count"], 120)
            self.assertEqual(first["base_fingerprint"], "b" * 64)
            self.assertEqual(decode.call_args.args[4:7], (120, 1920, 1088))
            second = ranges.VideoStudioH3RangeRender().render(**args)
            self.assertEqual(output["result"][0], second["result"][0])
            self.assertTrue(sequence._read(second["result"][0])["measurements"]["generation_reused"])
            self.assertEqual(decode.call_count, 1)
            sequence._atomic_json(self.path, {**self.request, "id": "replacement_2", "seed": 43})
            third = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
        self.assertEqual(calls, [42, 43])
        self.assertNotEqual(third["sha256"], first["sha256"])
        self.assertNotEqual(third["path"], first["path"])
        self.assertEqual(Path(first["path"]).read_bytes(), first_bytes)

    def test_decode_failure_resumes_saved_latents(self):
        args = self._args()
        sampled = {"video": torch.ones(1, 24, 2, 1, 1), "audio": torch.zeros(1, 32, 2, 2)}
        with mock.patch.object(ranges, "_sample_range", return_value=sampled) as sample:
            with mock.patch.object(sequence, "_clean_plate", side_effect=RuntimeError("decoder interrupted")), self.assertRaisesRegex(RuntimeError, "decoder interrupted"):
                ranges.VideoStudioH3RangeRender().render(**args)
            with mock.patch.object(sequence, "_clean_plate", side_effect=self._fake_plate):
                report = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
        self.assertEqual(sample.call_count, 1)
        self.assertTrue(report["measurements"]["generation_reused"])

    def test_semantic_bridge_model_and_strength_invalidate_cache_without_changing_audio_or_timing(self):
        self.request.update(semantic_bridge_enabled=True, semantic_bridge_strength=0.1)
        sequence._atomic_json(self.path, self.request)
        args = self._args()
        adapter = self.root / ranges.SEMANTIC_BRIDGE_ADAPTER
        adapter.write_bytes(b"first adapter")
        audio_before = self.audio_path.read_bytes()
        probe = lambda path, keep, width, height, decode_frames=True: {"width": width, "height": height, "frame_count": keep, "fps": [24, 1]}
        with mock.patch.object(ranges, "_semantic_bridge_node", return_value=type(self)), \
             mock.patch.object(sequence.folder_paths, "get_full_path", return_value=str(adapter)), \
             mock.patch.object(ranges, "_sample_range", return_value={"video": torch.ones(1, 24, 2, 1, 1)}) as sample, \
             mock.patch.object(sequence, "_clean_plate", side_effect=self._fake_plate), \
             mock.patch.object(sequence, "_probe_clean_plate", side_effect=probe):
            first = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
            repeated = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
            self.assertTrue(repeated["measurements"]["generation_reused"])
            adapter.write_bytes(b"second changed adapter")
            changed_model = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
            sequence._atomic_json(self.path, {**self.request, "semantic_bridge_strength": .3})
            changed_strength = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
        self.assertEqual(sample.call_count, 3)
        reports = (first, changed_model, changed_strength)
        self.assertEqual(len({report["provenance"]["generation_identity"] for report in reports}), 3)
        self.assertNotEqual(first["provenance"]["semantic_bridge"]["sha256"], changed_model["provenance"]["semantic_bridge"]["sha256"])
        self.assertEqual(changed_strength["semantic_bridge_strength"], .3)
        for report in reports:
            self.assertTrue(report["semantic_bridge_enabled"])
            self.assertEqual((report["frame_count"], report["native_frame_count"]), (120, 124))
            self.assertEqual(report["audio_descriptor_path"], str(self.audio_path))
            self.assertEqual(report["provenance"]["audio_start_sample"], 12000 + 545 * 2000)
            self.assertEqual(report["provenance"]["audio_end_sample"], 12000 + 665 * 2000)
        self.assertEqual(self.audio_path.read_bytes(), audio_before)

    def test_ending_guidance_changes_generation_identity_and_persists_in_result(self):
        args = self._args()
        calls = []
        def sample(request, *unused):
            calls.append(request["use_last_frame"])
            return {"video": torch.full((1, 24, 2, 1, 1), float(len(calls)))}
        probe = lambda path, keep, width, height, decode_frames=True: {"width": width, "height": height, "frame_count": keep, "fps": [24, 1]}
        with mock.patch.object(ranges, "_sample_range", side_effect=sample), \
             mock.patch.object(sequence, "_clean_plate", side_effect=self._fake_plate), \
             mock.patch.object(sequence, "_probe_clean_plate", side_effect=probe):
            anchored = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
            sequence._atomic_json(self.path, {**self.request, "use_last_frame": False})
            forward = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
            reused = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
        self.assertEqual(calls, [True, False])
        self.assertTrue(anchored["use_last_frame"])
        self.assertFalse(forward["use_last_frame"])
        self.assertNotIn("last_frame", forward)
        self.assertNotEqual(anchored["provenance"]["generation_identity"], forward["provenance"]["generation_identity"])
        self.assertNotEqual(anchored["path"], forward["path"])
        self.assertEqual(reused["path"], forward["path"])
        self.assertTrue(reused["measurements"]["generation_reused"])
        self.assertEqual((forward["start_frame"], forward["end_frame"], forward["frame_count"]), (545, 665, 120))

    def test_changed_custom_prompt_does_not_reuse_previous_conditioning(self):
        args = self._args()
        calls = []
        def sample(request, *unused):
            calls.append(ranges._range_prompt(request))
            return {"video": torch.full((1, 24, 2, 1, 1), float(len(calls)))}
        probe = lambda path, keep, width, height, decode_frames=True: {"width": width, "height": height, "frame_count": keep, "fps": [24, 1]}
        with mock.patch.object(ranges, "_sample_range", side_effect=sample), mock.patch.object(sequence, "_clean_plate", side_effect=self._fake_plate), mock.patch.object(sequence, "_probe_clean_plate", side_effect=probe):
            first = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
            sequence._atomic_json(self.path, {**self.request, "prompt": "The girl raises her arm toward the red light."})
            second = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0], calls[1])
        self.assertEqual(first["provenance"]["resolved_prompt"], calls[0])
        self.assertEqual(second["provenance"]["resolved_prompt"], calls[1])
        self.assertFalse(second["measurements"]["generation_reused"])
        self.assertNotEqual(first["provenance"]["generation_identity"], second["provenance"]["generation_identity"])
        self.assertNotEqual(first["path"], second["path"])

    def test_expanded_instruction_reaches_sampling_and_records_original_without_changing_sources(self):
        self.request["prompt_builder_enabled"] = True
        sequence._atomic_json(self.path, self.request)
        args = self._args()
        original_audio = self.audio_path.read_bytes()
        sampled_requests = []
        def sample(request, *unused):
            sampled_requests.append(request)
            return {"video": torch.full((1, 24, 2, 1, 1), float(len(sampled_requests)))}
        with mock.patch.object(ranges, "_sample_range", side_effect=sample), mock.patch.object(sequence, "_clean_plate", side_effect=self._fake_plate):
            first = sequence._read(ranges.VideoStudioH3RangeRender().render(**args, prompt_override="A gentle continuous lift arrives at the anchored ending.")["result"][0])
            second = sequence._read(ranges.VideoStudioH3RangeRender().render(**args, prompt_override="Leaves drift slowly while the girl lifts the bunny.")["result"][0])
        self.assertEqual(len(sampled_requests), 2)
        for sampled, report in zip(sampled_requests, (first, second)):
            self.assertTrue(report["provenance"]["prompt_builder_enabled"])
            self.assertEqual(report["provenance"]["original_prompt"], self.request["prompt"])
            self.assertEqual(report["provenance"]["expanded_prompt"], sampled["prompt"])
            self.assertIn(sampled["prompt"], report["provenance"]["resolved_prompt"])
            self.assertTrue(report["provenance"]["resolved_prompt"].startswith("How the reference pictures align with the target video"))
            for key in ("start_frame", "end_frame", "seed", "first_frame", "last_frame", "audio_descriptor_path"):
                self.assertEqual(sampled[key], self.request[key])
            self.assertEqual(report["provenance"]["audio_end_sample"] - report["provenance"]["audio_start_sample"], 5 * 48000)
        self.assertNotEqual(first["provenance"]["generation_identity"], second["provenance"]["generation_identity"])
        self.assertEqual(sequence._read(self.path), self.request)
        self.assertEqual(self.audio_path.read_bytes(), original_audio)

    def test_missing_or_invalid_expanded_instruction_cannot_silently_fall_back(self):
        self.request["prompt_builder_enabled"] = True
        sequence._atomic_json(self.path, self.request)
        args = self._args()
        with mock.patch.object(ranges, "_sample_range") as sample:
            for prompt in ("", " ", None, False, "x" * 12001):
                with self.subTest(prompt=str(prompt)[:20]), self.assertRaises(ValueError):
                    ranges.VideoStudioH3RangeRender().render(**args, prompt_override=prompt)
        sample.assert_not_called()

    def test_old_ref2va_model_and_missing_vsa_are_rejected(self):
        args = self._args()
        with mock.patch.object(ranges, "_sample_range") as sample:
            with self.assertRaisesRegex(ValueError, "FastH3"):
                ranges.VideoStudioH3RangeRender().render(**{**args, "recipe": "Baseline 7-step"})
            with self.assertRaisesRegex(ValueError, "patch is missing"):
                ranges.VideoStudioH3RangeRender().render(**{**args, "model": types.SimpleNamespace(get_wrappers=lambda *args: [])})
            with self.assertRaisesRegex(ValueError, "FastH3 range model loader"):
                ranges.VideoStudioH3RangeRender().render(**{**args, "model_fingerprint": json.dumps({"schema": "video_studio.model_recipe.v1"})})
        sample.assert_not_called()

    def test_range_model_loader_uses_saved_fast_workflow_without_lora_or_audio_vae(self):
        args = self._args()
        files = json.loads(args["model_fingerprint"])["files"]
        decoder_path = str(self.root / "decoder.engine")
        load_unet, load_clip, load_vae = (mock.Mock(return_value=(name,)) for name in ("base", "clip", "reference"))
        patch = mock.Mock(return_value=("vsa model", "ready"))
        load_decoder = mock.Mock(return_value=("decoder",))
        nodes = {"FastH3VSAPatch": lambda: types.SimpleNamespace(patch=patch), "MiniMaxH3TRTVAEOptimizedLoader": lambda: types.SimpleNamespace(load_vae=load_decoder)}
        with mock.patch.object(ranges.VideoStudioFastH3RangeModels, "_files", return_value=files), mock.patch.object(sequence.folder_paths, "get_full_path_or_raise", return_value=decoder_path), mock.patch.dict(sequence.core_nodes.NODE_CLASS_MAPPINGS, nodes), mock.patch.object(sequence.core_nodes.UNETLoader, "load_unet", load_unet), mock.patch.object(sequence.core_nodes.CLIPLoader, "load_clip", load_clip), mock.patch.object(sequence.core_nodes.VAELoader, "load_vae", load_vae), mock.patch.object(sequence.core_nodes.LoraLoaderModelOnly, "load_lora_model_only", side_effect=AssertionError("FastH3 does not use a Ref2VA LoRA")):
            result = ranges.VideoStudioFastH3RangeModels().load(ranges.RECIPE_NAME, ranges.FAST_MODEL, "text.safetensors", "video.safetensors", "decoder.engine")
        load_unet.assert_called_once_with(ranges.FAST_MODEL, "default")
        patch.assert_called_once_with("base", **ranges.VSA_SETTINGS)
        load_clip.assert_called_once_with("text.safetensors", "minimax", "default")
        load_vae.assert_called_once_with("video.safetensors")
        load_decoder.assert_called_once_with("decoder.engine", "None", 4)
        self.assertEqual(result[:4], ("vsa model", "clip", "reference", "decoder"))
        self.assertEqual(len(result), 6)
        self.assertEqual(result[5], ranges.RECIPE_NAME)
        self.assertEqual(json.loads(result[4])["vsa"]["keep_percent"], 12)
        self.assertEqual(json.loads(result[4])["schema"], "video_studio.fasth3_range_models.v1")
        self.assertNotIn("audio_vae", ranges.VideoStudioH3RangeRender.INPUT_TYPES()["required"])

    def test_one_second_render_trims_native_padding_to_exact_24_frame_lossless_video(self):
        self.request.update(end_frame=self.request["start_frame"] + 24, width=32, height=32)
        for key, color in (("first_frame", "red"), ("last_frame", "blue")):
            path = Path(self.request[key]["path"])
            Image.new("RGB", (32, 32), color).save(path)
            self.request[key]["sha256"] = sequence._file_hash(path)
        sequence._atomic_json(self.path, self.request)
        parsed, _ = ranges._range_request(self.path)
        self.assertEqual(parsed["native_frame_count"], 39)
        self.assertEqual(parsed["audio_start_sample"], 12000 + 545 * 2000)
        self.assertEqual(parsed["audio_end_sample"] - parsed["audio_start_sample"], 48000)
        args = self._args()
        frames = torch.linspace(0, 1, 39).reshape(39, 1, 1, 1).expand(39, 32, 32, 3).contiguous()
        closed = []
        def decode(*unused, **kwargs):
            try:
                for start in range(0, len(frames), 8):
                    yield frames[start:start + 8]
            finally:
                closed.append(True)
        args["decoder_vae"].iter_decode_frames = decode
        audio_before = self.audio_path.read_bytes()
        # Only neural sampling/decoding are simulated; the writer, trimming, probing,
        # provenance and final descriptor run through the production render path.
        with mock.patch.object(ranges, "_sample_range", return_value={"video": torch.zeros(1, 24, 12, 1, 1)}):
            report = sequence._read(ranges.VideoStudioH3RangeRender().render(**args)["result"][0])
        self.assertEqual((report["start_frame"], report["end_frame"], report["frame_count"]), (545, 569, 24))
        self.assertEqual(report["native_frame_count"], 39)
        self.assertEqual(report["provenance"]["audio_end_sample"] - report["provenance"]["audio_start_sample"], 48000)
        with av.open(report["path"]) as container:
            stream = container.streams.video[0]
            self.assertEqual(stream.average_rate, 24)
            decoded = list(container.decode(video=0))
            self.assertEqual(len(decoded), 24)
            self.assertAlmostEqual(float(decoded[-1].pts * decoded[-1].time_base), 23 / 24, places=3)
        self.assertEqual(decoded[-1].format.name, "gbrp16le")
        self.assertEqual(closed, [True])
        self.assertEqual(self.audio_path.read_bytes(), audio_before)
        self.assertEqual(sequence._read(self.path), self.request)

    def test_lossless_writer_retains_exact_five_seconds_and_drops_native_padding(self):
        latent = self.root / "samples.safetensors"
        save_file({"video": torch.zeros(1)}, str(latent))
        frames = torch.linspace(0, 1, 124).reshape(124, 1, 1, 1).expand(124, 16, 16, 3).contiguous()
        def decode(*args, **kwargs):
            for start in range(0, len(frames), 8):
                yield frames[start:start + 8]
        plate, tail = self.root / "clean.mkv", self.root / "tail.safetensors"
        progress = []
        sequence._clean_plate(latent, types.SimpleNamespace(iter_decode_frames=decode), plate, tail, 120, 16, 16,
            progress=lambda current, total: progress.append((current, total)))
        self.assertEqual(progress, [(count, 120) for count in range(8, 121, 8)])
        with av.open(str(plate)) as container:
            decoded = list(container.decode(video=0))
        self.assertEqual(len(decoded), 120)
        self.assertEqual(decoded[-1].format.name, "gbrp16le")
        self.assertTrue(torch.equal(load_file(str(tail))["image"], frames[119:120]))


if __name__ == "__main__":
    unittest.main()
