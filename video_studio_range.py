"""File-backed H3 replacements for an exact interval of the reviewed video."""

from __future__ import annotations

import re
import json
import importlib.metadata
import inspect
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
import torch

import comfy.patcher_extension
import node_helpers
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo

if __package__:
    from . import video_studio_sequence as sequence
else:
    import video_studio_sequence as sequence


RECIPE_NAME = "FastH3 4-step range"
FAST_MODEL = "minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors"
RECIPE = {"steps": 4, "sampler": "euler", "scheduler": "bong_tangent", "denoise": 0.85}
VSA_SETTINGS = {"keep_percent": 12.0, "min_tokens": 0, "failure_mode": "error", "allow_unsupported_conditioning": True, "verbose": True}
SEMANTIC_BRIDGE_ADAPTER = "MiniMaxH3_SemanticBridge_v1.safetensors"


def _semantic_bridge_node():
    node_class = sequence.core_nodes.NODE_CLASS_MAPPINGS.get("SenseNovaH3DistilledBridge")
    if node_class is None:
        raise ValueError("Install or enable the MiniMax H3 Semantic Bridge nodes and restart ComfyUI, or turn Semantic Bridge off.")
    return node_class


def _semantic_bridge_fingerprint(request):
    if not request["semantic_bridge_enabled"] or request["semantic_bridge_strength"] == 0:
        return None
    node_class = _semantic_bridge_node()
    path = sequence.folder_paths.get_full_path("semantic_bridge", SEMANTIC_BRIDGE_ADAPTER)
    if path is None:
        raise ValueError("Install MiniMaxH3_SemanticBridge_v1.safetensors in models/semantic_bridge, or turn Semantic Bridge off.")
    return {"adapter": SEMANTIC_BRIDGE_ADAPTER, "sha256": sequence._model_file_hash(path),
            "implementation_sha256": sequence._file_hash(inspect.getfile(node_class)), "magnitude_match": "per_token"}


def _model_provenance(value):
    provenance = json.loads(value)
    if provenance.get("schema") != "video_studio.fasth3_range_models.v1":
        raise ValueError("Use the FastH3 range model loader for replacement generation.")
    files = provenance.get("files", [])
    roles = {entry["role"]: entry for entry in files}
    if set(roles) != {"diffusion_model", "text_encoder", "reference_vae"} or len(files) != len(roles):
        raise ValueError("FastH3 range fingerprints must identify the model, text encoder and video VAE.")
    if Path(roles["diffusion_model"]["path"]).name != FAST_MODEL or provenance.get("vsa") != VSA_SETTINGS:
        raise ValueError("Choose the saved FastH3 checkpoint and 12% VSA range settings.")
    for entry in files:
        if sequence._model_file_hash(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Model artifact changed: {entry['role']}. Refresh its loader fingerprint.")
    return provenance


def _range_request(path):
    request = sequence._read(path, "video_studio.range_request.v1")
    for field in ("id", "prompt"):
        if not isinstance(request.get(field), str) or not request[field].strip():
            raise ValueError(f"The replacement {field} is required.")
    if not isinstance(request.get("source_fingerprint"), str) or not re.fullmatch(r"[0-9a-f]{64}", request["source_fingerprint"]):
        raise ValueError("The replacement must identify its source video.")
    if request.get("fps") != 24 or any(type(request.get(key)) is not int or not 32 <= request[key] <= 8192 for key in ("width", "height")):
        raise ValueError("Range generation requires 24 fps and dimensions between 32 and 8192 pixels.")
    request["generation_width"] = (request["width"] + 31) // 32 * 32
    request["generation_height"] = (request["height"] + 31) // 32 * 32
    request["crop_left"] = (request["generation_width"] - request["width"]) // 2
    request["crop_top"] = (request["generation_height"] - request["height"]) // 2
    start, end, seed = (request.get(key) for key in ("start_frame", "end_frame", "seed"))
    if type(start) is not int or type(end) is not int or start < 0 or not 2 <= end - start <= 360:
        raise ValueError("Select between 2 and 360 frames for one replacement.")
    if type(seed) is not int or not 0 <= seed < 1 << 64:
        raise ValueError("The replacement seed must be an unsigned 64-bit integer.")
    request["semantic_bridge_enabled"] = request.get("semantic_bridge_enabled", False)
    request["semantic_bridge_strength"] = request.get("semantic_bridge_strength", 0.1)
    if not isinstance(request["semantic_bridge_enabled"], bool):
        raise ValueError("Semantic Bridge must be on or off.")
    strength = request["semantic_bridge_strength"]
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Choose a Semantic Bridge strength from 0 to 1.")
    for key, label in (("first_frame", "Opening"), ("last_frame", "Ending")):
        request["use_" + key] = request.get("use_" + key, True)
        if not isinstance(request["use_" + key], bool):
            raise ValueError(f"{label}-frame guidance must be on or off.")
        if not request["use_" + key]:
            request.pop(key, None)
    if request.get("workflow", "scene") not in ("scene", "camera"):
        raise ValueError("Choose scene editing or the camera workflow.")
    if request.get("workflow") == "camera":
        if not isinstance(request.get("camera"), dict) or request["camera"].get("mode") not in ("hold", "move", "cut"):
            raise ValueError("Choose a supported camera movement.")
    for key in (key for key in ("first_frame", "last_frame") if request["use_" + key]):
        anchor = request.get(key)
        if not isinstance(anchor, dict) or not isinstance(anchor.get("sha256"), str):
            raise ValueError(f"The replacement {key.replace('_', ' ')} requires a saved fingerprint.")
        anchor_path = sequence._source_path(anchor["path"], path)
        if sequence._file_hash(anchor_path) != anchor["sha256"]:
            raise ValueError(f"The replacement {key.replace('_', ' ')} changed. Prepare the range again.")
        with Image.open(anchor_path) as image:
            if image.size != (request["width"], request["height"]):
                raise ValueError("Replacement boundary images must match the master dimensions.")
        request[key] = {"path": str(anchor_path), "sha256": anchor["sha256"]}
    request["audio_descriptor_path"] = str(sequence._source_path(request["audio_descriptor_path"], path))
    audio = sequence._audio_descriptor(request["audio_descriptor_path"], require_approved=True)
    rate = int(audio["sample_rate"])
    request["audio_start_sample"] = int(audio["excerpt_start_sample"]) + round(start * rate / 24)
    request["audio_end_sample"] = int(audio["excerpt_start_sample"]) + round(end * rate / 24)
    if request["audio_end_sample"] > int(audio["excerpt_end_sample"]):
        raise ValueError("The replacement extends past the approved soundtrack.")
    request["native_frame_count"] = sequence.align_frame_count(max(5, end - start))
    return request, audio


def _range_prompt(request):
    duration = (request["end_frame"] - request["start_frame"]) / 24
    use_first_frame = request.get("use_first_frame", True)
    use_last_frame = request.get("use_last_frame", True)
    if use_first_frame and use_last_frame:
        alignment = (
            "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
            "0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the "
            f"{duration:.2f}-second mark of the target video.\n\n"
        )
    elif use_first_frame or use_last_frame:
        alignment = (
            f"For the target video, at {0 if use_first_frame else duration:.2f} seconds into the target video, "
            "<Picture 1> (from [Shot 1]) is fully referenced.\n\n"
        )
    else:
        alignment = ""
    if request.get("workflow") == "camera":
        direction = {
            "hold": "Hold the chosen camera angle stationary while the scene's action continues.",
            "move": "Move the camera continuously between the supplied views, following the requested direction.",
            "cut": "Begin immediately at the chosen new viewpoint and hold it steady. The editor inserts the cut at the segment boundary; do not create a transition, morph, or internal cut.",
        }[request["camera"]["mode"]]
        anchors = (" Begin at the supplied opening image." if request.get("use_first_frame", True) else "")
        anchors += (" Arrive at the supplied ending image." if request.get("use_last_frame", True) else "")
        return (alignment + direction + " " + request["camera"].get("instructions", "")
                + " Preserve the scene's subjects, appearance, lighting and ongoing action." + anchors
                + "\n\n" + request["prompt"].strip() + f"\nThis interval lasts {duration:.6f} seconds at 24 fps.")
    if use_first_frame and not use_last_frame:
        return alignment + (
            "Begin at the supplied opening image, preserving its visual style, subject identities, lighting and initial camera framing. "
            "Continue the requested action and camera movement forward to a new final state."
            "\n\n" + request["prompt"].strip() +
            f"\nThis interval lasts {duration:.6f} seconds at 24 fps."
        )
    if not use_first_frame:
        direction = (
            "Develop the requested action so it arrives naturally at the supplied ending image. "
            "Preserve its visual style, subject identities, lighting and final camera framing."
            if use_last_frame else
            "Create the requested scene with coherent action and camera movement throughout the interval."
        )
        return alignment + direction + "\n\n" + request["prompt"].strip() + f"\nThis interval lasts {duration:.6f} seconds at 24 fps."
    return alignment + (
        "Create the movement between the supplied opening and ending images. "
        "Preserve their visual style, subject identities, lighting and camera framing."
        "\n\n" + request["prompt"].strip() +
        f"\nThis interval lasts {duration:.6f} seconds at 24 fps. Begin at the anchored opening frame and arrive at the anchored ending frame within this interval."
    )


def _anchor_image(anchor):
    with Image.open(anchor["path"]) as image:
        values = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.float32).copy() / 255.0
    return torch.from_numpy(values).unsqueeze(0)


def _sample_range(request, model, clip, reference_vae, recipe, measurements, progress=None):
    frame_keys = [key for key in ("first_frame", "last_frame") if request.get("use_" + key, True)]
    if progress is not None:
        progress.update("preparing", "Preparing frame guidance")
    with sequence._measure_stage(measurements, "reference_preparation"):
        anchors = {key: _anchor_image(request[key]) for key in frame_keys}
        width, height = request["generation_width"], request["generation_height"]
        if (width, height) != (request["width"], request["height"]):
            left, top = request["crop_left"], request["crop_top"]
            padding = (left, width - request["width"] - left, top, height - request["height"] - top)
            anchors = {key: torch.nn.functional.pad(image.permute(0, 3, 1, 2), padding, mode="replicate").permute(0, 2, 3, 1).contiguous() for key, image in anchors.items()}
    if progress is not None:
        progress.update("conditioning", "Reading the prompt and frame guidance")
    with sequence._measure_stage(measurements, "conditioning_including_native_encoder_loading"):
        positive, latent = MiniMaxH3ImageToVideo.execute(clip, reference_vae, _range_prompt(request), width, height, request["native_frame_count"], **anchors).result
        if request.get("use_last_frame", True):
            keyframes = [dict(frame) for frame in positive[0][1]["minimax_keyframes"]]
            keyframes[-1]["resolved_frame_index"] = request["end_frame"] - request["start_frame"] - 1
            positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
        if request.get("semantic_bridge_enabled", False) and request.get("semantic_bridge_strength", 0.1) > 0:
            positive, = _semantic_bridge_node()().apply(positive, distilled_adapter=SEMANTIC_BRIDGE_ADAPTER,
                alpha=request["semantic_bridge_strength"], magnitude_match="per_token")
    if progress is not None:
        progress.update("sampling", "Generating replacement")
    with sequence._measure_stage(measurements, "sampling_including_native_diffusion_loading"):
        guider, = sequence.BasicGuider.execute(model, positive).result
        noise, = sequence.RandomNoise.execute(request["seed"]).result
        sampler, = sequence.KSamplerSelect.execute(recipe["sampler"]).result
        sigmas, = sequence.BasicScheduler.execute(model, recipe["scheduler"], recipe["steps"], recipe["denoise"]).result
        sampled, _ = sequence.SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent).result
        video, _ = sampled["samples"].unbind()
        return {"video": video.detach().cpu().contiguous()}


class _RangeCropDecoder:
    def __init__(self, decoder, request):
        self.decoder = decoder
        self.width, self.height = request["width"], request["height"]
        self.left, self.top = request["crop_left"], request["crop_top"]
        self.generation_width, self.generation_height = request["generation_width"], request["generation_height"]

    def iter_decode_frames(self, latent, max_frames=8):
        iterator = self.decoder.iter_decode_frames(latent, max_frames=max_frames)
        try:
            for frames in iterator:
                if tuple(frames.shape[1:]) != (self.generation_height, self.generation_width, 3):
                    raise ValueError("Decoded replacement dimensions differ from the padded generation canvas.")
                yield frames[:, self.top:self.top + self.height, self.left:self.left + self.width, :].contiguous()
        finally:
            iterator.close()


class VideoStudioH3RangeRender:
    @classmethod
    def INPUT_TYPES(cls):
        inputs = dict(sequence.H3SequenceRender.INPUT_TYPES()["required"])
        inputs.pop("selected_shot_ids")
        inputs.pop("audio_vae")
        inputs["range_manifest_path"] = inputs.pop("sequence_manifest_path")
        inputs["recipe"] = ("STRING", {"default": RECIPE_NAME})
        return {"required": inputs, "optional": {"prompt_override": ("STRING", {"default": "", "multiline": True, "forceInput": True})}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("range_descriptor_path", "report")
    FUNCTION = "render"
    CATEGORY = sequence.CATEGORY
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def render(self, range_manifest_path, model, clip, reference_vae, decoder_vae, recipe, model_fingerprint, output_directory, prompt_override=""):
        started = time.monotonic()
        progress = sequence._ProcessingProgress(output_directory, range_manifest_path)
        progress.update("preparing", "Checking replacement sources")
        request, audio = _range_request(range_manifest_path)
        original_prompt = request["prompt"]
        if not isinstance(prompt_override, str) or len(prompt_override) > 12000:
            raise ValueError("The expanded replacement instruction must be text of at most 12000 characters.")
        if request.get("prompt_builder_enabled", False) and not prompt_override.strip():
            raise ValueError("Prompt builder did not return an expanded instruction. Try again or turn Prompt builder off.")
        if prompt_override.strip():
            request = {**request, "prompt": prompt_override.strip()}
        if recipe != RECIPE_NAME:
            raise ValueError("Use the FastH3 4-step range recipe for replacement generation.")
        if not model.get_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "fast_h3_vsa"):
            raise ValueError("The FastH3 VSA patch is missing. Use the range model loader.")
        if not callable(getattr(decoder_vae, "iter_decode_frames", None)):
            raise ValueError("Select the updated optimized TRT decoder with streaming frame support.")
        settings = dict(RECIPE, name=recipe)
        provenance = _model_provenance(model_fingerprint)
        model_identity = sequence._digest({key: value for key, value in provenance.items() if key not in ("decoder_engine", "measurements")})
        guide_path = sequence._source_path(audio["guide_path"], request["audio_descriptor_path"])
        guide_hash = sequence._file_hash(guide_path)
        if audio.get("guide_file_sha256") and guide_hash != audio["guide_file_sha256"]:
            raise ValueError("The audio guide file changed after approval.")
        resolved_prompt = _range_prompt(request)
        bridge_fingerprint = _semantic_bridge_fingerprint(request)
        vsa_directory = Path(__file__).resolve().parent.parent / "ComfyUI-FastH3-VSA"
        implementation = {"range_sha256": sequence._file_hash(__file__), "sequence": sequence._sampling_implementation(), "vsa": {name: sequence._file_hash(vsa_directory / name) for name in ("nodes.py", "vsa.py")}, "comfy_kitchen": importlib.metadata.version("comfy-kitchen")}
        if bridge_fingerprint is not None:
            implementation["semantic_bridge"] = bridge_fingerprint
        identity = sequence._digest({"request": request, "resolved_prompt": resolved_prompt, "guide_sha256": guide_hash, "model": model_identity, "recipe": settings, "implementation": implementation})
        root = Path(output_directory).resolve()
        directory = sequence._artifact_path(root, f"range_generations/{identity}")
        directory.mkdir(parents=True, exist_ok=True)
        generation_path = directory / "generation.json"
        generation = sequence._valid_stage(generation_path, identity, ("latent_path",))
        measurements = {}
        generation_reused = generation is not None
        sequence.mm.throw_exception_if_processing_interrupted()
        if generation is None:
            sampled = _sample_range(request, model, clip, reference_vae, settings, measurements, progress)
            progress.update("saving", "Saving generated replacement")
            with sequence._measure_stage(measurements, "latent_persistence"):
                latent_path, latent_hash = sequence._save_generation_latents(directory, sampled)
                del sampled
            generation = {"identity": identity, "latent_path": str(latent_path), "latent_path_sha256": latent_hash, "model_provenance": provenance, "sampling_implementation": implementation, "measurements": measurements}
            sequence._atomic_json(generation_path, generation)
        count = request["end_frame"] - request["start_frame"]
        decoder_identity = sequence._model_file_hash(decoder_vae.first_stage_model.decoder_runner.model_path)
        decode_id = sequence._digest({"latent_sha256": generation["latent_path_sha256"], "decoder_sha256": decoder_identity, "retained_frames": count,
                                      "dimensions": [request["width"], request["height"]], "crop": [request["crop_left"], request["crop_top"]], "format": "ffv1-gbrp16le-v1"})
        decoded = sequence._artifact_path(root, f"range_plates/{decode_id}")
        plate_path, tail_path = decoded / "clean.mkv", decoded / "tail.safetensors"
        plate_report = decoded / "plate.json"
        progress.update("validating", "Checking saved replacement frames")
        plate = sequence._valid_clean_plate(plate_report, decode_id, count, request["width"], request["height"])
        decode_reused = plate is not None
        if plate is None:
            decoded.mkdir(parents=True, exist_ok=True)
            timings = {}
            progress.update("decoding", "Decoding replacement frames", 0, count)
            plate_decoder = _RangeCropDecoder(decoder_vae, request) if (request["width"], request["height"]) != (request["generation_width"], request["generation_height"]) else decoder_vae
            with sequence._measure_stage(measurements, "decode_and_clean_plate_persistence"):
                probe = sequence._clean_plate(generation["latent_path"], plate_decoder, plate_path, tail_path, count, request["width"], request["height"], timings,
                    lambda current, total: progress.update("decoding", "Decoding replacement frames", current, total))
            progress.update("saving", "Saving finished replacement")
            measurements["decode_and_clean_plate_persistence"].update(timings)
            plate = {"identity": decode_id, "path": str(plate_path), "path_sha256": sequence._file_hash(plate_path), "tail_path": str(tail_path), "tail_path_sha256": sequence._file_hash(tail_path), "media_probe": probe}
            sequence._atomic_json(plate_report, plate)
        report = {key: request[key] for key in ("id", "start_frame", "end_frame", "prompt", "source_fingerprint", "width", "height", "fps", "seed", "use_first_frame", "use_last_frame", "semantic_bridge_enabled", "semantic_bridge_strength")}
        if request["use_first_frame"]:
            report["first_frame"] = request["first_frame"]
        if request["use_last_frame"]:
            report["last_frame"] = request["last_frame"]
        if request.get("workflow") == "camera":
            report.update(workflow="camera", camera=request["camera"])
        report["generation_canvas"] = {key: request[key] for key in ("generation_width", "generation_height", "crop_left", "crop_top")}
        if "base_fingerprint" in request:
            report["base_fingerprint"] = request["base_fingerprint"]
        report.update(schema="video_studio.range_take.v1", path=plate["path"], sha256=plate["path_sha256"], frame_count=count, native_frame_count=request["native_frame_count"], request_path=str(Path(range_manifest_path).resolve()), audio_descriptor_path=request["audio_descriptor_path"], media_probe=plate["media_probe"], recipe=settings, provenance={"generation_identity": identity, "decode_identity": decode_id, "guide_file_sha256": guide_hash, "audio_start_sample": request["audio_start_sample"], "audio_end_sample": request["audio_end_sample"], "resolved_prompt": resolved_prompt}, measurements={"stages": measurements, "generation_reused": generation_reused, "decode_reused": decode_reused, "wall_seconds": time.monotonic() - started})
        report["provenance"].update(original_prompt=original_prompt, expanded_prompt=prompt_override.strip(), prompt_builder_enabled=bool(prompt_override.strip()))
        if bridge_fingerprint is not None:
            report["provenance"]["semantic_bridge"] = bridge_fingerprint
        report_path = sequence._artifact_path(root, f"range_takes/{identity}.json")
        sequence._atomic_json(report_path, report)
        progress.update("complete", "Replacement saved", count, count)
        return {"ui": {"video_studio": [{"range_descriptor_path": str(report_path)}]}, "result": (str(report_path), sequence._json({"id": request["id"], "frame_count": count, "generation_reused": generation_reused, "decode_reused": decode_reused}))}


class VideoStudioFastH3RangeModels:
    @classmethod
    def INPUT_TYPES(cls):
        inputs = sequence.VideoStudioH3Models.INPUT_TYPES()["required"]
        return {"required": {
            "recipe": ([RECIPE_NAME],),
            "diffusion_model": ([FAST_MODEL],),
            "text_encoder": inputs["text_encoder"],
            "reference_vae": inputs["reference_vae"],
            "decoder_engine": inputs["decoder_engine"],
        }}

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "VAE", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "reference_vae", "decoder_vae", "model_fingerprint", "resolved_recipe")
    FUNCTION = "load"
    CATEGORY = sequence.CATEGORY

    @staticmethod
    def _files(diffusion_model, text_encoder, reference_vae):
        selections = (("diffusion_model", "diffusion_models", diffusion_model), ("text_encoder", "text_encoders", text_encoder), ("reference_vae", "vae", reference_vae))
        return [{"role": role, "path": str(Path(sequence.folder_paths.get_full_path_or_raise(folder, name)).resolve()), "sha256": sequence._model_file_hash(sequence.folder_paths.get_full_path_or_raise(folder, name))} for role, folder, name in selections]

    @classmethod
    def IS_CHANGED(cls, recipe, diffusion_model, text_encoder, reference_vae, decoder_engine):
        files = cls._files(diffusion_model, text_encoder, reference_vae)
        decoder_hash = sequence._model_file_hash(sequence.folder_paths.get_full_path_or_raise("vae", decoder_engine))
        return sequence._digest({"recipe": recipe, "files": files, "decoder": decoder_hash, "implementation": sequence._file_hash(__file__)})

    def load(self, recipe, diffusion_model, text_encoder, reference_vae, decoder_engine):
        if recipe != RECIPE_NAME:
            raise ValueError("Choose the FastH3 4-step range recipe.")
        for name in ("FastH3VSAPatch", "MiniMaxH3TRTVAEOptimizedLoader"):
            if name not in sequence.core_nodes.NODE_CLASS_MAPPINGS:
                raise ValueError(f"Range generation requires the installed {name} node; restart ComfyUI after enabling its pack.")
        measurements = {}
        with sequence._measure_stage(measurements, "model_fingerprinting"):
            files = self._files(diffusion_model, text_encoder, reference_vae)
            decoder_path = sequence.folder_paths.get_full_path_or_raise("vae", decoder_engine)
            provenance = {"schema": "video_studio.fasth3_range_models.v1", "files": files, "vsa": dict(VSA_SETTINGS), "recipe": recipe, "decoder_engine": {"path": decoder_path, "sha256": sequence._model_file_hash(decoder_path)}}
            _model_provenance(sequence._json(provenance))
        with sequence._measure_stage(measurements, "diffusion_and_vsa_loader"):
            model, = sequence.core_nodes.UNETLoader().load_unet(diffusion_model, "default")
            model, preflight = sequence.core_nodes.NODE_CLASS_MAPPINGS["FastH3VSAPatch"]().patch(model, **VSA_SETTINGS)
        with sequence._measure_stage(measurements, "text_encoder_loader"):
            clip, = sequence.core_nodes.CLIPLoader().load_clip(text_encoder, "minimax", "default")
        with sequence._measure_stage(measurements, "vae_loaders"):
            reference, = sequence.core_nodes.VAELoader().load_vae(reference_vae)
            decoder, = sequence.core_nodes.NODE_CLASS_MAPPINGS["MiniMaxH3TRTVAEOptimizedLoader"]().load_vae(decoder_engine, "None", 4)
        provenance.update(measurements=measurements, preflight=preflight)
        return model, clip, reference, decoder, sequence._json(provenance), recipe


NODE_CLASS_MAPPINGS = {"VideoStudioH3RangeRender": VideoStudioH3RangeRender, "VideoStudioFastH3RangeModels": VideoStudioFastH3RangeModels}
