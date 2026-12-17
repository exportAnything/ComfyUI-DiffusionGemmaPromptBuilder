"""Exclusive-GPU qualification; never queues work or changes an installed node."""

import argparse
import copy
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from unittest import mock

APP_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
sys.path.insert(2, str(Path(__file__).resolve().parent))

import av
import numpy as np
import torch

from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo, MiniMaxH3SigmaShift
from utils.extra_config import load_extra_path_config
from build_video_studio_qualification import _model_selections
import video_studio_sequence as studio


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_native_latents(public, private):
    channels = {}
    for name in ("video", "audio"):
        expected, actual = public[name], private[name]
        shape_equal = expected.shape == actual.shape
        dtype_equal = expected.dtype == actual.dtype
        finite = bool(torch.isfinite(expected).all() and torch.isfinite(actual).all())
        maximum, rmse = None, None
        if shape_equal and finite:
            error = expected.double() - actual.double()
            maximum = float(error.abs().max())
            rmse = float(error.square().mean().sqrt())
        channels[name] = {"public_shape": list(expected.shape), "private_shape": list(actual.shape), "public_dtype": str(expected.dtype), "private_dtype": str(actual.dtype), "shape_equal": shape_equal, "dtype_equal": dtype_equal, "finite": finite, "max_absolute_error": maximum, "rmse": rmse, "exact": shape_equal and dtype_equal and finite and torch.equal(expected, actual)}
    return {"channels": channels, "passed": all(channel["exact"] for channel in channels.values())}


def _check_parity_source(generation, implementation, loaded_provenance=None):
    if generation.get("sampling_implementation") != implementation:
        raise ValueError("Sampling source or native dependencies differ from the recorded baseline generation.")
    if loaded_provenance is not None:
        expected = generation["model_provenance"]
        signatures = []
        for provenance in (expected, loaded_provenance):
            artifacts = {item["role"]: (str(Path(item["path"]).resolve()), item["sha256"]) for item in provenance["files"]}
            artifacts["decoder_engine"] = (str(Path(provenance["decoder_engine"]["path"]).resolve()), provenance["decoder_engine"]["sha256"])
            signatures.append((artifacts, provenance["recipe"], provenance["lora_strength"], provenance["attention"]))
        if signatures[0] != signatures[1]:
            raise ValueError("Loaded model artifacts or settings differ from the recorded baseline generation.")


def _public_baseline_chain(shot, plan, guide, references, model, clip, reference_vae, audio_vae, measurements):
    with studio._measure_stage(measurements, "conditioning_including_native_encoder_loading"):
        positive, initial_latent = MiniMaxH3ReferenceToVideo.execute(clip, reference_vae, audio_vae, shot["prompt"], plan["width"], plan["height"], shot["native_frame_count"], "match", ref_images=references, ref_audios={"ref_audio_0": guide}).result
    with studio._measure_stage(measurements, "sampling_including_native_diffusion_loading"):
        shifted, = MiniMaxH3SigmaShift.execute(model, 12.0, 3.0).result
        guider, = BasicGuider.execute(shifted, positive).result
        noise, = RandomNoise.execute(shot["seed"]).result
        sampler, = KSamplerSelect.execute("euler_ancestral").result
        sigmas, = BasicScheduler.execute(shifted, "simple", 7, 1.0).result
        output, _ = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, initial_latent).result
        video, audio = output["samples"].unbind()
        result = {"video": video.detach().cpu().contiguous(), "audio": audio.detach().cpu().contiguous()}
    return result


def native_worker_parity(args):
    # This command owns its process and must run with the Comfy GPU queue idle.
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("Preserve the existing qualification report; choose a new output path.")
    started = time.perf_counter()
    source_path = Path(args.sequence).resolve(strict=True)
    plan = studio._read(source_path, "video_studio.sequence.v1")
    audio = studio._audio_descriptor(plan["audio_descriptor_path"], require_approved=True)
    studio._validate_sequence(plan, audio)
    plan = copy.deepcopy(plan)
    plan["shots"] = [plan["shots"][0]]
    shot = plan["shots"][0]
    shot.update({"start_frame": 0, "end_frame": 5, "native_frame_count": 5, "audio_start_sample": audio["excerpt_start_sample"], "audio_end_sample": audio["excerpt_start_sample"] + round(5 * audio["sample_rate"] / 24), "boundary": "cut"})
    plan["total_frames"] = 5
    studio._validate_sequence(plan, audio)
    model_paths = APP_ROOT / "extra_model_paths.yaml"
    if model_paths.is_file():
        load_extra_path_config(str(model_paths))
    source_generation = studio._read(args.model_provenance)
    implementation = studio._sampling_implementation()
    _check_parity_source(source_generation, implementation)
    source_provenance = source_generation["model_provenance"]
    selections = _model_selections(source_provenance, "Baseline 7-step")
    kj = _module("video_studio_native_parity_kj", APP_ROOT / "custom_nodes/ComfyUI-KJNodes/nodes/model_optimization_nodes.py")
    trt = _module("video_studio_native_parity_trt", APP_ROOT / "custom_nodes/ComfyUI-H3VAE_TRT-Optimized/optimized_trt_node.py")
    studio.core_nodes.NODE_CLASS_MAPPINGS["PathchSageAttentionKJ"] = kj.PathchSageAttentionKJ
    studio.core_nodes.NODE_CLASS_MAPPINGS["MiniMaxH3TRTVAEOptimizedLoader"] = trt.MiniMaxH3TRTVAEOptimizedLoader
    model, clip, reference_vae, audio_vae, decoder, fingerprint, recipe = studio.VideoStudioH3Models().load(**selections)
    _check_parity_source(source_generation, implementation, json.loads(fingerprint))
    settings = studio.RECIPES[recipe]
    if (settings["steps"], settings["sampler"], settings["scheduler"], settings["denoise"], settings["video_shift"], settings["audio_shift"], settings["lora_strength"]) != (7, "euler_ancestral", "simple", 1.0, 12.0, 3.0, .75):
        raise ValueError("This finite parity command targets the documented seven-step baseline.")
    measurements = {"public": {}, "private": {}}
    report = {"schema": "video_studio.native_worker_parity.v1", "status": "running", "scope": "Actual 2MP native Ref2VA conditioning and seven-step sampling on the minimum five-frame shot. The public node chain is invoked independently from the private worker. This is numeric orchestration parity, not eight-second motion, continuity, soundtrack delivery or creative quality qualification. Shared image/audio preparation is not an independently reimplemented resize/resample reference.", "source_sequence_path": str(source_path), "source_sequence_sha256": studio._file_hash(source_path), "baseline_generation_path": str(Path(args.model_provenance).resolve()), "baseline_generation_sha256": studio._file_hash(args.model_provenance), "sampling_implementation": implementation, "qualification_tool_sha256": studio._file_hash(__file__), "model_provenance": json.loads(fingerprint), "baseline_sources_and_loaded_artifacts_match": True, "recipe": {**settings, "name": recipe}, "width": plan["width"], "height": plan["height"], "fps": 24, "frame_count": 5, "shot": shot, "guide_file_sha256": studio._file_hash(studio._source_path(audio["guide_path"], plan["audio_descriptor_path"])), "measurements": measurements, "sampler_output_index": 0, "timing_scope": "Public runs before private in one exclusive process with the same loaded model objects. Warmth/order differ, so these wall times are not a speed comparison.", "ambient_grad_enabled": torch.is_grad_enabled(), "ambient_inference_mode_enabled": torch.is_inference_mode_enabled()}
    if report["guide_file_sha256"] != audio.get("guide_file_sha256"):
        raise ValueError("The approved guide file hash changed.")
    studio._atomic_json(output, report)
    try:
        with studio._measure_stage(measurements["public"], "reference_preparation"):
            guide = studio._read_audio_slice(studio._source_path(audio["guide_path"], plan["audio_descriptor_path"]), shot["audio_start_sample"], shot["audio_end_sample"], audio["sample_rate"])
            references = studio._load_references(shot["references"], plan["width"], plan["height"], None)
        public = _public_baseline_chain(shot, plan, guide, references, model, clip, reference_vae, audio_vae, measurements["public"])
        del guide, references
        report["status"] = "public_complete"
        studio._atomic_json(output, report)
        private = studio._sample_shot(shot, plan, audio, model, clip, reference_vae, audio_vae, settings, None, measurements["private"])
        report.update(compare_native_latents(public, private))
        report.update({"status": "complete", "wall_seconds": time.perf_counter() - started})
        studio._atomic_json(output, report)
        return report
    finally:
        studio.mm.unload_all_models()


def compare_stream(iterator, reference_path, expected_shape, timings):
    cursor, maximum_error, squared_error, elements, largest_block = 0, 0.0, 0.0, 0, 0
    with Path(reference_path).open("rb") as reference:
        try:
            while True:
                started = time.perf_counter()
                block = next(iterator, None)
                timings["decode_and_cpu_transfer_seconds"] += time.perf_counter() - started
                if block is None:
                    break
                if not 0 < len(block) <= 8 or tuple(block.shape[1:]) != tuple(expected_shape[1:]) or block.device.type != "cpu" or block.dtype != torch.float32 or not block.is_contiguous():
                    raise ValueError("Streaming decoder violated the bounded IMAGE contract.")
                expected = np.fromfile(reference, dtype=np.float32, count=block.numel())
                if expected.size != block.numel():
                    raise ValueError("Streaming decoder yielded more frames than public decode.")
                error = (block - torch.from_numpy(expected.reshape(tuple(block.shape)))).abs()
                if not torch.isfinite(error).all():
                    raise ValueError("Decoder parity contains non-finite pixels.")
                maximum_error = max(maximum_error, float(error.max()))
                squared_error += float(error.double().square().sum())
                elements += error.numel()
                cursor += len(block)
                largest_block = max(largest_block, len(block))
        finally:
            iterator.close()
    return {"frames": cursor, "expected_frames": expected_shape[0], "largest_cpu_block": largest_block, "max_absolute_error": maximum_error, "rmse": (squared_error / max(1, elements)) ** 0.5, "exact": cursor == expected_shape[0] and maximum_error == 0.0}


def decoder_parity(args):
    module = _module("video_studio_trt_qualification", APP_ROOT / "custom_nodes/ComfyUI-H3VAE_TRT-Optimized/optimized_trt_node.py")
    vae, = module.MiniMaxH3TRTVAEOptimizedLoader().load_vae(args.engine, "None", 4)
    if vae.device.type != "cuda":
        raise RuntimeError("Decoder qualification requires the installed CUDA TensorRT engine.")
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema": "video_studio.decoder_qualification.v1", "engine": args.engine, "engine_sha256": studio._model_file_hash(vae.first_stage_model.decoder_runner.model_path), "decoder_sha256": studio._file_hash(module.__file__), "latent_shape_hw": [args.latent_height, args.latent_width], "scope": "Synthetic native-layout latents; public decode is written to a temporary float32 reference and released before bounded streaming comparison. First public call includes cold engine loading; timings do not establish video quality.", "cases": []}
    for tokens in args.tokens:
        generator = torch.Generator(device="cpu").manual_seed(args.seed + tokens)
        latent = torch.randn(1, 24, tokens, args.latent_height, args.latent_width, generator=generator, dtype=torch.float16)
        measurements = {}
        reference_path = output.with_name(f".{output.stem}.{tokens}.reference.f32")
        try:
            with studio._measure_stage(measurements, "public_decode"):
                expected = vae.decode(latent)
            expected_shape = tuple(expected.shape)
            with reference_path.open("wb") as handle:
                for start in range(0, len(expected), 8):
                    expected[start:start + 8].numpy().tofile(handle)
            del expected
            gc.collect()
            timing = {"decode_and_cpu_transfer_seconds": 0.0}
            with studio._measure_stage(measurements, "stream_decode_and_comparison"):
                comparison = compare_stream(vae.iter_decode_frames(latent, max_frames=8), reference_path, expected_shape, timing)
            measurements["stream_decode_and_comparison"].update(timing)
            report["cases"].append({"latent_tokens": tokens, **comparison, "measurements": measurements})
            studio._atomic_json(output, report)
        finally:
            reference_path.unlink(missing_ok=True)
    report["passed"] = all(case["exact"] for case in report["cases"])
    studio._atomic_json(output, report)
    return report


def _rtx_frames(path):
    if not path:
        return torch.rand(8, 1080, 1920, 3, generator=torch.Generator().manual_seed(2026)), (3840, 2160)
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(torch.from_numpy(frame.to_ndarray(format="rgb48le").astype(np.float32) / 65535))
            if len(frames) == 8:
                break
    if len(frames) != 8:
        raise ValueError("RTX qualification needs at least eight clean-plate frames.")
    images = torch.stack(frames)
    if tuple(images.shape[1:3]) == (1088, 1920):
        return images[:, 4:1084].contiguous(), (3840, 2160)
    if tuple(images.shape[1:3]) == (1920, 1088):
        return images[:, :, 4:1084].contiguous(), (2160, 3840)
    raise ValueError("RTX qualification requires a 1920x1088 or 1088x1920 clean plate.")


def rtx_initialization(args):
    module = _module("video_studio_rtx_qualification", APP_ROOT / "custom_nodes/comfyui_nvidia_rtx_nodes/__init__.py")
    images, (width, height) = _rtx_frames(args.plate)
    effect = module.nvvfx.VideoSuperRes
    calls = []

    def timed(name, original):
        def wrapped(self, *values, **kwargs):
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = original(self, *values, **kwargs)
            torch.cuda.synchronize()
            calls.append({"phase": name, "seconds": time.perf_counter() - started})
            return result
        return wrapped

    report = {"schema": "video_studio.rtx_qualification.v1", "node_sha256": studio._file_hash(module.__file__), "quality": "ULTRA", "block_frames": 8, "gpu_batch_frames": 2, "source": str(Path(args.plate).resolve()) if args.plate else "synthetic fixed pixels; performance measurement only", "output_dimensions": [width, height], "runs": [], "scope": "Unchanged installed RTX node. Only Python effect constructor/load/close are timed and restored after the run. Cold run is excluded from the repeated-initialization decision."}
    with mock.patch.object(effect, "__init__", timed("constructor", effect.__init__)), mock.patch.object(effect, "load", timed("load", effect.load)), mock.patch.object(effect, "close", timed("close", effect.close)):
        for index in range(args.runs):
            calls.clear()
            measurements = {}
            with studio._measure_stage(measurements, "rtx_node"):
                result, = module.RTXVideoSuperResolution.execute(images, {"resize_type": "target dimensions", "width": width, "height": height}, "ULTRA").result
            shape = list(result.shape)
            del result
            initialization = sum(call["seconds"] for call in calls)
            report["runs"].append({"index": index, "cold": index == 0, "output_shape": shape, "effect_lifecycle": list(calls), "initialization_seconds": initialization, "measurements": measurements})
            studio._atomic_json(args.output, report)
    warm = report["runs"][1:]
    ratio = sum(run["initialization_seconds"] for run in warm) / sum(run["measurements"]["rtx_node"]["wall_seconds"] for run in warm)
    report["warm_initialization_fraction"] = ratio
    report["session_helper_candidate"] = ratio > 0.05
    report["decision_note"] = "A fraction above 5% supports testing one execution-scoped effect session; it does not itself qualify output parity or justify production changes."
    studio._atomic_json(args.output, report)
    return report


def migrate_generation_cache(args):
    source_path = Path(args.generation_report).resolve(strict=True)
    source = studio._read(source_path)
    evidence_path = Path(args.evidence).resolve(strict=True)
    evidence = studio._read(evidence_path, "video_studio.sampling_migration_evidence.v1")
    snapshot = Path(evidence["source_snapshot_path"]).resolve(strict=True)
    if studio._file_hash(snapshot) != evidence["original_module_sha256"] or source["provenance"].get("runtime_sha256") != evidence["original_module_sha256"]:
        raise ValueError("The completed generation does not match the captured pre-edit source snapshot.")
    implementation = studio._sampling_implementation()
    if implementation != evidence["implementation"] or studio._sampling_implementation(snapshot) != implementation:
        raise ValueError("Sampling functions or native dependencies changed; this generation cannot migrate.")
    if source["identity"] != studio._digest(source["provenance"]) or studio._valid_stage(source_path, source["identity"], ("latent_path",)) is None:
        raise ValueError("The source generation identity or native latent hash is invalid.")
    spec = dict(source["provenance"])
    del spec["runtime_sha256"]
    spec["sampling_sha256"] = studio._digest(implementation)
    identity = studio._digest(spec)
    directory = studio._artifact_path(Path(args.cache_directory), f"generations/{identity}")
    directory.mkdir(parents=True, exist_ok=True)
    latent = directory / "samples.safetensors"
    if latent.exists():
        if studio._file_hash(latent) != source["latent_path_sha256"]:
            raise ValueError("The destination cache already contains different latent bytes.")
    else:
        os.link(source["latent_path"], latent)
    report = {**source, "identity": identity, "provenance": spec, "sampling_implementation": implementation, "latent_path": str(latent), "cache_key_migration": {"source_generation_identity": source["identity"], "evidence_path": str(evidence_path), "evidence_sha256": studio._file_hash(evidence_path), "latent_bytes_unchanged": True}}
    report_path = directory / "generation.json"
    studio._atomic_json(report_path, report)
    result = {"schema": "video_studio.cache_migration.v1", "passed": True, "generation_report": str(report_path), "source_retained": True, "native_latent_sha256": source["latent_path_sha256"]}
    studio._atomic_json(args.output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    decoder = subparsers.add_parser("decoder-parity")
    decoder.add_argument("--engine", default="h3vae_trt\\minimax_h3_vae_decoder.engine")
    decoder.add_argument("--latent-height", type=int, choices=(68, 120), default=68)
    decoder.add_argument("--latent-width", type=int, choices=(68, 120), default=120)
    decoder.add_argument("--tokens", type=int, nargs="+", choices=(1, 2, 7, 8, 37), default=[2, 8, 37])
    decoder.add_argument("--seed", type=int, default=2026)
    decoder.add_argument("--output", required=True)
    native = subparsers.add_parser("native-worker-parity")
    native.add_argument("--sequence", required=True)
    native.add_argument("--model-provenance", required=True)
    native.add_argument("--output", required=True)
    rtx = subparsers.add_parser("rtx-initialization")
    rtx.add_argument("--plate")
    rtx.add_argument("--runs", type=int, choices=range(3, 7), default=4)
    rtx.add_argument("--output", required=True)
    migration = subparsers.add_parser("migrate-generation-cache")
    migration.add_argument("--generation-report", required=True)
    migration.add_argument("--evidence", required=True)
    migration.add_argument("--cache-directory", required=True)
    migration.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.mode == "decoder-parity" and (args.latent_height, args.latent_width) not in ((68, 120), (120, 68)):
        parser.error("Decoder parity uses a 2MP landscape or portrait native latent.")
    operations = {"decoder-parity": decoder_parity, "native-worker-parity": native_worker_parity, "rtx-initialization": rtx_initialization, "migrate-generation-cache": migrate_generation_cache}
    report = operations[args.mode](args)
    print(json.dumps({"output": str(Path(args.output).resolve()), "passed": report.get("passed"), "session_helper_candidate": report.get("session_helper_candidate")}, indent=2))
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
