"""Write finite matched H3 qualification jobs without loading models or queueing work."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

APP_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

import folder_paths
import video_studio_sequence as studio
from utils.extra_config import load_extra_path_config


def _model_selections(provenance, recipe):
    folders = {"diffusion_model": "diffusion_models", "lora": "loras", "text_encoder": "text_encoders", "reference_vae": "vae", "audio_vae": "vae", "decoder_engine": "vae"}
    files = {item["role"]: item["path"] for item in provenance["files"]}
    files["decoder_engine"] = provenance["decoder_engine"]["path"]
    selections = {"recipe": recipe}
    for role, path in files.items():
        path = Path(path).resolve(strict=True)
        roots = [Path(value).resolve() for value in folder_paths.get_folder_paths(folders[role])]
        root = next((root for root in roots if path.is_relative_to(root)), None)
        if root is None:
            raise ValueError(f"Qualification model artifact is outside its configured model folders: {role}")
        selections[role] = str(path.relative_to(root))
    return selections


def _planned_cache(plan, recipe, provenance, cache_directory):
    settings = {**studio.RECIPES[recipe], "name": recipe}
    provenance = {**provenance, "recipe": recipe, "lora_strength": settings["lora_strength"]}
    model_fingerprint = studio._digest({key: value for key, value in provenance.items() if key not in ("decoder_engine", "measurements")})
    audio = studio._audio_descriptor(plan["audio_descriptor_path"], require_approved=True)
    checked = copy.deepcopy(plan)
    studio._validate_sequence(checked, audio)
    guide_path = studio._source_path(audio["guide_path"], plan["audio_descriptor_path"])
    decoder = {"engine_sha256": provenance["decoder_engine"]["sha256"], "stream_contract": studio.VERSION}
    result, tail_hash = [], None
    for shot in checked["shots"]:
        if shot["boundary"] == "continue" and tail_hash is None:
            result.append({"id": shot["id"], "generation_identity": None, "decode_identity": None, "state": "waiting for the preceding exact float tail", "depends_on": result[-1]["id"]})
            continue
        guide = studio._read_audio_slice(guide_path, shot["audio_start_sample"], shot["audio_end_sample"], audio["sample_rate"])
        local_hash = hashlib.sha256(guide["waveform"].numpy().tobytes()).hexdigest()
        del guide
        spec = {"version": studio.VERSION, "sampling_sha256": studio._digest(studio._sampling_implementation()), "prompt": shot["prompt"], "seed": shot["seed"], "references": [{"sha256": ref["sha256"], "role": ref["role"]} for ref in shot["references"]], "reference_layout": shot["reference_layout"], "tail_sha256": tail_hash if shot["boundary"] == "continue" else None, "local_audio_sha256": local_hash, "sample_rate": audio["sample_rate"], "width": plan["width"], "height": plan["height"], "frames": shot["native_frame_count"], "model_fingerprint": model_fingerprint, "recipe": settings}
        identity = studio._digest(spec)
        generation = studio._valid_stage(cache_directory / "generations" / identity / "generation.json", identity, ("latent_path",))
        decode_identity, decoded, tail_hash = None, None, None
        if generation:
            decode_identity = studio._digest({"latent_sha256": generation["latent_path_sha256"], "decoder": decoder, "retained_frames": shot["end_frame"] - shot["start_frame"], "format": "ffv1-gbrp16le-v1"})
            decoded = studio._valid_stage(cache_directory / "plates" / decode_identity / "plate.json", decode_identity, ("path", "tail_path"))
            if decoded:
                tail_hash = decoded["tail_path_sha256"]
        result.append({"id": shot["id"], "generation_identity": identity, "generation_spec": spec, "generation_cached": generation is not None, "decode_identity": decode_identity, "decode_cached": decoded is not None, "state": "cached" if decoded else "native latent required for decode key" if not generation else "decode required"})
    return result


def _render_job(plan_path, selections, cache_directory):
    return {
        "1": {"class_type": "VideoStudioH3Models", "inputs": selections},
        "2": {"class_type": "H3SequenceRender", "inputs": {"sequence_manifest_path": str(plan_path), "model": ["1", 0], "clip": ["1", 1], "reference_vae": ["1", 2], "audio_vae": ["1", 3], "decoder_vae": ["1", 4], "model_fingerprint": ["1", 5], "recipe": ["1", 6], "output_directory": str(cache_directory), "selected_shot_ids": "[]"}},
        "3": {"class_type": "SplatStageVideoStudioRun", "inputs": {"stage": "Render", "takes": ["2", 0]}},
    }


def _exact_audio(path, frames):
    audio = studio._audio_descriptor(path, require_approved=True)
    samples = frames * audio["sample_rate"] // 24
    if audio["excerpt_end_sample"] - audio["excerpt_start_sample"] != samples or audio.get("delivery_sample_count", samples) != samples:
        raise ValueError("The approved audio delivery must exactly match the qualification frame count.")
    return audio


def build_cases(baseline_sequence, model_provenance_path, output_directory, audio_descriptor_path=None, dialogue_descriptor_path=None, references_json=None, cache_directory=None, continuation_audio_descriptor_path=None):
    baseline_path = Path(baseline_sequence).resolve(strict=True)
    baseline = studio._read(baseline_path, "video_studio.sequence.v1")
    if len(baseline["shots"]) != 1 or baseline["total_frames"] != 192 or baseline.get("approved") is not True:
        raise ValueError("The qualification baseline must be an approved single eight-second shot.")
    audio_path = str(Path(audio_descriptor_path or baseline["audio_descriptor_path"]).resolve(strict=True))
    audio = _exact_audio(audio_path, 192)
    studio._validate_sequence(copy.deepcopy(baseline), audio)
    baseline_audio = _exact_audio(baseline["audio_descriptor_path"], 192)
    first = baseline["shots"][0]
    baseline_guide = studio._read_audio_slice(studio._source_path(baseline_audio["guide_path"], baseline["audio_descriptor_path"]), first["audio_start_sample"], first["audio_end_sample"], baseline_audio["sample_rate"])
    selected_guide = studio._read_audio_slice(studio._source_path(audio["guide_path"], audio_path), first["audio_start_sample"], first["audio_end_sample"], audio["sample_rate"])
    if not baseline_guide["waveform"].equal(selected_guide["waveform"]):
        raise ValueError("The approved soundtrack changed the baseline's first eight seconds of guide audio.")
    del baseline_guide, selected_guide
    continuation_audio = None
    if continuation_audio_descriptor_path:
        continuation_audio_descriptor_path = str(Path(continuation_audio_descriptor_path).resolve(strict=True))
        continuation_audio = _exact_audio(continuation_audio_descriptor_path, 384)
        studio._validate_sequence(copy.deepcopy(baseline), continuation_audio)
        first_guide = studio._read_audio_slice(studio._source_path(baseline_audio["guide_path"], baseline["audio_descriptor_path"]), first["audio_start_sample"], first["audio_end_sample"], baseline_audio["sample_rate"])
        continuation_guide = studio._read_audio_slice(studio._source_path(continuation_audio["guide_path"], continuation_audio_descriptor_path), first["audio_start_sample"], first["audio_end_sample"], continuation_audio["sample_rate"])
        if not first_guide["waveform"].equal(continuation_guide["waveform"]):
            raise ValueError("The continuation soundtrack changed the baseline's first eight seconds of guide audio.")
        del first_guide, continuation_guide
    references = studio._references(references_json if references_json is not None else baseline["shots"][0]["references"], audio_path)
    if len(references) != 2 or references != baseline["shots"][0]["references"]:
        raise ValueError("Use the baseline's same two clean references and assigned roles for matched qualification.")
    source = studio._read(model_provenance_path)
    provenance = source.get("model_provenance", source)
    if provenance.get("schema") != "video_studio.model_recipe.v1" or provenance.get("recipe") != "Baseline 7-step" or provenance.get("lora_strength") != .75:
        raise ValueError("Provide recorded model provenance from the baseline7 loader or completed generation.")
    roles = {item["role"] for item in provenance["files"]}
    if roles != {"diffusion_model", "lora", "text_encoder", "reference_vae", "audio_vae"} or len(provenance["files"]) != 5:
        raise ValueError("Recorded model provenance must identify all five sampling artifacts.")
    for artifact in [*provenance["files"], provenance["decoder_engine"]]:
        if len(artifact["sha256"]) != 64 or any(character not in "0123456789abcdef" for character in artifact["sha256"]):
            raise ValueError("Recorded model provenance has an invalid artifact SHA256.")
    root = Path(output_directory).resolve()
    existing_path = root / "cases.json"
    if existing_path.is_file():
        existing = studio._read(existing_path, "video_studio.qualification_cases.v1")
        if existing.get("submitted"):
            raise ValueError("Qualification jobs have been submitted. Use a new output directory to preserve execution evidence and reviews.")
        for case in existing["cases"]:
            review = case["quality_review"]
            if review.get("status") != "pending" or any(value is not None for key, value in review.items() if key != "status"):
                raise ValueError("Qualification reviews have begun. Use a new output directory to preserve the reviewed manifest.")
    cache = Path(cache_directory).resolve() if cache_directory else baseline_path.parent.parent
    seed = int(baseline["shots"][0]["seed"])
    aspect = "16:9" if baseline["width"] > baseline["height"] else "9:16"
    dialogue, dialogue_issue = None, "No approved supplied-dialogue descriptor was provided."
    if dialogue_descriptor_path:
        dialogue = _exact_audio(dialogue_descriptor_path, 192)
        alignment = dialogue.get("alignment", {})
        if dialogue.get("performance_mode") != "On-screen dialogue" or alignment.get("status") != "verified" or not alignment.get("events"):
            raise ValueError("Dialogue qualification requires verified timing for an actual supplied recording.")
        start, end = dialogue["excerpt_start_sample"], dialogue["excerpt_start_sample"] + 8 * dialogue["sample_rate"]
        events = [event for event in alignment["events"] if event["start_sample"] < end and event["end_sample"] > start]
        if not events or any(event["start_sample"] < start or event["end_sample"] > end for event in events):
            dialogue_issue = "The locked eight-second dialogue window must contain complete verified speech events."
            dialogue = None
    cases = []
    for kind in ("performance", "product", "dialogue", "continuation"):
        for seed_index in range(1 if kind == "continuation" else 2):
            for recipe_index, recipe in enumerate(studio.RECIPES):
                case_id = f"{kind}-seed{seed_index + 1}-{'baseline7' if recipe_index == 0 else 'turbo4'}"
                entry = {"id": case_id, "kind": kind, "seed": seed + seed_index, "recipe": {**studio.RECIPES[recipe], "name": recipe}, "quality_review": {"status": "pending", "identity": None, "motion_and_anatomy": None, "camera_and_prompt": None, "fine_detail": None, "audio_performance": None, "continuity": None}, "technical_qualification_only": True}
                if kind == "dialogue" and dialogue is None:
                    entry.update({"status": "blocked", "reason": dialogue_issue})
                    cases.append(entry)
                    continue
                if kind == "continuation" and continuation_audio is None:
                    entry.update({"status": "blocked", "reason": "Continuation requires its own approved exact sixteen-second soundtrack excerpt, with the same starting sample and baseline guide audio."})
                    cases.append(entry)
                    continue
                if kind == "performance":
                    plan = copy.deepcopy(baseline)
                    plan["shots"][0]["seed"] = seed + seed_index
                    plan["audio_descriptor_path"] = audio_path
                elif kind == "continuation":
                    opening_brief = baseline["shots"][0]["prompt"].split("\nAction:", 1)[0].removeprefix("[Shot 1] ").strip()
                    plan = studio.build_sequence(continuation_audio_descriptor_path, studio._json({"brief": opening_brief + " Continue this same scene, appearance, lighting and composition without an editorial cut.", "shots": [{"id": baseline["shots"][0]["id"], "duration_seconds": 8, "seed": seed}, {"id": "performance-continue-02", "duration_seconds": 8, "seed": seed + 10, "boundary": "continue", "action": "Continue the same pose and motion from the preceding retained frame; lower the raised hand naturally while following the next audible phrase.", "camera": "Continue the smooth dolly and eye-level medium portrait composition without an editorial cut."}]}), studio._json(references), aspect_ratio=aspect, duration_seconds=16)
                    plan["shots"][0] = copy.deepcopy(baseline["shots"][0])
                else:
                    prompt = "The adult presenter from the clean references carefully turns an unbranded clear glass product bottle with a dark cap, then places it upright on a polished dark pedestal. Preserve the presenter's appearance, bottle geometry, realistic finger contact, transparent glass and coherent specular reflections. Premium photoreal product advertisement." if kind == "product" else "The adult speaker from the clean references speaks the supplied recording naturally to camera. Preserve facial identity, natural teeth, relaxed hand gestures and conversational expression. This is spoken dialogue with the exact supplied words. The mouth stays naturally still during recorded silence."
                    item = {"id": f"{kind}-01", "duration_seconds": 8, "seed": seed + seed_index, "prompt": prompt, "action": "Perform the described action once with coherent hands and stable object geometry." if kind == "product" else "Speak only the verified supplied recording, with subtle natural head movement and appropriate pauses.", "camera": "A restrained eye-level medium close-up with a slow smooth dolly and readable face and hands."}
                    plan = studio.build_sequence(audio_path if kind == "product" else str(Path(dialogue_descriptor_path).resolve()), studio._json({"shots": [item]}), studio._json(references), aspect_ratio=aspect, duration_seconds=8)
                if case_id == "performance-seed1-baseline7":
                    plan_path = baseline_path
                else:
                    plan.update({"approved": True, "review_scope": "Technical qualification fixture; creative acceptance remains pending.", "qualification_case_id": case_id})
                    plan["identity"] = studio._digest({key: value for key, value in plan.items() if key not in ("identity", "approved")})
                    plan_path = root / "plans" / f"{case_id}.json"
                    studio._atomic_json(plan_path, plan)
                job_path = root / "jobs" / f"{case_id}.api.json"
                selections = _model_selections(provenance, recipe)
                studio._atomic_json(job_path, _render_job(plan_path, selections, cache))
                entry.update({"status": "ready", "sequence_manifest_path": str(plan_path), "api_job_path": str(job_path), "expected_takes_manifest_path": str(cache / "takes" / f"{plan['identity']}.json"), "model_selections": selections, "shot_seeds": [shot["seed"] for shot in plan["shots"]], "cache_stages": _planned_cache(plan, recipe, provenance, cache)})
                cases.append(entry)
    manifest = {"schema": "video_studio.qualification_cases.v1", "baseline_sequence_path": str(baseline_path), "model_provenance_path": str(Path(model_provenance_path).resolve()), "model_provenance_sha256": studio._file_hash(model_provenance_path), "cache_directory": str(cache), "cases": cases, "case_count": len(cases), "submitted": False, "quality_review_status": "pending", "release_rule": "Retain baseline7 unless every required matched case is reviewed without material regression and measured comparable end-to-end timing supports turbo4. Missing supplied dialogue or unfinished cases leave qualification incomplete. No unconstrained tuning.", "cache_note": "Expected generation keys use the current sampling implementation and recorded loader artifact hashes; the renderer revalidates actual model files before use. This planning tool does not reload or rehash model files. Decode keys require sampled latents and continuation keys require the preceding exact float tail. Cache presence here is provisional; rendering verifies observed plate media before reuse.", "timing_protocol": {"status": "pending", "matched_inputs": "Same 2MP orientation, 24fps frame count, prompt, references, local guide samples, seed, installed files and delivery settings within each recipe pair.", "load_state": "Record cold and warm model/engine state separately; compare matched states on the same idle machine.", "cache_hits": "A reused generation or decode is not a recipe benchmark. Original artifact measurements may document that run, but cache-reuse wall time must be excluded from speed comparisons.", "scopes": "Report Comfy prompt end-to-end, renderer wall time, native conditioning/loading, sampling/loading, TRT decode/CPU transfer, FFV1 conversion/write and finishing separately. Sampling steps are not end-to-end latency.", "memory": "Keep PyTorch allocated/reserved peaks, sampled process RSS and external GPU memory distinct. TRT and desktop memory need not appear in PyTorch allocated bytes.", "review_policy": "All creative reviews begin pending. Use a new output directory once reviews have begun; rebuilding may update predictions but must not erase reviewed evidence."}}
    path = root / "cases.json"
    studio._atomic_json(path, manifest)
    return str(path), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-sequence", required=True)
    parser.add_argument("--model-provenance-path", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--audio-descriptor-path")
    parser.add_argument("--continuation-audio-descriptor-path")
    parser.add_argument("--dialogue-descriptor-path")
    parser.add_argument("--references-json")
    parser.add_argument("--cache-directory")
    model_paths = APP_ROOT / "extra_model_paths.yaml"
    if model_paths.is_file():
        load_extra_path_config(str(model_paths))
    path, manifest = build_cases(**vars(parser.parse_args()))
    print(studio._json({"cases_path": path, "ready": sum(case["status"] == "ready" for case in manifest["cases"]), "blocked": sum(case["status"] == "blocked" for case in manifest["cases"]), "submitted": False}))


if __name__ == "__main__":
    main()
