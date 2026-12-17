"""Archive a captured local history and its observed artifacts; never submit jobs."""

import argparse
import copy
import json
from pathlib import Path

from build_video_studio_qualification import studio


def capture(source_path, cases_path, case_id=None):
    source_path, cases_path = Path(source_path).resolve(strict=True), Path(cases_path).resolve(strict=True)
    payload = studio._read(source_path)
    if "structuredContent" in payload:
        payload = payload["structuredContent"]
    elif "content" in payload:
        payload = json.loads(next(item["text"] for item in payload["content"] if item["type"] == "text"))
    if "prompt" not in payload:
        if len(payload) != 1:
            raise ValueError("Capture exactly one completed prompt history.")
        payload = next(iter(payload.values()))
    prompt_id = payload["prompt"][1]
    if payload["status"]["completed"] is not True or payload["status"]["status_str"] != "success":
        raise ValueError("This receipt requires a completed successful local history.")
    messages = {name: info for name, info in payload["status"]["messages"]}
    start, end = messages["execution_start"]["timestamp"], messages["execution_success"]["timestamp"]
    root = cases_path.parent / "submissions"
    receipt_path = root / f"{prompt_id}.receipt.json"
    if receipt_path.exists():
        return studio._read(receipt_path)
    campaign = studio._read(cases_path)
    reviews = [copy.deepcopy(case["quality_review"]) for case in campaign["cases"]]
    index = studio._read(root / "index.json")

    def snapshot(label, value):
        path = root / f"{prompt_id}.{label}.json"
        if path.exists() and studio._read(path) != value:
            raise ValueError(f"Preserve the existing submission snapshot: {path}")
        studio._atomic_json(path, value)
        return {"path": str(path), "sha256": studio._file_hash(path)}

    history = snapshot("history", payload)
    row = {"prompt_id": prompt_id, "status": "success", "captured_source_path": str(source_path), "captured_source_sha256": studio._file_hash(source_path), "history_snapshot": history, "comfy_prompt_wall_seconds": (end - start) / 1000, "creative_review_status": "pending", "sampled_frame_observation": None}
    graph = payload["prompt"][2]
    renderer = next((node for node in graph.values() if node["class_type"] == "H3SequenceRender"), None)
    if renderer:
        plan_path = Path(renderer["inputs"]["sequence_manifest_path"])
        plan = studio._read(plan_path)
        case_id = case_id or plan.get("qualification_case_id")
        case = next(case for case in campaign["cases"] if case["id"] == case_id)
        paths = {item["takes_descriptor_path"] for output in payload["outputs"].values() for item in output.get("video_studio", []) if "takes_descriptor_path" in item}
        if len(paths) != 1:
            raise ValueError("The successful render must expose one takes descriptor.")
        takes_path = Path(paths.pop())
        takes = studio._read(takes_path, "video_studio.takes.v1")
        if Path(takes["sequence_manifest_path"]).resolve() != plan_path.resolve():
            raise ValueError("The observed takes no longer refer to the submitted sequence.")
        audio = studio._audio_descriptor(plan["audio_descriptor_path"], require_approved=True)
        timely = start <= takes_path.stat().st_mtime_ns / 1_000_000 <= end + 1000
        row.update({"case_id": case_id, "submitted_sequence_snapshot": snapshot("sequence", plan), "submitted_audio_snapshot": snapshot("audio", audio), "observed_takes_snapshot": snapshot("observed_takes", takes), "width": takes["width"], "height": takes["height"], "fps": takes["fps"], "retained_frames": takes["total_frames"], "renderer_wall_seconds": takes["elapsed_seconds"] if timely else None, "observed_takes_written_during_run": timely, "audio_excerpt_matches_video": audio["excerpt_end_sample"] - audio["excerpt_start_sample"] == takes["total_frames"] * audio["sample_rate"] // 24, "shots": [], "measurement_note": "Artifact bytes are hash-verified at capture. Per-call measurements are attributed only when the observed takes timestamp lies within this execution; archived original artifact measurements do not become cache-reuse timing."})
        cache = Path(renderer["inputs"]["output_directory"])
        for shot_index, take in enumerate(takes["shots"]):
            for key, hash_key in (("path", "sha256"), ("latent_path", "latent_sha256"), ("tail_path", "tail_path_sha256")):
                if studio._file_hash(take[key]) != take[hash_key]:
                    raise ValueError(f"The captured take artifact hash changed: {key}")
            generation = studio._read(cache / "generations" / take["provenance"]["generation_identity"] / "generation.json")
            plate = studio._read(cache / "plates" / take["provenance"]["decode_identity"] / "plate.json")
            if generation["latent_path_sha256"] != take["latent_sha256"] or plate["path_sha256"] != take["sha256"]:
                raise ValueError("A current stage report no longer describes the observed take's artifact bytes.")
            suffix = "" if len(takes["shots"]) == 1 else f".{shot_index:03d}"
            row["shots"].append({"id": take["id"], "generation_identity_at_run": take["provenance"]["generation_identity"], "generation_snapshot": snapshot("generation" + suffix, generation), "plate_snapshot": snapshot("plate" + suffix, plate), "recipe": take["recipe"], "plate_sha256": take["sha256"], "native_latent_sha256": take["latent_sha256"], "tail_sha256": take["tail_path_sha256"], "measurements": take["measurements"] if timely else None, "media_probe": take.get("media_probe")})
        if timely:
            reused = [take["measurements"]["generation_reused"] for take in takes["shots"]]
            decoded = [take["measurements"]["decode_reused"] for take in takes["shots"]]
            row["work_kind"] = "cache_reuse" if all(reused) and all(decoded) else "generated" if not any(reused) else "mixed_generated_and_reused" if not all(reused) else "decode_only"
        else:
            row["work_kind"] = "unattributed_observed_artifacts"
        if len(takes["shots"]) == 1:
            shot = row["shots"][0]
            row.update({key: shot[key] for key in ("generation_identity_at_run", "generation_snapshot", "plate_snapshot", "recipe", "plate_sha256", "native_latent_sha256")})
            row["stages"] = shot["measurements"]["stages"] if timely else None
        case.setdefault("submissions", []).append({"prompt_id": prompt_id, "status": "success", "work_kind": row["work_kind"], "comfy_prompt_wall_seconds": row["comfy_prompt_wall_seconds"], "receipt_path": str(receipt_path)})
        case["execution_status"] = "generated" if row["work_kind"] in ("generated", "mixed_generated_and_reused") or case.get("execution_status") == "generated" else row["work_kind"]
        index["runs"].append(row)
        index.update(run_count=len(index["runs"]), generated_runs=sum(run["work_kind"] in ("generated", "mixed_generated_and_reused") for run in index["runs"]), cache_reuse_runs=sum(run["work_kind"] == "cache_reuse" for run in index["runs"]))
        campaign.update(submitted=True, submission_count=len(index["runs"]))
    else:
        paths = {item["audio_descriptor_path"] for output in payload["outputs"].values() for item in output.get("video_studio", []) if "audio_descriptor_path" in item}
        if len(paths) != 1:
            raise ValueError("The auxiliary soundtrack history must expose one audio descriptor.")
        audio_path = Path(paths.pop())
        audio = studio._read(audio_path, "video_studio.audio.v1")
        delivery = studio._source_path(audio["delivery_path"], audio_path)
        row.update({"case_id": case_id, "work_kind": "soundtrack_review_preview", "audio_snapshot": snapshot("audio", audio), "delivery_path": str(delivery), "delivery_sha256": studio._file_hash(delivery), "audio_approved": audio["approved"], "note": "Auxiliary Director soundtrack preview; excluded from the fourteen H3 cases and H3 generation counts."})
        index.setdefault("auxiliary_runs", []).append(row)
    if reviews != [case["quality_review"] for case in campaign["cases"]]:
        raise AssertionError("Capturing submission evidence changed creative decisions.")
    studio._atomic_json(receipt_path, row)
    studio._atomic_json(root / "index.json", index)
    studio._atomic_json(cases_path, campaign)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-path", required=True)
    parser.add_argument("--cases-path", required=True)
    parser.add_argument("--case-id")
    receipt = capture(**vars(parser.parse_args()))
    print(studio._json({key: receipt[key] for key in ("prompt_id", "work_kind", "comfy_prompt_wall_seconds")}))


if __name__ == "__main__":
    main()
