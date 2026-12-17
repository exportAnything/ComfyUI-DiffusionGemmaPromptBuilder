"""Correct technical fixture delivery clocks without replacing submitted plans or takes."""

import argparse
import copy
from pathlib import Path

from build_video_studio_qualification import _exact_audio, _planned_cache, _render_job, studio


def normalize_plan(plan, source_path, target_path):
    source = studio._audio_descriptor(source_path, require_approved=True)
    target = _exact_audio(target_path, plan["total_frames"])
    keys = ("waveform_sha256", "hash_format", "guide_waveform_sha256", "sample_rate", "sample_count", "excerpt_start_sample", "performance_mode", "alignment")
    if any(source.get(key) != target.get(key) for key in keys):
        raise ValueError("Audio boundary normalization cannot change the source, guide waveform, start, performance mode or alignment.")
    source_guide = studio._source_path(source["guide_path"], source_path)
    target_guide = studio._source_path(target["guide_path"], target_path)
    source_sha, target_sha = studio._file_hash(source_guide), studio._file_hash(target_guide)
    if source_sha != source.get("guide_file_sha256") or target_sha != target.get("guide_file_sha256") or source_sha != target_sha:
        raise ValueError("Audio boundary normalization requires verified identical guide files.")
    updated = copy.deepcopy(plan)
    updated["audio_descriptor_path"] = str(Path(target_path).resolve(strict=True))
    studio._validate_sequence(updated, target)
    if updated["shots"] != plan["shots"]:
        raise ValueError("Audio boundary normalization changed an approved shot; review it separately.")
    updated["identity"] = studio._digest({key: value for key, value in updated.items() if key not in ("identity", "approved")})
    return updated, {"source_audio_path": str(source_path), "source_audio_sha256": studio._file_hash(source_path), "target_audio_path": str(target_path), "target_audio_sha256": studio._file_hash(target_path), "guide_file_sha256": target_sha, "guide_waveform_sha256": target.get("guide_waveform_sha256"), "verified_equal_fields": list(keys), "source_excerpt_end_sample": source["excerpt_end_sample"], "target_excerpt_end_sample": target["excerpt_end_sample"], "shot_fields_unchanged": True}


def normalize_campaign(cases_path, eight_second_audio, sixteen_second_audio):
    path = Path(cases_path).resolve(strict=True)
    original_bytes = path.read_bytes()
    campaign = studio._read(path, "video_studio.qualification_cases.v1")
    before = copy.deepcopy(campaign)
    root = path.parent / "audio_boundary_normalization"
    if root.exists():
        raise ValueError("This campaign already has a normalization record; preserve it and inspect the existing jobs.")
    _exact_audio(eight_second_audio, 192)
    _exact_audio(sixteen_second_audio, 384)
    source = studio._read(campaign["model_provenance_path"])
    provenance = source.get("model_provenance", source)
    cache = Path(campaign["cache_directory"])
    records, writes = [], []
    for case in campaign["cases"]:
        if case["status"] != "ready":
            continue
        old_path = Path(case["sequence_manifest_path"])
        old_plan = studio._read(old_path, "video_studio.sequence.v1")
        target = sixteen_second_audio if case["kind"] == "continuation" else old_plan["audio_descriptor_path"] if case["kind"] == "dialogue" else eight_second_audio
        _exact_audio(target, old_plan["total_frames"])
        if Path(target).resolve() == Path(old_plan["audio_descriptor_path"]).resolve():
            records.append({"case_id": case["id"], "changed": False, "sequence_manifest_path": str(old_path), "exact_delivery_frames": old_plan["total_frames"]})
            continue
        plan, evidence = normalize_plan(old_plan, old_plan["audio_descriptor_path"], target)
        old_cache = _planned_cache(old_plan, case["recipe"]["name"], provenance, cache)
        new_cache = _planned_cache(plan, case["recipe"]["name"], provenance, cache)
        if [entry.get("generation_identity") for entry in old_cache] != [entry.get("generation_identity") for entry in new_cache]:
            raise ValueError("Fixture boundary normalization changed a sampling cache key.")
        plan_path = root / "plans" / f"{case['id']}.json"
        job_path = root / "jobs" / f"{case['id']}.api.json"
        record = {"case_id": case["id"], "changed": True, **evidence, "source_sequence_path": str(old_path), "source_sequence_sha256": studio._file_hash(old_path), "source_identity": old_plan["identity"], "target_identity": plan["identity"], "sequence_manifest_path": str(plan_path), "api_job_path": str(job_path), "generation_keys_unchanged": True, "generation_identities": [entry.get("generation_identity") for entry in new_cache], "exact_delivery_frames": plan["total_frames"], "takes_policy": "Original submitted takes remain untouched. Run the corrected job through ordinary verified cache reuse to produce fresh takes provenance; this is not a generation timing benchmark."}
        records.append(record)
        writes.extend(((plan_path, plan), (job_path, _render_job(plan_path, case["model_selections"], cache))))
        case.update({"sequence_manifest_path": str(plan_path), "api_job_path": str(job_path), "expected_takes_manifest_path": str(cache / "takes" / f"{plan['identity']}.json"), "cache_stages": new_cache, "audio_boundary_normalization_path": str(root / "receipt.json")})
    if [case["quality_review"] for case in campaign["cases"]] != [case["quality_review"] for case in before["cases"]]:
        raise AssertionError("Creative decisions changed during technical normalization.")
    receipt = {"schema": "video_studio.fixture_audio_normalization.v1", "source_campaign_sha256": studio._file_hash(path), "source_campaign_snapshot_path": str(root / "cases.before.json"), "records": records, "quality_reviews_preserved": True, "submission_evidence_preserved": True, "gpu_or_queue_used": False}
    root.mkdir(parents=True)
    (root / "cases.before.json").write_bytes(original_bytes)
    for destination, value in writes:
        studio._atomic_json(destination, value)
    studio._atomic_json(root / "receipt.json", receipt)
    campaign["audio_boundary_normalization_path"] = str(root / "receipt.json")
    studio._atomic_json(path, campaign)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-path", required=True)
    parser.add_argument("--eight-second-audio", required=True)
    parser.add_argument("--sixteen-second-audio", required=True)
    result = normalize_campaign(**vars(parser.parse_args()))
    print(studio._json({"normalized": sum(record["changed"] for record in result["records"]), "records": len(result["records"]), "gpu_or_queue_used": False}))


if __name__ == "__main__":
    main()
