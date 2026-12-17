"""Import only matching verified qualification stages into a production picture cache."""

import argparse
import errno
import os
from pathlib import Path
import shutil
import uuid

from build_video_studio_qualification import _planned_cache, studio


def _import_file(source, destination, expected_sha256):
    source, destination = Path(source).resolve(strict=True), Path(destination)
    if destination.exists():
        if studio._file_hash(destination) != expected_sha256:
            raise ValueError(f"A different artifact already exists at {destination}")
        return "existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.partial")
    try:
        method = "hardlink"
        try:
            os.link(source, temporary)
        except OSError as error:
            if error.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP):
                raise
            shutil.copyfile(source, temporary)
            method = "copy"
        if studio._file_hash(temporary) != expected_sha256:
            raise ValueError("Artifact bytes changed during qualification cache import.")
        os.replace(temporary, destination)
        return method
    finally:
        temporary.unlink(missing_ok=True)


def import_cache(sequence_path, model_provenance_path, source_cache, target_cache, output_receipt, recipe="Baseline 7-step"):
    plan_path = Path(sequence_path).resolve(strict=True)
    plan = studio._read(plan_path, "video_studio.sequence.v1")
    source_root, target_root = Path(source_cache).resolve(strict=True), Path(target_cache).resolve()
    if source_root == target_root:
        raise ValueError("Source and production caches must be separate directories.")
    receipt_path = Path(output_receipt).resolve()
    if receipt_path.exists():
        raise ValueError("Preserve the previous cache-import receipt; use a new receipt path for another import.")
    provenance = studio._read(model_provenance_path)
    provenance = provenance.get("model_provenance", provenance)
    predictions = _planned_cache(plan, recipe, provenance, source_root)
    stages = []
    for prediction in predictions:
        identity = prediction.get("generation_identity")
        if not prediction.get("generation_cached"):
            continue
        for kind, stage_identity, filenames in (("generations", identity, {"latent_path": None}), ("plates", prediction.get("decode_identity"), {"path": "clean.mkv", "tail_path": "tail.safetensors"})):
            if kind == "plates" and not prediction.get("decode_cached"):
                continue
            name = "generation.json" if kind == "generations" else "plate.json"
            source_report = source_root / kind / stage_identity / name
            report = studio._read(source_report)
            if kind == "generations" and studio._digest(report["provenance"]) != stage_identity:
                raise ValueError("Source generation provenance does not match its cache identity.")
            directory = studio._artifact_path(target_root, f"{kind}/{stage_identity}")
            destination_report = directory / name
            files = []
            for key, filename in filenames.items():
                destination = directory / (filename or Path(report[key]).name)
                expected = report[key + "_sha256"]
                if destination.exists() and studio._file_hash(destination) != expected:
                    raise ValueError(f"Preserve the conflicting production artifact: {destination}")
                files.append({"key": key, "source": report[key], "destination": str(destination), "sha256": expected})
            existing = None
            if destination_report.exists():
                existing = studio._valid_stage(destination_report, stage_identity, tuple(filenames))
                if existing is None or any(existing[key + "_sha256"] != report[key + "_sha256"] for key in filenames):
                    raise ValueError(f"Preserve the conflicting production stage report: {destination_report}")
            stages.append({"shot_id": prediction["id"], "kind": kind, "identity": stage_identity, "source_report": str(source_report), "source_report_sha256": studio._file_hash(source_report), "destination_report": str(destination_report), "report": report, "existing_report": existing is not None, "files": files})
    records = []
    for stage in stages:
        report = dict(stage["report"])
        files = []
        if not stage["existing_report"]:
            for artifact in stage["files"]:
                method = _import_file(artifact["source"], artifact["destination"], artifact["sha256"])
                report[artifact["key"]] = artifact["destination"]
                files.append({**artifact, "method": method})
            report["qualification_cache_import"] = {"source_report": stage["source_report"], "source_report_sha256": stage["source_report_sha256"], "artifact_bytes_unchanged": True}
            studio._atomic_json(stage["destination_report"], report)
        records.append({key: value for key, value in stage.items() if key not in ("report", "files")} | {"files": files, "destination_report_sha256": studio._file_hash(stage["destination_report"])})
    receipt = {"schema": "video_studio.qualification_cache_import.v1", "sequence_path": str(plan_path), "sequence_sha256": studio._file_hash(plan_path), "source_cache": str(source_root), "target_cache": str(target_root), "recipe": recipe, "sampling_sha256": studio._digest(studio._sampling_implementation()), "predictions": predictions, "stages": records, "imported_stages": sum(not stage["existing_report"] for stage in stages), "source_artifacts_unchanged": True, "acceptance_imported": False, "scope": "Only generation/decode keys matching this exact plan, local guide samples and recorded model recipe are imported. Original measurements retain their original provenance; imported cache reuse is not a production generation benchmark. Source media are hash-verified; the normal renderer still probes actual cached media before reuse. No take review or acceptance record is copied.", "gpu_or_queue_used": False}
    studio._atomic_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-path", required=True)
    parser.add_argument("--model-provenance-path", required=True)
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--target-cache", required=True)
    parser.add_argument("--output-receipt", required=True)
    parser.add_argument("--recipe", choices=list(studio.RECIPES), default="Baseline 7-step")
    result = import_cache(**vars(parser.parse_args()))
    print(studio._json({"imported_stages": result["imported_stages"], "target_cache": result["target_cache"], "gpu_or_queue_used": False}))


if __name__ == "__main__":
    main()
