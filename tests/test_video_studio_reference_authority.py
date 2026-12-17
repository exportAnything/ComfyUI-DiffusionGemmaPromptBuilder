from __future__ import annotations

import copy
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
spec = importlib.util.spec_from_file_location("studio_reference_fixture", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
studio = importlib.import_module(spec.name + ".video_studio_director")


class ReferenceAuthorityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.references = [
            {"path": "source-a.png", "sha256": "a" * 64, "picture": 1, "role": "girl; environment", "roles": ["girl", "environment"]},
            {"path": "source-b.png", "sha256": "b" * 64, "picture": 2, "role": "bunny", "roles": ["bunny"]},
        ]
        self.images = studio.torch.tensor([[[[1., 0., 0.]]], [[[0., 1., 0.]]]])
        self.provenance = {"backend": "fixture", "model": "local"}
        self.responses = [
            {"roles": [{"role": "girl", "traits": "blue dress and dark bob", "exclude": "the bunny beside her"},
                       {"role": "environment", "traits": "fern-covered stones and tall tree trunks", "exclude": "the girl and bunny"}]},
            {"roles": [{"role": "bunny", "traits": "white fur with brown ears and a red bow", "exclude": "the girl behind it"}]},
        ]
        for item in (patch.object(studio.audio_tools.folder_paths, "get_output_directory", return_value=str(self.output)),
                     patch.object(studio.director, "_maybe_unload"),
                     patch.object(studio.sequence.mm, "throw_exception_if_processing_interrupted")):
            item.start()
            self.addCleanup(item.stop)

    def inspect(self, references=None, images=None, seed=17, provenance=None):
        return studio._reference_authority(SimpleNamespace(), self.references if references is None else references,
            self.images if images is None else images, seed, str(self.output), self.provenance if provenance is None else provenance)

    def generate(self, responses):
        return patch.object(studio.director, "_run_backend_detailed",
            side_effect=[SimpleNamespace(decoded_text=json.dumps(value)) for value in responses])

    def test_single_image_transport_and_canonical_roles_are_saved(self):
        with self.generate(self.responses) as backend:
            authority = self.inspect()
        self.assertEqual(authority, [{"picture": 1, **role} for role in self.responses[0]["roles"]]
                         + [{"picture": 2, **role} for role in self.responses[1]["roles"]])
        self.assertEqual(backend.call_count, 2)
        for index, call in enumerate(backend.call_args_list):
            self.assertTrue(studio.torch.equal(call.args[2].images, self.images[index:index + 1]))
            self.assertEqual(call.args[2].metadata["reference_image_count"], 1)
            self.assertTrue(call.args[4].require_transport)
            self.assertEqual(call.args[4].asset_registry["expected_image_count"], 1)
            self.assertIn('"role":"' + self.references[index]["roles"][0] + '"', call.args[1])
        self.assertNotIn('"role":"bunny"', backend.call_args_list[0].args[1])
        self.assertNotIn('"role":"girl"', backend.call_args_list[1].args[1])
        self.assertEqual([call.args[3] for call in backend.call_args_list], [1024, 768])
        artifacts = list((self.output / "director/references").glob("*.json"))
        self.assertEqual(len(artifacts), 2)
        for path in artifacts:
            value = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(studio._saved(path, value["request_identity"]), value)
            self.assertEqual(value["provenance"], self.provenance)
            self.assertGreaterEqual(value["timings"]["director_seconds"], 0)
            self.assertIn(value["source_reference"], self.references)
            self.assertIsInstance(value["seed"], int)

    def test_reordering_sources_reuses_cache_and_assigns_current_picture_ids(self):
        with self.generate(self.responses):
            original = self.inspect()
        references = copy.deepcopy(list(reversed(self.references)))
        references[0]["picture"], references[1]["picture"] = 1, 2
        with patch.object(studio.director, "_run_backend_detailed") as backend:
            reordered = self.inspect(references, self.images.flip(0))
        backend.assert_not_called()
        self.assertEqual(reordered, [{**original[2], "picture": 1}, {**original[0], "picture": 2}, {**original[1], "picture": 2}])

    def test_role_and_source_changes_invalidate_only_the_changed_image(self):
        with self.generate(self.responses):
            self.inspect()
        references = copy.deepcopy(self.references)
        references[0]["roles"] = ["girl"]
        references[0]["role"] = "girl"
        with self.generate([{"roles": [self.responses[0]["roles"][0]]}]) as backend:
            self.inspect(references)
        self.assertEqual(backend.call_count, 1)
        references = copy.deepcopy(self.references)
        references[1]["sha256"] = "c" * 64
        with self.generate([self.responses[1]]) as backend:
            self.inspect(references)
        self.assertEqual(backend.call_count, 1)

    def test_runtime_seed_and_corrupt_artifacts_do_not_reuse_stale_inspection(self):
        with self.generate(self.responses):
            self.inspect()
        path = next((self.output / "director/references").glob("*.json"))
        damaged = json.loads(path.read_text(encoding="utf-8"))
        source_index = damaged["source_reference"]["picture"] - 1
        damaged["roles"][0]["traits"] = "unverified replacement"
        path.write_text(json.dumps(damaged), encoding="utf-8")
        with self.generate([self.responses[source_index]]) as backend:
            self.inspect()
        self.assertEqual(backend.call_count, 1)
        for kwargs in ({"seed": 18}, {"provenance": {"backend": "fixture", "model": "changed"}}):
            with self.generate(self.responses) as backend:
                self.inspect(**kwargs)
            self.assertEqual(backend.call_count, 2)

    def test_invalid_authority_uses_bounded_repair_and_saves_failure(self):
        invalid = {"roles": [{"role": "bunny", "traits": "from <Picture 2>", "exclude": ""}]}
        with self.generate([invalid, invalid]) as backend:
            with self.assertRaisesRegex(ValueError, "do not invent Picture identifiers"):
                self.inspect(self.references[1:], self.images[1:])
        self.assertEqual(backend.call_count, 2)
        paths = list((self.output / "director/references").glob("*.json"))
        self.assertEqual(len(paths), 1)
        self.assertTrue(paths[0].name.endswith(".failure.json"))
        self.assertEqual(len(json.loads(paths[0].read_text(encoding="utf-8"))["attempts"]), 2)

    def test_exact_role_shape_and_order_are_required(self):
        valid = self.responses[0]
        invalid = [
            {"roles": list(reversed(valid["roles"]))},
            {"roles": valid["roles"][:1]},
            {**valid, "picture": 1},
            {"roles": [{**valid["roles"][0], "traits": " "}, valid["roles"][1]]},
            {"roles": [{key: value for key, value in valid["roles"][0].items() if key != "exclude"}, valid["roles"][1]]},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                studio._reference_roles(value, self.references[0]["roles"])
        self.assertEqual(studio._reference_roles({"roles": [{"role": "bunny", "traits": " white fur ", "exclude": ""}]}, ["bunny"]),
                         [{"role": "bunny", "traits": "white fur", "exclude": ""}])

    def test_empty_references_skip_backend_and_missing_images_fail(self):
        with patch.object(studio.director, "_run_backend_detailed") as backend:
            self.assertEqual(studio._reference_authority(SimpleNamespace(), [], None, 17, str(self.output), self.provenance), [])
            with self.assertRaisesRegex(ValueError, "one prepared image"):
                studio._reference_authority(SimpleNamespace(), self.references, self.images[:1], 17, str(self.output), self.provenance)
        backend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
