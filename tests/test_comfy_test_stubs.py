from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import unittest

from comfy_test_stubs import STUB_MODE_ACTIVE, STUB_REGISTRY, install_comfy_stubs


install_comfy_stubs()

REQUIRED_SEAMS = (
    "comfy",
    "comfy.model_management",
    "comfy.utils",
    "comfy_api",
    "comfy_api.latest",
    "comfy_execution",
    "comfy_execution.caching",
    "comfy_execution.graph",
    "comfy_execution.graph_utils",
    "comfy_extras",
    "comfy_extras.nodes_audio",
    "comfy_kitchen",
    "comfy_kitchen.float_utils",
    "execution",
    "folder_paths",
    "node_helpers",
    "utils",
    "utils.extra_config",
)


@unittest.skipUnless(STUB_MODE_ACTIVE, "a real ComfyUI host is authoritative, not the stubs")
class ComfyTestStubSeamTests(unittest.TestCase):
    """Guards the CI seam: CI has no ComfyUI, so every seam must be modelled."""

    def test_every_declared_seam_is_registered(self):
        for name in REQUIRED_SEAMS:
            self.assertIn(name, STUB_REGISTRY, f"seam {name} is not installed")
            self.assertIn(name, sys.modules, f"seam {name} is not importable")

    def test_folder_paths_exposes_the_helpers_nodes_patch(self):
        folder_paths = sys.modules["folder_paths"]
        for helper in (
            "annotated_filepath",
            "filter_files_content_types",
            "get_filename_list",
            "get_folder_paths",
            "get_full_path",
            "get_full_path_or_raise",
            "get_input_directory",
            "get_output_directory",
            "get_system_user_directory",
        ):
            self.assertTrue(callable(getattr(folder_paths, helper, None)), helper)
        self.assertTrue(isinstance(folder_paths.models_dir, str))

    def test_api_latest_exposes_io_used_by_comfy_execution_validation(self):
        latest = sys.modules["comfy_api.latest"]
        self.assertTrue(hasattr(latest, "IO"))
        self.assertTrue(hasattr(latest, "InputImpl"))
        self.assertTrue(hasattr(latest, "Types"))
        self.assertTrue(latest.IO.class_is_list(type("C", (), {"IS_LIST": True})))
        self.assertFalse(latest.IO.class_is_list(type("C", (), {})))
        self.assertEqual(latest.IO.get("AUDIO", None, "fallback"), "fallback")

    def test_model_management_interrupt_and_cache_hooks_are_inert(self):
        model_management = sys.modules["comfy.model_management"]
        model_management.soft_empty_cache()
        model_management.unload_all_models()
        model_management.throw_exception_if_processing_interrupted("probe")

    def test_execution_seam_keeps_the_prompt_and_cache_contracts(self):
        execution = sys.modules["execution"]
        valid, error, outputs, node_errors = execution.validate_prompt(
            "probe", {"prompt": {"5": ["5", "Video Studio Test", {"a": 1}, ("out", "AUDIO", 0)]}}, None
        )
        self.assertTrue(valid, (error, node_errors))
        self.assertEqual(outputs, ["5"])
        self.assertEqual(node_errors, [])
        broken_valid, _error, _outputs, node_errors = execution.validate_prompt(
            "probe", {"prompt": {"7": ["7", "", {"a": 1}, ()]}}, None
        )
        self.assertFalse(broken_valid)
        self.assertTrue(node_errors)

        entry = execution.CacheEntry(ui=None, outputs=["5"])
        self.assertIsNone(entry.ui)
        self.assertEqual(entry.outputs, ["5"])

        async def exercise_is_changed_cache():
            cache = execution.IsChangedCache("first", object(), object())
            await cache.set_local("5", entry)
            cached = await cache.get_local("5")
            return cached.outputs, list(cache.cache_entries())

        outputs, keys = asyncio.run(exercise_is_changed_cache())
        self.assertEqual(outputs, ["5"])
        self.assertEqual(keys, ["5"])

    def test_interrupt_exception_type_exists_for_cancellation_paths(self):
        from comfy.model_management import InterruptProcessingException

        self.assertTrue(issubclass(InterruptProcessingException, Exception))

    def test_stub_placeholders_survive_hashing_and_serialisation(self):
        # Identity hashing and JSON dumps of prompt graphs reach every seam
        # value, so placeholders must stringify deterministically.
        import comfy.placeholder_probe

        placeholder = sys.modules["comfy.placeholder_probe"].Anything()
        self.assertEqual(str(placeholder), "comfy-test-stub")
        self.assertEqual(json.dumps({"v": str(placeholder)}), '{"v": "comfy-test-stub"}')

    def test_unknown_comfy_submodule_resolves_inertly_inst_of_vanishing(self):
        # A missing seam used to abort the importing test module at discovery
        # time, silently removing hundreds of tests from the run.
        import comfy.some_future_submodule

        self.assertIn("comfy.some_future_submodule", sys.modules)

    def test_unknown_non_comfy_module_still_fails_loudly(self):
        with self.assertRaises(ModuleNotFoundError):
            import definitely_not_a_comfyui_module


class ComfyTestStubModeTests(unittest.TestCase):
    """The seam layer must never silently disagree with the import environment."""

    def test_mode_matches_what_is_importable(self):
        import comfy_test_stubs
        import folder_paths

        stubbed = "folder_paths" in comfy_test_stubs.STUB_REGISTRY
        host = comfy_test_stubs.HOST_COMFYUI_ROOT
        origin = getattr(folder_paths, "__file__", None)
        if host is None:
            self.assertTrue(comfy_test_stubs.STUB_MODE_ACTIVE)
            self.assertTrue(stubbed)
            self.assertIsNone(origin, "stub seam claims a real file")
        else:
            self.assertFalse(comfy_test_stubs.STUB_MODE_ACTIVE)
            self.assertFalse(stubbed, "stubs overwrote a real ComfyUI module")
            self.assertIsNotNone(origin)
            self.assertTrue(Path(origin).resolve().is_relative_to(Path(host)))


if __name__ == "__main__":
    unittest.main()
