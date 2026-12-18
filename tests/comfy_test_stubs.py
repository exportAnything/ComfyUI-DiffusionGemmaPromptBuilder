from __future__ import annotations

import sys
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
from collections import namedtuple
from pathlib import Path
from types import ModuleType, SimpleNamespace
import wave

import torch
import torch.nn.functional as torch_functional


STUB_REGISTRY: dict[str, object] = {}
"""Modules installed by install_comfy_stubs(), keyed by import name.

ComfyUI is not installed in CI, so every ComfyUI seam this package touches
must be modelled here. Anything unmodelled fails at import time and removes
its whole test module from discovery, which once hid 535 passing tests.
"""

HOST_COMFYUI_ROOT: str | None = None
"""Directory holding a real ComfyUI checkout, when one is importable."""

STUB_MODE_ACTIVE = False
"""True only when the stub seams are authoritative (no real ComfyUI present)."""

_MODE_DECIDED = False
"""The mode is decided once, so discovery order cannot split a run between modes."""


def _candidate_host_roots() -> list[Path]:
    """Directories that would count as a real ComfyUI installation.

    From ``<ComfyUI>/custom_nodes/<package>/tests/comfy_test_stubs.py`` the
    host root is four levels up. Checking the enclosing installation rather
    than only ``sys.path`` keeps the decision identical for every test module,
    so discovery order cannot split one run between host and stub seams.
    """

    here = Path(__file__).resolve()
    roots: list[Path] = []
    for depth in (3, 4, 2):
        if len(here.parents) > depth:
            candidate = here.parents[depth]
            if (candidate / "folder_paths.py").is_file() or (
                (candidate / "comfy_api").is_dir() and (candidate / "execution.py").is_file()
            ):
                roots.append(candidate)
    return roots


def _host_comfyui_root() -> str | None:
    """Locate a real ComfyUI root, importing nothing."""

    for candidate in _candidate_host_roots():
        text = str(candidate)
        if text not in sys.path:
            # Appended, never prepended: the package ships its own ``nodes.py``,
            # and the tests import that one. The host root only supplies seams
            # the package does not define (comfy, folder_paths, execution).
            sys.path.append(text)
    for probe in ("folder_paths", "execution", "comfy"):
        try:
            spec = importlib.util.find_spec(probe)
        except (ImportError, ValueError):
            continue
        origin = getattr(spec, "origin", None) or ""
        if origin and origin not in {"builtin", "frozen"} and not origin.startswith("stub:"):
            return str(Path(origin).resolve().parent)
    return None


def configure_comfy_host_device() -> None:
    """Make a headless host import behave like ``python main.py --cpu``.

    ``comfy.model_management`` chooses its torch device while it is still
    importing, and the default choice on a CPU-only torch build reaches
    ``torch.cuda.current_device()`` and raises. A running server escapes that
    because its operator passed ``--cpu``. The host this suite is pinned to
    parses no command line at all unless ``comfy.options`` enables parsing, so
    the decision is written onto the arguments object that ``comfy.cli_args``
    builds at import, which ``model_management`` reads afterwards. Only a
    process with no CUDA device is touched, so a GPU host keeps the path it
    really runs, and ``DG_COMFY_CPU=1`` forces the same decision on a GPU
    machine to exercise the CPU path before CI does.
    """

    if _host_comfyui_root() is None:
        return
    force_cpu = os.environ.get("DG_COMFY_CPU", "") == "1"
    try:
        import torch

        if not force_cpu and torch.cuda.is_available():
            return
    except Exception:
        return
    try:
        import comfy.options

        comfy.options.enable_args_parsing(False)
        import comfy.cli_args

        if not getattr(comfy.cli_args.args, "cpu", False):
            comfy.cli_args.args.cpu = True
            print("DiffusionGemma tests: ComfyUI host device set to cpu",
                  file=sys.stderr)
    except Exception as exc:
        print("DiffusionGemma tests: could not set the host device to cpu: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)


def install_comfy_stubs() -> None:
    """Install the narrow ComfyUI seams exercised by the reframe unit tests.

    A real ComfyUI checkout on ``sys.path`` wins: the unit tests then run
    against the host they are written for, and nothing is overwritten with a
    placeholder. Without a host (CI installs no ComfyUI) the stub seams below
    are authoritative, and STUB_MODE_ACTIVE tells the seam contract tests that
    they apply.
    """

    global HOST_COMFYUI_ROOT, STUB_MODE_ACTIVE, _MODE_DECIDED

    if not _MODE_DECIDED:
        HOST_COMFYUI_ROOT = _host_comfyui_root()
        STUB_MODE_ACTIVE = HOST_COMFYUI_ROOT is None
        _MODE_DECIDED = True
    if not STUB_MODE_ACTIVE:
        configure_comfy_host_device()
        return

    folder_paths = ModuleType("folder_paths")
    folder_paths.get_input_directory = lambda: str(Path.cwd())
    folder_paths.get_output_directory = lambda: str(Path.cwd())
    folder_paths.get_folder_paths = lambda _folder_name: [str(Path.cwd())]
    folder_paths.get_system_user_directory = lambda: str(Path.cwd())
    folder_paths.models_dir = str(Path.cwd() / "models")
    folder_paths.get_filename_list = lambda _folder_name: []
    folder_paths.get_full_path = lambda _folder_name, name: (
        None if not name else str(Path.cwd() / name)
    )
    folder_paths.get_full_path_or_raise = lambda folder_name, name: (
        folder_paths.get_full_path(folder_name, name)
    )
    folder_paths.annotated_filepath = lambda name: (name, None)
    folder_paths.filter_files_content_types = lambda files, _types: list(files)

    def load_audio(path: str):
        with wave.open(str(path), "rb") as handle:
            if handle.getsampwidth() != 2:
                raise ValueError("test audio stub supports 16-bit PCM only")
            channels = handle.getnchannels()
            frame_count = handle.getnframes()
            sample_rate = handle.getframerate()
            payload = bytearray(handle.readframes(frame_count))
        samples = torch.frombuffer(payload, dtype=torch.int16).reshape(-1, channels)
        waveform = samples.transpose(0, 1).to(torch.float32).div_(32768.0).contiguous()
        return waveform, sample_rate

    comfy_extras = ModuleType("comfy_extras")
    comfy_extras.__path__ = []
    comfy_audio = ModuleType("comfy_extras.nodes_audio")
    comfy_audio.load = load_audio
    comfy_extras.nodes_audio = comfy_audio

    comfy = ModuleType("comfy")
    comfy.__path__ = []
    comfy_utils = ModuleType("comfy.utils")
    comfy_utils.common_upscale = lambda images, width, height, _method, _crop: (
        torch_functional.interpolate(
            images,
            size=(int(height), int(width)),
            mode="bilinear",
            align_corners=False,
        )
    )
    comfy.utils = comfy_utils

    class _StubMeta(type):
        """Class-attribute access on a placeholder yields another placeholder.

        Seam constants such as ``WrappersMP.DIFFUSION_MODEL`` are read from the
        class, not an instance, so the metaclass has to answer too.
        """

        def __getattr__(cls, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return StubNamespace

        def __call__(cls, *args, **kwargs):
            return super().__call__(*args, **kwargs)

        def __repr__(cls):
            return "comfy-test-stub"

    class StubNamespace(metaclass=_StubMeta):
        """Callable, attribute-bearing placeholder for unmodelled seam types."""

        def __init__(self, *args, **kwargs):
            self.init_args = args
            self.init_kwargs = kwargs

        def __call__(self, *args, **kwargs):
            return None

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return StubNamespace()

        def __repr__(self):
            return "comfy-test-stub"

        def __str__(self):
            return "comfy-test-stub"

        def __fspath__(self):
            return "comfy-test-stub"

    def stub_namespace_module(name: str) -> ModuleType:
        module = ModuleType(name)
        module.__path__ = []

        def _fallback(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return StubNamespace

        module.__getattr__ = _fallback
        return module

    model_management = ModuleType("comfy.model_management")
    model_management.soft_empty_cache = lambda: None
    model_management.unload_all_models = lambda: None
    model_management.throw_exception_if_processing_interrupted = lambda value=None: None
    model_management.get_torch_device = lambda: torch.device("cpu")

    class InterruptProcessingException(Exception):
        pass

    model_management.InterruptProcessingException = InterruptProcessingException
    comfy.model_management = model_management

    execution = ModuleType("execution")

    def validate_prompt(_prompt_id, prompt, _partial_execution_list=None):
        # Mirrors the real four-tuple contract: valid, error, outputs, node_errors.
        # Object and class_type presence is the part the unit tests exercise;
        # dependency and input-type validation belongs to real ComfyUI runs.
        graph = (prompt or {}).get("prompt") or {}
        missing_class_type = [
            str(entry[0])
            for entry in graph.values()
            if isinstance(entry, (list, tuple)) and not (len(entry) > 1 and entry[1])
        ]
        if missing_class_type:
            return (
                False,
                f"invalid node class types for {', '.join(missing_class_type)}",
                [],
                [f"missing class_type for {node_id}" for node_id in missing_class_type],
            )
        return (True, None, [str(entry[0]) for entry in graph.values() if isinstance(entry, (list, tuple))], [])

    CacheEntry = namedtuple(
        "CacheEntry",
        ["ui", "valid_inputs", "invalid_inputs", "hidden_inputs", "outputs", "is_changed_result"],
        defaults=({}, {}, {}, [], None),
    )

    class _EntryCache:
        def __init__(self):
            self._entries = {}

        def get(self, key, default=None):
            return self._entries.get(key, default)

        def set(self, key, value):
            self._entries[key] = value

    class IsChangedCache:
        def __init__(self, prompt_id, dynamic_prompt, global_cache):
            self.prompt_id = prompt_id
            self.dynamic_prompt = dynamic_prompt
            self.global_cache = global_cache
            self._local_cache = _EntryCache()

        async def get(self, node_id):
            return self._local_cache.get(node_id)

        async def set(self, node_id, entry):
            self._local_cache.set(node_id, entry)

        async def get_local(self, node_id):
            return self._local_cache.get(node_id)

        async def set_local(self, node_id, entry):
            self._local_cache.set(node_id, entry)

        def cache_entries(self):
            return dict(self._local_cache._entries)

        def reset(self):
            self._local_cache = _EntryCache()

    execution.validate_prompt = validate_prompt
    execution.CacheEntry = CacheEntry
    execution.IsChangedCache = IsChangedCache
    execution.execute = lambda *args, **kwargs: None
    execution.PromptExecutor = StubNamespace

    graph_utils = ModuleType("comfy_execution.graph_utils")
    graph_utils.__path__ = []

    class ExecutionBlocker:
        def __init__(self, message=None):
            self.message = message

    graph_utils.ExecutionBlocker = ExecutionBlocker

    caching = ModuleType("comfy_execution.caching")
    caching.__path__ = []

    class BasicCache:
        def __init__(self):
            self.cache = {}

        def get(self, key, default=None):
            return self.cache.get(key, default)

        def set(self, key, value):
            self.cache[key] = value

    class LRUCache(BasicCache):
        def __init__(self, cache_key_class=None, max_size=0):
            super().__init__()
            self.cache_key_class = cache_key_class
            self.max_size = int(max_size)

    caching.BasicCache = BasicCache
    caching.LRUCache = LRUCache
    caching.CacheHit = StubNamespace
    caching.CacheKeySetId = StubNamespace
    caching.CacheKeySetInputSignature = StubNamespace

    graph = stub_namespace_module("comfy_execution.graph")
    graph_utils_module_name = "comfy_execution.graph_utils"
    comfy_execution = ModuleType("comfy_execution")
    comfy_execution.__path__ = []
    comfy_execution.caching = caching
    comfy_execution.graph = graph
    comfy_execution.graph_utils = graph_utils

    comfy_kitchen = ModuleType("comfy_kitchen")
    comfy_kitchen.__path__ = []
    float_utils = stub_namespace_module("comfy_kitchen.float_utils")
    comfy_kitchen.float_utils = float_utils

    class UnsupportedVideo:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("video decoding is outside this unit-test seam")

    # ComfyUI type names are plain strings in the real IO layer, and they end up
    # inside prompt graphs that tests hash and serialise, so they are modelled as
    # strings here rather than as objects.
    COMFY_TYPE_NAMES = (
        "AUDIO", "BOOLEAN", "CONDITIONING", "CONTROL_NET", "FLOAT", "FLOATS",
        "IMAGE", "INT", "LATENT", "MASK", "MODEL", "NOISE", "PHOTOMATERIAL",
        "PIPE_LINE", "PIXEL_VALLEY_VIDEO", "SAMPLING", "STRING", "SUBTRACT",
        "TEXT_ENCODED", "UPSCALE_MODEL", "VAE", "VIDEO", "WEBRGB2D_IMAGE",
    )

    class Types:
        """Uppercase attribute access returns the real string type name."""

        @classmethod
        def __getattr__(cls, name):
            if not name.isupper():
                raise AttributeError(name)
            stem = name.rstrip("[]")
            if stem not in COMFY_TYPE_NAMES:
                raise AttributeError(name)
            return name

    def _video_components(**values):
        return SimpleNamespace(**values)

    Types.VideoComponents = _video_components

    class BaseNode:
        """Minimal real base class so node subclasses keep their own methods."""

        EXECUTABLE = True
        DESCRIPTION = ""
        CATEGORY = ""
        OUTPUT_NODE = False
        RETURN_TYPES = ()
        RETURN_NAMES = ()
        FUNCTION = ""
        INPUT_TYPES = classmethod(lambda cls: {})

        def __init__(self, *args, **kwargs):
            self.stub_init_args = args
            self.stub_init_kwargs = kwargs

        @classmethod
        def get_input_types(cls):
            return dict(cls.INPUT_TYPES())

        @classmethod
        def get_capabilities(cls):
            return []

        def validate_inputs(self, *args, **kwargs):
            return None

    comfy_latest = ModuleType("comfy_api.latest")
    comfy_latest.InputImpl = SimpleNamespace(
        VideoFromFile=UnsupportedVideo,
        VideoFromComponents=UnsupportedVideo,
    )
    comfy_latest.Types = Types
    comfy_api = ModuleType("comfy_api")
    comfy_api.__path__ = []
    comfy_api.latest = comfy_latest

    class IO:
        """Class-form seam for the comfy_api.latest.IO instance."""

        @staticmethod
        def class_is_list(cls):
            return getattr(cls, "IS_LIST", False)

        @staticmethod
        def get(input_type, value, default=None):
            return default if value is None else value

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            if name.isupper():
                stem = name.rstrip("[]")
                if stem in COMFY_TYPE_NAMES:
                    return name
            return StubNamespace()

    for _type_name in COMFY_TYPE_NAMES:
        setattr(IO, _type_name, _type_name)
        setattr(IO, _type_name + "[]", _type_name + "[]")

    comfy_latest.IO = IO()
    comfy_latest.BaseNode = BaseNode

    node_helpers = ModuleType("node_helpers")

    def conditioning_set_values(conditioning, values):
        for entry in conditioning:
            if isinstance(entry, dict):
                entry.update(values)
        return conditioning

    node_helpers.conditioning_set_values = conditioning_set_values
    node_helpers.conditioning_set_values_with_timestep_range = conditioning_set_values
    node_helpers.image_alpha_fix = lambda image: image

    utils_root = ModuleType("utils")
    utils_root.__path__ = []
    extra_config = ModuleType("utils.extra_config")
    extra_config.load_extra_path_config = lambda _path: None
    utils_root.extra_config = extra_config

    aiohttp_web = ModuleType("aiohttp.web")
    aiohttp_web.json_response = lambda data, status=200: SimpleNamespace(
        data=data,
        status=status,
    )
    aiohttp = ModuleType("aiohttp")
    aiohttp.__path__ = []
    aiohttp.web = aiohttp_web

    def install_stub_import_hook() -> None:
        """Auto-register unmodelled ComfyUI submodules as inert namespaces.

        ComfyUI is not installed in CI, so a package whose dependency chain
        names a seam we never modelled used to die at import time, and whole
        test modules silently vanished from discovery (535 tests in one run).
        Unknown submodules therefore become inert namespaces, while a truly
        unknown top-level module still fails loudly, pointing at this file.
        """

        class StubLoader(importlib.abc.Loader):
            def __init__(self, fullname):
                self.fullname = fullname

            def create_module(self, _spec):
                module = stub_namespace_module(self.fullname)
                sys.modules[self.fullname] = module
                STUB_REGISTRY[self.fullname] = module
                parent_name, _, child = self.fullname.rpartition(".")
                if parent_name:
                    parent = sys.modules.get(parent_name)
                    if parent is None:
                        parent = importlib.import_module(parent_name)
                    setattr(parent, child, module)
                return module

            def exec_module(self, module):
                return None

        class StubPackageFinder:
            STUBBED = (
                "comfy",
                "comfy_api",
                "comfy_execution",
                "comfy_extras",
                "comfy_kitchen",
                "execution",
            )

            def _is_stubbed(self, fullname):
                head = fullname.split(".")[0]
                return any(fullname == stem or head == stem for stem in self.STUBBED)

            def find_spec(self, fullname, _path=None, _target=None):
                if fullname in sys.modules or not self._is_stubbed(fullname):
                    return None
                return importlib.machinery.ModuleSpec(
                    fullname, StubLoader(fullname), is_package=True
                )

        for finder in [finder for finder in sys.meta_path if isinstance(finder, StubPackageFinder)]:
            sys.meta_path.remove(finder)
        sys.meta_path.insert(0, StubPackageFinder())

    install_stub_import_hook()

    for name in ("comfy.ops", "comfy.patcher_extension", "comfy.quant_ops"):
        submodule = stub_namespace_module(name)
        setattr(comfy, name.rpartition(".")[2], submodule)
        STUB_REGISTRY[name] = submodule
    STUB_REGISTRY.update(
        {
            "node_helpers": node_helpers,
            "utils": utils_root,
            "utils.extra_config": extra_config,
        }
    )

    seam_modules = {
        "aiohttp": aiohttp,
        "aiohttp.web": aiohttp_web,
        "comfy": comfy,
        "comfy.model_management": model_management,
        "comfy.utils": comfy_utils,
        "comfy_api": comfy_api,
        "comfy_api.latest": comfy_latest,
        "comfy_execution": comfy_execution,
        "comfy_execution.caching": caching,
        "comfy_execution.graph": graph,
        "comfy_execution.graph_utils": graph_utils,
        "comfy_extras": comfy_extras,
        "comfy_extras.nodes_audio": comfy_audio,
        "comfy_kitchen": comfy_kitchen,
        "comfy_kitchen.float_utils": float_utils,
        "execution": execution,
        "folder_paths": folder_paths,
        "node_helpers": node_helpers,
        "utils": utils_root,
        "utils.extra_config": extra_config,
    }
    sys.modules.update(seam_modules)
    STUB_REGISTRY.update(seam_modules)
