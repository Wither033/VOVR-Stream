"""Interface checks only. No ComfyUI server, multimedia libraries or models required."""
from __future__ import annotations

from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / "examples" / "VOVR-Stream.json"


@contextmanager
def simulated_host():
    folders = SimpleNamespace(get_input_directory=lambda: str(ROOT / "examples"),
                              get_output_directory=lambda: str(ROOT / "output"),
                              models_dir=str(ROOT / "models"))
    manager = SimpleNamespace(
        throw_exception_if_processing_interrupted=Mock(),
        get_torch_device=Mock(side_effect=AssertionError("CPU job requested CUDA")),
    )
    spec = spec_from_file_location("vovr-stream-contract", ROOT / "__init__.py",
                                   submodule_search_locations=[str(ROOT)])
    module = module_from_spec(spec)
    stubs = {"folder_paths": folders, "comfy": SimpleNamespace(model_management=manager),
             "comfy.utils": SimpleNamespace(ProgressBar=Mock()), spec.name: module}
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
        yield module, manager


def widget_args(node, saved):
    return dict(zip(node.INPUT_TYPES()["required"], saved["widgets_values"], strict=True))


class WorkflowContract(unittest.TestCase):
    def setUp(self):
        self.graph = json.loads(WORKFLOW.read_text("utf-8"))
        self.saved, = self.graph["nodes"]

    def test_core_api_imports_without_comfyui(self):
        folder = ROOT / "vovr_stream"
        spec = spec_from_file_location("vovr_stream", folder / "__init__.py",
                                       submodule_search_locations=[str(folder)])
        core = module_from_spec(spec)
        with patch.dict(sys.modules, {"vovr_stream": core, "folder_paths": None, "comfy": None}):
            spec.loader.exec_module(core)
            self.assertEqual(len(json.loads(core.api.MANIFEST.read_text("utf-8"))["files"]), 4)
            self.assertEqual(inspect.signature(core.restore_video).parameters["device"].default, "cpu")
            with self.assertRaises(InterruptedError):
                core.restore_video(ROOT / "examples" / "birds.mp4", ROOT / "output" / "not-written.mp4",
                                   model_dir=ROOT / "models", interrupt=Mock(side_effect=InterruptedError))

    def test_registration_and_widget_order(self):
        with simulated_host() as (module, _):
            self.assertEqual(self.graph["version"], 1)
            self.assertEqual(self.graph["links"], [])
            self.assertEqual(self.saved["inputs"], [])
            key = self.saved["type"]
            self.assertEqual(list(module.NODE_CLASS_MAPPINGS), [key])
            self.assertIn(key, module.NODE_DISPLAY_NAME_MAPPINGS)
            node = module.NODE_CLASS_MAPPINGS[key]
            self.assertTrue(node.OUTPUT_NODE)
            self.assertEqual(node.RETURN_TYPES, ("STRING",))
            self.assertEqual(self.saved["outputs"][0]["name"], node.RETURN_NAMES[0])
            self.assertEqual(self.saved["outputs"][0]["type"], node.RETURN_TYPES[0])
            args = widget_args(node, self.saved)
            inspect.signature(getattr(node(), node.FUNCTION)).bind(**args)
            for name, entry in node.INPUT_TYPES()["required"].items():
                if isinstance(entry[0], list):
                    self.assertEqual(args[name], entry[0][0])
                else:
                    self.assertIn(entry[0], ("STRING", "INT"))
                    self.assertEqual(args[name], entry[1]["default"])

    def test_mocked_dispatch_passes_paths(self):
        with simulated_host() as (module, manager):
            node = module.NODE_CLASS_MAPPINGS[self.saved["type"]]()
            args = widget_args(node, self.saved)
            with patch.object(module.nodes, "restore_video", side_effect=lambda src, out, **kw: out) as call:
                first = node.upscale(**args)
                second = node.upscale(**args)
            self.assertNotEqual(first["result"], second["result"])
            source, destination = call.call_args.args
            self.assertEqual(source, ROOT / "examples" / "birds.mp4")
            self.assertEqual(destination.parent, ROOT / "output" / "vovr_stream")
            self.assertEqual(destination.suffix, ".mp4")
            self.assertEqual(second["result"], (str(destination),))
            self.assertEqual(call.call_args.kwargs["model_dir"], ROOT / "models" / "vovr_stream")
            self.assertEqual(call.call_args.kwargs["device"], "cpu")
            self.assertEqual(call.call_args.kwargs["scale"], 2)
            manager.get_torch_device.assert_not_called()

    def test_reject_external_or_missing_input(self):
        with simulated_host() as (module, _):
            for path in ("../birds.mp4", "https://example.invalid/m.mp4", "bad.txt", "missing.mp4"):
                with self.subTest(path=path), self.assertRaises((ValueError, FileNotFoundError)):
                    module.nodes.input_file(path)

    def test_interrupt_and_invalid_overlap_prevent_dispatch(self):
        with simulated_host() as (module, manager):
            node = module.NODE_CLASS_MAPPINGS[self.saved["type"]]()
            args = widget_args(node, self.saved)
            with patch.object(module.nodes, "restore_video") as call:
                with self.assertRaises(ValueError):
                    node.upscale(**(args | {"overlap": args["tile_size"]}))
                manager.throw_exception_if_processing_interrupted.side_effect = InterruptedError
                with self.assertRaises(InterruptedError):
                    node.upscale(**args)
                call.assert_not_called()
