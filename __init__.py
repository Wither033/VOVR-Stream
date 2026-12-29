"""ComfyUI integration for file-to-file VOVR-Fast streaming."""

from .nodes import VOVRStreamUpscale

NODE_CLASS_MAPPINGS = {"VOVRStreamUpscale": VOVRStreamUpscale}
NODE_DISPLAY_NAME_MAPPINGS = {"VOVRStreamUpscale": "VOVR-Fast • Stream Video"}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
