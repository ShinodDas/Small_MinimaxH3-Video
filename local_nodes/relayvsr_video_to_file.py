"""Bridge node: ensure a VIDEO is backed by a real .mp4 file on disk for streaming nodes like RelayVSRStreamKeyframes.

ComfyUI's CreateVideo returns VideoFromComponents (whose get_stream_source() is an in-memory BytesIO),
and SaveVideo outputs that same VIDEO object unchanged. RelayVSRStreamKeyframes requires a real file path.
If the incoming VIDEO is already backed by a file on disk (e.g. LoadVideo), it passes through untouched.
"""
import os
import uuid

import folder_paths
from comfy_api.latest import InputImpl, Types


class VideoToFileForStream:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO", {"tooltip": "Any VIDEO (in-memory from CreateVideo/SaveVideo, or already on disk)."}),
                "crf": ("INT", {"default": 12, "min": 0, "max": 51, "tooltip": "H.264 quality for the temp mp4 (lower = cleaner input for upscaling; 12 is near-lossless)."}),
            }
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "run"
    CATEGORY = "video/upscale"

    def run(self, video, crf=12):
        src = video.get_stream_source()
        if isinstance(src, str) and os.path.isfile(src):
            return (video,)
        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        path = os.path.join(temp_dir, f"relayvsr_stream_{uuid.uuid4().hex}.mp4")
        video.save_to(
            path,
            format=Types.VideoContainer("mp4"),
            codec=Types.VideoCodec("h264"),
            crf=crf,
        )
        if not os.path.isfile(path):
            raise RuntimeError(f"VideoToFileForStream failed to write {path}")
        return (InputImpl.VideoFromFile(path),)


NODE_CLASS_MAPPINGS = {
    "VideoToFileForStream": VideoToFileForStream,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VideoToFileForStream": "Video to File (RelayVSR Stream)",
}
