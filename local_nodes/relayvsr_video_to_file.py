"""Helper nodes for RelayVSR Stream merged into video generation workflows.

1. VideoToFileForStream:
   ComfyUI's CreateVideo returns VideoFromComponents (in-memory BytesIO), and SaveVideo outputs
   that same VIDEO object unchanged. RelayVSRStreamKeyframes requires a real file path on disk.
   If the incoming VIDEO is already backed by a file on disk, it passes through untouched;
   otherwise it is written to a temp .mp4 (near-lossless H.264) and returned as VideoFromFile.

2. FreeRamAndVram:
   Drop-in pass-through replacement for Free VRAM nodes that aggressively releases BOTH GPU VRAM
   and CPU/system RAM back to the OS (malloc_trim on Linux/RunPod, EmptyWorkingSet /
   SetProcessWorkingSetSize on Windows/local).
"""
import ctypes
import gc
import logging
import os
import sys
import uuid

import torch

import comfy.model_management as mm
import folder_paths
from comfy_api.latest import InputImpl, Types


class AnyType(str):
    """Matches every ComfyUI socket type."""

    def __ne__(self, other):
        return False


ANY = AnyType("*")


def _read_ram_bytes():
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        return proc.memory_info().rss, psutil.virtual_memory().available
    except Exception:
        return None, None


def _read_vram_free_bytes():
    try:
        dev = mm.get_torch_device()
        free_total, _ = mm.get_free_memory(dev, torch_free_too=True)
        return int(free_total)
    except Exception:
        return None


def _trim_system_ram():
    try:
        if sys.platform.startswith("linux"):
            libc = ctypes.CDLL("libc.so.6")
            if hasattr(libc, "malloc_trim"):
                libc.malloc_trim(0)
        elif sys.platform == "win32":
            from ctypes import wintypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.SetProcessWorkingSetSize.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t]
            kernel32.SetProcessWorkingSetSize.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            try:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
                psapi.EmptyWorkingSet.restype = wintypes.BOOL
                if not psapi.EmptyWorkingSet(handle):
                    kernel32.SetProcessWorkingSetSize(handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1))
            except Exception:
                kernel32.SetProcessWorkingSetSize(handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1))
    except Exception as exc:
        logging.debug(f"FreeRamAndVram: OS RAM trim skipped ({exc})")


def free_ram_and_vram(label=""):
    rss_before, avail_before = _read_ram_bytes()
    vram_before = _read_vram_free_bytes()

    mm.unload_all_models()
    if hasattr(mm, "cleanup_models"):
        mm.cleanup_models()
    if hasattr(mm, "cleanup_models_gc"):
        mm.cleanup_models_gc()
    gc.collect()
    gc.collect()
    mm.soft_empty_cache(True)
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass
    _trim_system_ram()

    rss_after, avail_after = _read_ram_bytes()
    vram_after = _read_vram_free_bytes()
    tag = f" ({label})" if label else ""
    parts = []
    if vram_before is not None and vram_after is not None:
        parts.append(f"VRAM free: {vram_before / 1e9:.2f} -> {vram_after / 1e9:.2f} GB")
    if rss_before is not None and rss_after is not None:
        parts.append(f"RAM RSS: {rss_before / 1e9:.2f} -> {rss_after / 1e9:.2f} GB")
    if avail_before is not None and avail_after is not None:
        parts.append(f"RAM avail: {avail_before / 1e9:.2f} -> {avail_after / 1e9:.2f} GB")
    logging.info(f"FreeRamAndVram{tag}: " + (" | ".join(parts) if parts else "done"))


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


class FreeRamAndVram:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "value": (ANY, {"tooltip": "Pass-through value that sets when memory cleanup runs."}),
            },
        }

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("value",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "video/upscale"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, value=None):
        if value is not None:
            free_ram_and_vram(type(value).__name__)
        return (value,)


class RelayVSRStreamSave50Pct:
    """Wrapper around RelayVSRStreamSave that defaults to +50% (1.5x) of the input video's dimensions."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "samples": ("LATENT",),
                "path": ("STRING", {"forceInput": True, "tooltip": "the keyframes node's path output"}),
                "frame_count": ("INT", {"forceInput": True, "tooltip": "the keyframes node's frames output"}),
                "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "size": (["1.5x (+50%)", "fit 4K", "model size", "custom"], {"tooltip": "1.5x (+50%): always upscale input video by 50% (even dims). fit 4K / model size / custom match RelayVSRStreamSave."}),
                "width": ("INT", {"default": 3840, "min": 16, "max": 16384, "tooltip": "used only with size = custom"}),
                "height": ("INT", {"default": 2160, "min": 16, "max": 16384}),
                "crf": ("INT", {"default": 17, "min": 0, "max": 51}),
                "filename_prefix": ("STRING", {"default": "upscale/relayvsr"}),
            }
        }

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "video/upscale"

    def run(self, vae, samples, path, frame_count, detail, size, width, height, crf, filename_prefix):
        import nodes as comfy_nodes

        save_cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("RelayVSRStreamSave")
        if save_cls is None:
            raise RuntimeError("RelayVSRStreamSave not loaded (requires comfyui-relayvsr-stream).")
        if size == "1.5x (+50%)":
            mod = sys.modules.get(save_cls.__module__)
            if mod is None or not hasattr(mod, "_probe"):
                raise RuntimeError("Could not locate RelayVSRStreamSave._probe helper.")
            source = mod._video_file(path) if hasattr(mod, "_video_file") else path
            orig_w, orig_h, _ = mod._probe(source)
            out_w = max(2, round(orig_w * 1.5) // 2 * 2)
            out_h = max(2, round(orig_h * 1.5) // 2 * 2)
            logging.info(f"RelayVSRStreamSave50Pct: {orig_w}x{orig_h} -> {out_w}x{out_h} (+50%)")
            size, width, height = "custom", out_w, out_h
        return save_cls().run(vae, samples, path, frame_count, detail, size, width, height, crf, filename_prefix)


NODE_CLASS_MAPPINGS = {
    "VideoToFileForStream": VideoToFileForStream,
    "FreeRamAndVram": FreeRamAndVram,
    "RelayVSRStreamSave50Pct": RelayVSRStreamSave50Pct,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VideoToFileForStream": "Video to File (RelayVSR Stream)",
    "FreeRamAndVram": "Free RAM + VRAM",
    "RelayVSRStreamSave50Pct": "RelayVSR Decode + Save (+50%)",
}
