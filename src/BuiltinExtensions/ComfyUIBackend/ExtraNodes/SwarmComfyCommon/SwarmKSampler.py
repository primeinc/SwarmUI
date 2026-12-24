import torch, struct, json, threading, os, time, sys
from contextvars import ContextVar
from io import BytesIO
from PIL import Image
import latent_preview, comfy
from server import PromptServer
from comfy.model_base import SDXL, SVD_img2vid, Flux, Flux2, WAN21, Chroma, QwenImage21
from comfy import nested_tensor, supported_models
import numpy as np
from math import ceil
from comfy_execution.utils import get_executing_context
from comfy_extras.nodes_flux import Flux2Scheduler
from comfy_extras.nodes_ideogram4 import ideogram4_sigmas
from comfy_extras.nodes_custom_sampler import Guider_DualModel

# The monkeypatch is process-global but its active mode must NOT be. A
# process-wide counter changes native Comfy previews in unrelated threads.
# Store one ContextVar on latent_preview so reloaded copies of this module
# still share the same mode with the original monkeypatch.
if not hasattr(latent_preview, "_swarm_preview_context"):
    latent_preview._swarm_preview_context = ContextVar("swarm_async_preview_active", default=False)
_preview_context = latent_preview._swarm_preview_context

def _swarm_preview_active():
    return _preview_context.get()

def _swarm_preview_begin():
    return _preview_context.set(True)

def _swarm_preview_end(token):
    _preview_context.reset(token)

if not getattr(latent_preview.preview_to_image, "_swarm_patched", False):
    _original_preview_to_image = latent_preview.preview_to_image
    # Copy/paste of preview_to_image but with the Image.fromarray on unloaded data removed
    def _swarm_preview_to_image(latent_image, do_scale=True):
        if not _swarm_preview_active():
            return _original_preview_to_image(latent_image, do_scale)
        if do_scale:
            latents_ubyte = (((latent_image + 1.0) / 2.0).clamp(0, 1).mul(0xFF))
        else:
            latents_ubyte = (latent_image.clamp(0, 1).mul(0xFF))
        latents_ubyte = latents_ubyte.to(device="cpu", dtype=torch.uint8)
        return latents_ubyte
    _swarm_preview_to_image._swarm_patched = True
    latent_preview.preview_to_image = _swarm_preview_to_image

def slerp(val, low, high):
    low_norm = low / torch.norm(low, dim=1, keepdim=True)
    high_norm = high / torch.norm(high, dim=1, keepdim=True)
    dot = (low_norm * high_norm).sum(1)
    if dot.mean() > 0.9995:
        return low * val + high * (1 - val)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    res = (torch.sin((1.0 - val) * omega) / so).unsqueeze(1) * low + (torch.sin(val * omega) / so).unsqueeze(1) * high
    return res


def slerp_flat(val, low, high):
    low_flat = low.reshape(-1)
    high_flat = high.reshape(-1)
    low_length = torch.linalg.vector_norm(low_flat)
    high_length = torch.linalg.vector_norm(high_flat)
    if low_length == 0 or high_length == 0:
        return torch.lerp(low, high, val)
    dot = torch.clamp(torch.dot(low_flat / low_length, high_flat / high_length), -1.0, 1.0)
    if torch.abs(dot) > 0.9995:
        return torch.lerp(low, high, val)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    return torch.sin((1.0 - val) * omega) / so * low + torch.sin(val * omega) / so * high


def swarm_partial_noise(seed, latent_image, generator=None):
    if generator is None:
        generator = torch.manual_seed(seed)
    return torch.randn(latent_image.size(), dtype=latent_image.dtype, layout=latent_image.layout, generator=generator, device="cpu")


def swarm_fixed_noise_inner(seed, latent_image, var_seed, var_seed_strength, generators=None, var_generators=None, use_flat_slerp=False):
    noises = []
    for i in range(latent_image.size()[0]):
        if var_seed_strength > 0:
            generator = generators[i] if generators is not None else None
            var_generator = var_generators[i] if var_generators is not None else None
            noise = swarm_partial_noise(seed, latent_image[i], generator)
            var_noise = swarm_partial_noise(var_seed + i, latent_image[i], var_generator)
            if noise.ndim == 4: # Video models are B C F H W, we're in a B loop already so sub-iterate over F (Frames)
                for j in range(noise.shape[1]):
                    noise[:, j] = slerp(var_seed_strength, noise[:, j], var_noise[:, j])
            elif use_flat_slerp:
                noise = slerp_flat(var_seed_strength, noise, var_noise)
            else:
                noise = slerp(var_seed_strength, noise, var_noise)
        else:
            generator = generators[i] if generators is not None else None
            noise = swarm_partial_noise(seed + i, latent_image[i], generator)
        noises.append(noise)
    return torch.stack(noises, dim=0)


def swarm_fixed_noise(seed, latent_image, var_seed, var_seed_strength):
    if latent_image.is_nested:
        tensors = latent_image.unbind()
        batch_size = max(t.size()[0] for t in tensors)
        generators = [torch.Generator(device="cpu").manual_seed(seed if var_seed_strength > 0 else seed + i) for i in range(batch_size)]
        var_generators = [torch.Generator(device="cpu").manual_seed(var_seed + i) for i in range(batch_size)] if var_seed_strength > 0 else None
        noises = []
        for t in tensors:
            use_flat_slerp = t.ndim == 4 and t.shape[2] == 2
            noises.append(swarm_fixed_noise_inner(seed, t, var_seed, var_seed_strength, generators, var_generators, use_flat_slerp))
        return nested_tensor.NestedTensor(noises)
    else:
        return swarm_fixed_noise_inner(seed, latent_image, var_seed, var_seed_strength)


def get_preview_metadata():
    # Only the current execution context can identify the preview's owner.
    # ComfyUI's last_prompt_id/last_node_id are process-global and may belong
    # to an entirely different generation by the time a worker emits pixels.
    executing_context = get_executing_context()
    prompt_id = executing_context.prompt_id if executing_context is not None else None
    node_id = executing_context.node_id if executing_context is not None else None
    return {"node_id": node_id, "prompt_id": prompt_id, "display_node_id": node_id,
            "parent_node_id": node_id, "real_node_id": node_id}


def make_swarm_preview_state():
    metadata = get_preview_metadata()
    client_id = PromptServer.instance.client_id
    # Never send an unowned preview. A missing execution context is not
    # permission to guess from a process-global most-recent job.
    owned = bool(metadata["prompt_id"] and metadata["node_id"] and client_id)
    if not owned:
        print("[H3TRACE-ROUTE] source=SwarmKSampler preview_disabled=no_execution_identity_or_client",
              file=sys.stderr, flush=True)
    return {"lock": threading.Lock(), "active": owned, "last_step_sent": -1,
            "metadata": metadata, "client_id": client_id}


def _swarm_h3_trace_shapes(tensor):
    """Shape-only inspection; does not read pixels or synchronize the GPU."""
    if getattr(tensor, "is_nested", False):
        return [list(item.shape) for item in tensor.unbind()]
    return [list(tensor.shape)]


def _swarm_h3_trace_snapshot(model, positive, latent_samples):
    """Summarize effective H3 reference/keyframe conditioning without logging data."""
    refs, keyframes, text_tokens = [], [], []
    for entry in positive:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        embedding, options = entry[0], entry[1]
        shape = getattr(embedding, "shape", ())
        if len(shape) > 1:
            text_tokens.append(int(shape[1]))
        if not isinstance(options, dict):
            continue
        for block in options.get("minimax_refs") or []:
            if isinstance(block, dict):
                refs.append({
                    "kind": block.get("kind"), "latent_h": block.get("latent_h"),
                    "latent_w": block.get("latent_w"),
                    "latent_shape": list(block["latent"].shape) if block.get("latent") is not None else None,
                })
        for block in options.get("minimax_keyframes") or []:
            if isinstance(block, dict):
                keyframes.append({
                    "frame": block.get("resolved_frame_index"),
                    "latent_shape": list(block["latent"].shape) if block.get("latent") is not None else None,
                })
    return {
        "model_type": type(model.model).__name__,
        "latent_shapes": _swarm_h3_trace_shapes(latent_samples),
        "text_tokens": text_tokens, "refs": refs, "keyframes": keyframes,
        "disable_cfg1_optimization": bool(model.model_options.get("disable_cfg1_optimization", False)),
    }


def _swarm_h3_trace_residency(model):
    """Comfy ModelPatcher GPU weight residency, not just PyTorch tensor allocations.

    Mirrors ComfyUI DynamicVramModelPatcher.loaded_size() semantics (revision
    c844cb672186f187bf9455e2808821417a10d296); no weight copies or sync.
    """
    resident = model.loaded_size()
    total = model.model_size()
    return {
        "weights_resident_mb": round(resident / (1024 * 1024), 1),
        "weights_offloaded_mb": round(max(0, total - resident) / (1024 * 1024), 1),
        "weights_total_mb": round(total / (1024 * 1024), 1),
        "dynamic_model": bool(model.is_dynamic()),
    }


def _swarm_h3_trace_timed_callback(callback, emit, clock=None, residency=None):
    """Time actual sampling callbacks, excluding preview and trace overhead."""
    if clock is None:
        clock = time.perf_counter
    last = clock()

    def traced(step, x0, x, total_steps):
        nonlocal last
        arrived = clock()
        result = callback(step, x0, x, total_steps)
        departed = clock()
        info = {"event": "step", "step": step + 1, "total_steps": total_steps,
                "elapsed_s": round(arrived - last, 3),
                "callback_s": round(departed - arrived, 3)}
        if residency is not None:
            info.update(residency())
        emit(info)
        # Neither preview generation nor telemetry belongs in the next step's
        # model-runtime interval.
        last = clock()
        return result

    return traced


def _swarm_h3_trace_emit(event, identity, payload):
    info = {"event": event, "prompt_id": identity.get("prompt_id"),
            "node_id": identity.get("node_id")}
    info.update(payload)
    # Swarm's self-start monitor reads the child's STDERR directly.
    # Do not rely on the root INFO logging level being enabled in ComfyUI.
    print("[H3PERF] " + json.dumps(info, sort_keys=True), file=sys.stderr, flush=True)


def swarm_send_extra_preview(id, image, preview_metadata, *, client_id=None):
    server = PromptServer.instance
    metadata = preview_metadata.copy()
    metadata["mime_type"] = "image/jpeg"
    metadata["id"] = id
    metadata_json = json.dumps(metadata).encode('utf-8')
    bytesIO = BytesIO()
    image.save(bytesIO, format="JPEG", quality=90, compress_level=4)
    image_bytes = bytesIO.getvalue()
    combined_data = bytearray()
    combined_data.extend(struct.pack(">I", len(metadata_json)))
    combined_data.extend(metadata_json)
    combined_data.extend(image_bytes)
    server.send_sync(9999123, combined_data, sid=server.client_id if client_id is None else client_id)


def swarm_send_animated_preview(id, images, preview_metadata, *, client_id=None):
    server = PromptServer.instance
    bytesIO = BytesIO()
    images[0].save(bytesIO, save_all=True, duration=int(1000.0/6), append_images=images[1 : len(images)], lossless=False, quality=60, method=0, format='WEBP')
    bytesIO.seek(0)
    image_bytes = bytesIO.getvalue()
    metadata = preview_metadata.copy()
    metadata["mime_type"] = "image/webp"
    metadata["id"] = id
    metadata_json = json.dumps(metadata).encode('utf-8')
    combined_data = bytearray()
    combined_data.extend(struct.pack(">I", len(metadata_json)))
    combined_data.extend(metadata_json)
    combined_data.extend(image_bytes)
    server.send_sync(9999123, combined_data, sid=server.client_id if client_id is None else client_id)


def calculate_sigmas_scheduler(model, scheduler_name, steps, sigma_min, sigma_max, rho):
    model_sampling = model.get_model_object("model_sampling")
    if scheduler_name == "karras":
        return comfy.k_diffusion.sampling.get_sigmas_karras(n=steps, sigma_min=sigma_min if sigma_min >= 0 else float(model_sampling.sigma_min), sigma_max=sigma_max if sigma_max >= 0 else float(model_sampling.sigma_max), rho=rho)
    elif scheduler_name == "exponential":
        return comfy.k_diffusion.sampling.get_sigmas_exponential(n=steps, sigma_min=sigma_min if sigma_min >= 0 else float(model_sampling.sigma_min), sigma_max=sigma_max if sigma_max >= 0 else float(model_sampling.sigma_max))
    else:
        return None


def _swarm_preview_frame_to_image(frame):
    # Normal Comfy previewers return PIL.Image. Swarm's async preview monkeypatch
    # returns a CPU uint8 tensor. Accept both so a bypassed/replaced monkeypatch
    # cannot crash the preview sender.
    if isinstance(frame, Image.Image):
        return frame
    if torch.is_tensor(frame):
        return Image.fromarray(frame.numpy())
    raise TypeError(f"Unsupported Swarm preview frame type: {type(frame).__name__}")


def make_swarm_sampler_callback(steps, device, model, previews, preview_state):
    previewer = latent_preview.get_previewer(device, model.model.latent_format) if previews != "none" else None
    pbar = comfy.utils.ProgressBar(steps)
    def callback(step, x0, x, total_steps):
        pbar.update_absolute(step + 1, total_steps, None)
        if previewer and preview_state["active"]:
            if getattr(x0, "is_nested", False) and hasattr(x0, "tensors"):
                x0 = x0.tensors[0]
            if x0.ndim == 5:
                # video shape is [batch, channels, backwards time, width, height], for previews needs to be swapped to [forwards time, channels, width, height]
                x0 = x0[0].permute(1, 0, 2, 3)
                #x0 = torch.flip(x0, [0]) # it is unclear when the backwardsness applies or not
            def decode(index):
                return previewer.decode_latent_to_preview_image("JPEG", x0[index:index+1])[1]
            animated = False
            frames = []
            if previews == "iterate":
                frames = [(0, decode(step % x0.shape[0]))]
            elif previews == "animate":
                if x0.shape[0] == 1:
                    frames = [(0, decode(0))]
                else:
                    animated = True
                    frames = [decode(i) for i in range(x0.shape[0])]
            elif previews == "default":
                frames = [(i, decode(i)) for i in range(x0.shape[0])]
            elif previews == "one":
                frames = [(0, decode(0))]
            elif previews == "second":
                frames = [(0, decode(1 % x0.shape[0]))]
            event = None
            if getattr(x0.device, "type", None) == "cuda":
                event = torch.cuda.Event()
                event.record()
            def send_preview():
                if event is not None:
                    event.synchronize()
                with preview_state["lock"]:
                    # Old samplers cannot submit previews into a newer generation.
                    if not preview_state["active"] or step < preview_state["last_step_sent"]:
                        return
                    if animated:
                        swarm_send_animated_preview(0, [_swarm_preview_frame_to_image(frame) for frame in frames], preview_state["metadata"],
                                                    client_id=preview_state["client_id"])
                    else:
                        for id, frame in frames:
                            swarm_send_extra_preview(id, _swarm_preview_frame_to_image(frame), preview_state["metadata"],
                                                     client_id=preview_state["client_id"])
                    preview_state["last_step_sent"] = step
            threading.Thread(target=send_preview, daemon=True).start()
    return callback


def loglinear_interp(t_steps, num_steps):
    """
    Performs log-linear interpolation of a given array of decreasing numbers.
    """
    xs = np.linspace(0, 1, len(t_steps))
    ys = np.log(t_steps[::-1])

    new_xs = np.linspace(0, 1, num_steps)
    new_ys = np.interp(new_xs, xs, ys)

    interped_ys = np.exp(new_ys)[::-1].copy()
    return interped_ys


AYS_NOISE_LEVELS = {
    "SD1": [14.6146412293, 6.4745760956,  3.8636745985,  2.6946151520, 1.8841921177,  1.3943805092,  0.9642583904,  0.6523686016, 0.3977456272,  0.1515232662,  0.0291671582],
    "SDXL":[14.6146412293, 6.3184485287,  3.7681790315,  2.1811480769, 1.3405244945,  0.8620721141,  0.5550693289,  0.3798540708, 0.2332364134,  0.1114188177,  0.0291671582],
    "SVD": [700.00, 54.5, 15.886, 7.977, 4.248, 1.789, 0.981, 0.403, 0.173, 0.034, 0.002],
    # Flux and Wan from https://github.com/comfyanonymous/ComfyUI/pull/7584
    "Flux": [0.9968, 0.9886, 0.9819, 0.975, 0.966, 0.9471, 0.9158, 0.8287, 0.5512, 0.2808, 0.001],
    "Flux2": [1.0, 0.6509, 0.4374, 0.2932, 0.1893, 0.1108, 0.0495, 0.00031], # https://huggingface.co/fal/FLUX.2-dev-Turbo#usage
    "QwenImage21": [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.001], # https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/model_index.json with a tail value
    "Wan": [1.0, 0.997, 0.995, 0.993, 0.991, 0.989, 0.987, 0.985, 0.98, 0.975, 0.973, 0.968, 0.96, 0.946, 0.927, 0.902, 0.864, 0.776, 0.539, 0.208, 0.001],
    # https://github.com/comfyanonymous/ComfyUI/commit/08ff5fa08a92e0b3f23b9abec979a830a6cffb03#diff-3e4e70e402dcd9e1070ad71ef9292277f10d9faccf36a1c405c0c717a7ee6485R23
    "Chroma": [0.992, 0.99, 0.988, 0.985, 0.982, 0.978, 0.973, 0.968, 0.961, 0.953, 0.943, 0.931, 0.917, 0.9, 0.881, 0.858, 0.832, 0.802, 0.769, 0.731, 0.69, 0.646, 0.599, 0.55, 0.501, 0.451, 0.402, 0.355, 0.311, 0.27, 0.232, 0.199, 0.169, 0.143, 0.12, 0.101, 0.084, 0.07, 0.058, 0.048, 0.001]
}


def split_latent_tensor(latent_tensor, tile_size=1024, scale_factor=8):
    """Generate tiles for a given latent tensor, considering the scaling factor."""
    latent_tile_size = tile_size // scale_factor  # Adjust tile size for latent space
    height, width = latent_tensor.shape[-2:]

    # Determine the number of tiles needed
    num_tiles_x = ceil(width / latent_tile_size)
    num_tiles_y = ceil(height / latent_tile_size)

    # If width or height is an exact multiple of the tile size, add an additional tile for overlap
    if width % latent_tile_size == 0:
        num_tiles_x += 1
    if height % latent_tile_size == 0:
        num_tiles_y += 1

    # Calculate the overlap
    overlap_x = 0 if num_tiles_x == 1 else (num_tiles_x * latent_tile_size - width) / (num_tiles_x - 1)
    overlap_y = 0 if num_tiles_y == 1 else (num_tiles_y * latent_tile_size - height) / (num_tiles_y - 1)
    if overlap_x < 32 and num_tiles_x > 1:
        num_tiles_x += 1
        overlap_x = (num_tiles_x * latent_tile_size - width) / (num_tiles_x - 1)
    if overlap_y < 32 and num_tiles_y > 1:
        num_tiles_y += 1
        overlap_y = (num_tiles_y * latent_tile_size - height) / (num_tiles_y - 1)

    tiles = []

    for i in range(num_tiles_y):
        for j in range(num_tiles_x):
            x_start = j * latent_tile_size - j * overlap_x
            y_start = i * latent_tile_size - i * overlap_y

            # Correct for potential float precision issues
            x_start = round(x_start)
            y_start = round(y_start)

            # Crop the tile from the latent tensor
            tile_tensor = latent_tensor[..., y_start:y_start + latent_tile_size, x_start:x_start + latent_tile_size]
            tiles.append(((x_start, y_start, x_start + latent_tile_size, y_start + latent_tile_size), tile_tensor))

    return tiles


def crop_conditioning(conditioning, coords):
    """Crop SeedVR2 spatial conditioning to a tile without modifying the full-image conditioning."""
    left, upper, right, lower = coords
    result = []
    for embedding, metadata in conditioning:
        metadata = metadata.copy()
        if "condition" in metadata:
            metadata["condition"] = metadata["condition"][..., upper:lower, left:right]
        result.append([embedding, metadata])
    return result


def stitch_latent_tensors(original_size, tiles, scale_factor=8):
    """Stitch tiles together to create the final upscaled latent tensor with overlaps."""
    result = torch.zeros(original_size)

    # We assume tiles come in the format [(coordinates, tile), ...]
    sorted_tiles = sorted(tiles, key=lambda x: (x[0][1], x[0][0]))  # Sort by upper then left

    # Variables to keep track of the current row's starting point
    current_row_upper = None

    for (left, upper, right, lower), tile in sorted_tiles:

        # Check if we're starting a new row
        if current_row_upper != upper:
            current_row_upper = upper
            first_tile_in_row = True
        else:
            first_tile_in_row = False

        tile_width = right - left
        tile_height = lower - upper
        feather = tile_width // 8  # Assuming feather size is consistent with the example

        mask = torch.ones_like(tile)

        if not first_tile_in_row:  # Left feathering for tiles other than the first in the row
            for t in range(feather):
                mask[..., :, t:t+1] *= (1.0 / feather) * (t + 1)

        if upper != 0:  # Top feathering for all tiles except the first row
            for t in range(feather):
                mask[..., t:t+1, :] *= (1.0 / feather) * (t + 1)

        # Apply the feathering mask
        combined_area = tile * mask + result[..., upper:lower, left:right] * (1.0 - mask)
        result[..., upper:lower, left:right] = combined_area

    return result

#comfy/ComfyUI/comfy/samplers.py - sample
def samplers_sample(model, noise, positive, negative, cfg, device, sampler, sigmas, model_options={}, latent_image=None, denoise_mask=None, callback=None, disable_pbar=False, seed=None, model_negative=None):
    # Guider_DualModel(model, model_negative) if model_negative is not None else comfy.samplers.CFGGuider(model)
    cfg_guider = Guider_DualModel(model, model_negative) if model_negative is not None else comfy.samplers.CFGGuider(model)
    cfg_guider.set_conds(positive, negative)
    cfg_guider.set_cfg(cfg)
    return cfg_guider.sample(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed)


#comfy/ComfyUI/comfy/samplers.py - KSampler
class PatchedKSampler(comfy.samplers.KSampler):
    def sample(self, noise, positive, negative, cfg, latent_image=None, start_step=None, last_step=None, force_full_denoise=False, denoise_mask=None, sigmas=None, callback=None, disable_pbar=False, seed=None, model_negative=None, expected_step_count=0):
        if sigmas is None:
            sigmas = self.sigmas

        if last_step is not None and last_step < (len(sigmas) - 1):
            sigmas = sigmas[:last_step + 1]
            if force_full_denoise:
                sigmas[-1] = 0

        if start_step is not None:
            if start_step < (len(sigmas) - 1):
                sigmas = sigmas[start_step:]
            else:
                if expected_step_count > 0:
                    raise ValueError(
                        f"[QWEN21-SEG] SAMPLER STEP MISMATCH: expected "
                        f"{expected_step_count} real denoising evaluations; got 0 "
                        f"(scheduled={self.steps}, start={start_step}, "
                        f"available_sigma_intervals={len(sigmas)-1}). "
                        "Refusing an unchanged latent instead of silently pretending to edit."
                    )
                if latent_image is not None:
                    return latent_image
                else:
                    return torch.zeros_like(noise)

        # This is the ACTUAL Comfy sampler sigma boundary, not a planned graph.
        # Qwen segment workflows pass their requested iteration count so we fail
        # before expensive model execution if a scheduler silently truncated it.
        if expected_step_count > 0:
            actual_count = max(0, len(sigmas) - 1)
            if actual_count != expected_step_count:
                raise ValueError(
                    f"[QWEN21-SEG] SAMPLER STEP MISMATCH: expected "
                    f"{expected_step_count} sigma transitions; got "
                    f"{actual_count} (scheduled={self.steps}, start={start_step}, "
                    f"scheduler={self.scheduler}). Refusing truncated inference."
                )
            # These are actual ModelPatcher entries, not proof of their source or
            # semantic fidelity. Unique key counts can remain constant for two LoRAs
            # patching the same layers; contribution count distinguishes that.
            patches = getattr(self.model, "patches", {})
            contributions = sum(len(entries) for entries in patches.values())
            print(
                f"[QWEN21-SEG] sampler runtime: expected_steps={expected_step_count} "
                f"actual_steps={actual_count} scheduled_steps={self.steps} start={start_step} "
                f"patch_keys={len(patches)} patch_contributions={contributions} "
                f"patch_uuid={getattr(self.model, 'patches_uuid', '(unavailable)')}",
                flush=True,
            )
        sampler = comfy.samplers.sampler_object(self.sampler)
        # A sigma schedule is only a plan. Observe the callbacks actually emitted
        # by the real Comfy sampler so 4 scheduled intervals cannot masquerade
        # as 4 completed iterations. This is not a count of DiT forward calls:
        # some samplers evaluate the model multiple times per iteration.
        observed_steps = 0

        def observed_callback(step, x0, x, total_steps):
            nonlocal observed_steps
            observed_steps += 1
            if callback is not None:
                return callback(step, x0, x, total_steps)

        samples = samplers_sample(
            self.model, noise, positive, negative, cfg, self.device, sampler,
            sigmas, self.model_options, latent_image=latent_image,
            denoise_mask=denoise_mask,
            callback=observed_callback if expected_step_count > 0 else callback,
            disable_pbar=disable_pbar, seed=seed, model_negative=model_negative
        )
        if expected_step_count > 0:
            print(
                f"[QWEN21-SEG] sampler completed_steps={observed_steps} "
                f"requested_steps={expected_step_count}",
                flush=True,
            )
            if observed_steps != expected_step_count:
                raise ValueError(
                    f"[QWEN21-SEG] EXECUTION STEP MISMATCH: requested "
                    f"{expected_step_count} completed sampler iterations but "
                    f"observed {observed_steps} callback events."
                )
        return samples


#comfy/ComfyUI/comfy/sample.py - sample
def sample_sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=1.0, disable_noise=False, start_step=None, last_step=None, force_full_denoise=False, noise_mask=None, sigmas=None, callback=None, disable_pbar=False, seed=None, model_negative=None, expected_step_count=0):
    sampler = PatchedKSampler(model, steps=steps, device=model.load_device, sampler=sampler_name, scheduler=scheduler, denoise=denoise, model_options=model.model_options)

    samples = sampler.sample(noise, positive, negative, cfg=cfg, latent_image=latent_image, start_step=start_step, last_step=last_step, force_full_denoise=force_full_denoise, denoise_mask=noise_mask, sigmas=sigmas, callback=callback, disable_pbar=disable_pbar, seed=seed, model_negative=model_negative, expected_step_count=expected_step_count)
    samples = samples.to(device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())
    return samples


class SwarmKSampler:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.5, "round": 0.001}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, ),
                "scheduler": (["turbo", "align_your_steps", "ltxv", "ltxv-image", "flux2", "ideogram4", "ideogram4turbo"] + comfy.samplers.KSampler.SCHEDULERS, ),
                "positive": ("CONDITIONING", ),
                "negative": ("CONDITIONING", ),
                "latent_image": ("LATENT", ),
                "start_at_step": ("INT", {"default": 0, "min": 0, "max": 10000}),
                "end_at_step": ("INT", {"default": 10000, "min": 0, "max": 10000}),
                "var_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "var_seed_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "round": 0.001}),
                "sigma_max": ("FLOAT", {"default": -1, "min": -1.0, "max": 1000.0, "step":0.01, "round": False}),
                "sigma_min": ("FLOAT", {"default": -1, "min": -1.0, "max": 1000.0, "step":0.01, "round": False}),
                "rho": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step":0.01, "round": False}),
                "add_noise": (["enable", "disable"], ),
                "return_with_leftover_noise": (["disable", "enable"], ),
                "previews": (["default", "none", "one", "second", "iterate", "animate"], ),
                "tile_sample": ("BOOLEAN", {"default": False}),
                "tile_size": ("INT", {"default": 1024, "min": 256, "max": 4096}),
            },
            "optional": {
                "model_negative": ("MODEL", ),
                "expected_step_count": ("INT", {"default": 0, "min": 0, "max": 10000}),
            }
        }

    CATEGORY = "SwarmUI/sampling"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run_sampling"
    DESCRIPTION = "Works like a vanilla Comfy KSamplerAdvanced, but with extra inputs for advanced features such as sigma scale, tiling, previews, etc."

    def sample(self, model, noise_seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, start_at_step, end_at_step, var_seed, var_seed_strength, sigma_max, sigma_min, rho, add_noise, return_with_leftover_noise, previews, model_negative=None, expected_step_count=0):
        device = comfy.model_management.get_torch_device()
        latent_samples = latent_image["samples"]
        latent_samples = comfy.sample.fix_empty_latent_channels(model, latent_samples)
        disable_noise = add_noise == "disable"

        if disable_noise:
            noise = comfy.sample.prepare_empty_noise(latent_samples)
        else:
            noise = swarm_fixed_noise(noise_seed, latent_samples, var_seed, var_seed_strength)

        noise_mask = None
        if "noise_mask" in latent_image:
            noise_mask = latent_image["noise_mask"]

        width = latent_image["samples"].shape[-1]
        height = latent_image["samples"].shape[-2]
        sigmas = None
        if scheduler == "turbo":
            timesteps = torch.flip(torch.arange(1, 11) * 100 - 1, (0,))[:steps]
            sigmas = model.model.model_sampling.sigma(timesteps)
            sigmas = torch.cat([sigmas, sigmas.new_zeros([1])])
        elif scheduler == "ltx" or scheduler == "ltxv-image":
            from comfy_extras.nodes_lt import LTXVScheduler
            sigmas = LTXVScheduler.execute(steps, 2.05, 0.95, True, 0.1, latent_image if scheduler == "ltxv-image" else None).result[0]
        elif scheduler == "flux2":
            sigmas = Flux2Scheduler.execute(steps, width * 16, height * 16).result[0]
        elif scheduler == "align_your_steps":
            if isinstance(model.model, SDXL):
                model_type = "SDXL"
            elif isinstance(model.model, SVD_img2vid):
                model_type = "SVD"
            elif isinstance(model.model, Flux):
                model_type = "Flux"
            elif isinstance(model.model, Flux2):
                model_type = "Flux2"
            elif isinstance(model.model, WAN21):
                model_type = "Wan"
            elif isinstance(model.model, Chroma):
                model_type = "Chroma"
            elif isinstance(model.model, QwenImage21):
                model_type = "QwenImage21"
            else:
                print(f"AlignYourSteps: Unknown model type: {type(model.model)}, defaulting to SD1")
                model_type = "SD1"
            sigmas = AYS_NOISE_LEVELS[model_type][:]
            if (steps + 1) != len(sigmas):
                sigmas = loglinear_interp(sigmas, steps + 1)
            sigmas[-1] = 0
            sigmas = torch.FloatTensor(sigmas)
        elif scheduler == "ideogram4" and isinstance(model.model.model_config, supported_models.Ideogram46):
            sigmas = ideogram4_sigmas(steps, width * 16, height * 16, 1.25, 2.25, alpha=0.25)
        elif scheduler == "ideogram4":
            sigmas = ideogram4_sigmas(steps, width * 16, height * 16, 0, 1.75, alpha=0.5)
        elif scheduler == "ideogram4turbo":
            sigmas = ideogram4_sigmas(steps, width * 16, height * 16, 0.5, 1.75, alpha=0.5)
        elif sigma_min >= 0 and sigma_max >= 0 and scheduler in ["karras", "exponential"]:
            if sampler_name in ['dpm_2', 'dpm_2_ancestral']:
                sigmas = calculate_sigmas_scheduler(model, scheduler, steps + 1, sigma_min, sigma_max, rho)
                sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
            else:
                sigmas = calculate_sigmas_scheduler(model, scheduler, steps, sigma_min, sigma_max, rho)
            sigmas = sigmas.to(device)
        
        out = latent_image.copy()
        if steps > 0:
            # Diagnostics are opt-in. Inference and GPU synchronization stay unchanged.
            trace_requested = os.environ.get("SWARM_H3_TRACE") == "1"
            trace_model_class = type(model.model).__name__
            trace_enabled = trace_requested and "MiniMaxH3" in trace_model_class
            trace_identity = get_preview_metadata() if trace_requested else None
            if trace_requested:
                print(f"[H3TRACE-ROUTE] source=SwarmKSampler model={trace_model_class} active={trace_enabled} prompt_id={trace_identity.get('prompt_id')} node_id={trace_identity.get('node_id')}", file=sys.stderr, flush=True)
            trace_started = time.perf_counter() if trace_enabled else None
            trace_success = False
            if trace_enabled:
                details = _swarm_h3_trace_snapshot(model, positive, latent_samples)
                details.update({"cfg": cfg, "steps": steps, "sampler": sampler_name,
                                "scheduler": scheduler, "previews": previews,
                                "start_at_step": start_at_step, "end_at_step": end_at_step,
                                "device": str(device),
                                "patch_keys": len(getattr(model, "patches", {}) or {})})
                if getattr(device, "type", None) == "cuda":
                    details["cuda_allocated_mb"] = round(torch.cuda.memory_allocated(device) / (1024 * 1024), 1)
                    details["cuda_reserved_mb"] = round(torch.cuda.memory_reserved(device) / (1024 * 1024), 1)
                details.update(_swarm_h3_trace_residency(model))
                _swarm_h3_trace_emit("start", trace_identity, details)
            preview_state = make_swarm_preview_state()
            preview_token = _swarm_preview_begin()
            try:
                callback = make_swarm_sampler_callback(steps, device, model, previews, preview_state)
                if trace_enabled:
                    callback = _swarm_h3_trace_timed_callback(
                        callback, lambda event: _swarm_h3_trace_emit(event["event"], trace_identity, event),
                        residency=lambda: _swarm_h3_trace_residency(model))

                samples = sample_sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_samples,
                                        denoise=1.0, disable_noise=disable_noise, start_step=start_at_step, last_step=end_at_step,
                                        force_full_denoise=return_with_leftover_noise == "disable", noise_mask=noise_mask, sigmas=sigmas, callback=callback, seed=noise_seed, model_negative=model_negative, expected_step_count=expected_step_count)
                out["samples"] = samples
                trace_success = True
            finally:
                if trace_enabled:
                    details = {"elapsed_s": round(time.perf_counter() - trace_started, 3), "success": trace_success}
                    if getattr(device, "type", None) == "cuda":
                        details["cuda_allocated_mb"] = round(torch.cuda.memory_allocated(device) / (1024 * 1024), 1)
                        details["cuda_reserved_mb"] = round(torch.cuda.memory_reserved(device) / (1024 * 1024), 1)
                    details.update(_swarm_h3_trace_residency(model))
                    _swarm_h3_trace_emit("finish", trace_identity, details)
                with preview_state["lock"]:
                    preview_state["active"] = False
                _swarm_preview_end(preview_token)
        return (out, )

    # tiled sample version of sample function
    def tiled_sample(self, model, noise_seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, start_at_step, end_at_step, var_seed, var_seed_strength, sigma_max, sigma_min, rho, add_noise, return_with_leftover_noise, previews, tile_size, model_negative=None, expected_step_count=0):
        out = latent_image.copy()
        # split image into tiles
        latent_samples = latent_image["samples"]
        tiles = split_latent_tensor(latent_samples, tile_size=tile_size)
        # resample each tile using self.sample
        resampled_tiles = []
        for coords, tile in tiles:
            tile_positive = crop_conditioning(positive, coords)
            tile_negative = crop_conditioning(negative, coords)
            resampled_tile = self.sample(model, noise_seed, steps, cfg, sampler_name, scheduler, tile_positive, tile_negative, {"samples": tile}, start_at_step, end_at_step, var_seed, var_seed_strength, sigma_max, sigma_min, rho, add_noise, return_with_leftover_noise, previews, model_negative=model_negative, expected_step_count=expected_step_count)
            resampled_tiles.append((coords, resampled_tile[0]["samples"]))
        # stitch the tiles to get the final upscaled image
        result = stitch_latent_tensors(latent_samples.shape, resampled_tiles)
        out["samples"] = result
        return (out,)

    def run_sampling(self, model, noise_seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, start_at_step, end_at_step, var_seed, var_seed_strength, sigma_max, sigma_min, rho, add_noise, return_with_leftover_noise, previews, tile_sample,  tile_size, model_negative=None, expected_step_count=0):
        if tile_sample:
            return self.tiled_sample(model, noise_seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, start_at_step, end_at_step, var_seed, var_seed_strength, sigma_max, sigma_min, rho, add_noise, return_with_leftover_noise, previews, tile_size, model_negative=model_negative, expected_step_count=expected_step_count)
        else:
            return self.sample(model, noise_seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, start_at_step, end_at_step, var_seed, var_seed_strength, sigma_max, sigma_min, rho, add_noise, return_with_leftover_noise, previews, model_negative=model_negative, expected_step_count=expected_step_count)


NODE_CLASS_MAPPINGS = {
    "SwarmKSampler": SwarmKSampler,
}
