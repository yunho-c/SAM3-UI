from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "facebook/sam3.1"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
CANVAS_W = 960
CANVAS_H = 680
MIN_PROMPT_BOX_PIXELS = 4


@dataclass
class MaskInstance:
    instance_id: int
    label: str
    score: float
    mask: Any
    box: list[float] | None
    color: tuple[int, int, int]
    selected: bool = True


@dataclass
class AppState:
    model_id: str
    requested_device: str
    device_label: str = "not loaded"
    processor: Any = None
    model: Any = None
    torch: Any = None
    np: Any = None
    Image: Any = None
    ImageFilter: Any = None
    dpg: Any = None
    image_path: Path | None = None
    image: Any = None
    image_np: Any = None
    image_w: int = 0
    image_h: int = 0
    masks: list[MaskInstance] = field(default_factory=list)
    next_instance_id: int = 1
    pending_new_mask: bool = False
    query: str = ""
    last_prompt_boxes: list[list[int]] = field(default_factory=list)
    fit_scale: float = 1.0
    fit_x: int = 0
    fit_y: int = 0
    fit_w: int = CANVAS_W
    fit_h: int = CANVAS_H
    overlay_opacity: float = 0.45
    show_mask_overlay: bool = True
    edge_feather: float = 0.0
    threshold: float = 0.5
    mask_threshold: float = 0.5
    drag_start_xy: tuple[int, int] | None = None
    drag_current_xy: tuple[int, int] | None = None


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DearPyGUI SAM3.1 segmentation UI")
    parser.add_argument(
        "--model",
        default=os.environ.get("SAM3_MODEL", DEFAULT_MODEL),
        help=f"Hugging Face model id or local model directory. Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Inference device. Default: auto",
    )
    parser.add_argument(
        "--state",
        help="Optional saved state manifest JSON to load after the UI starts.",
    )
    return parser.parse_args()


def lazy_import_runtime(state: AppState) -> None:
    try:
        import dearpygui.dearpygui as dpg
    except ImportError:
        fail("Missing dependency: dearpygui. Install it with `python3 -m pip install dearpygui`.")

    try:
        import numpy as np
        import torch
        from PIL import Image, ImageFilter
    except ImportError as exc:
        fail(f"Missing dependency: {exc.name}. Install Pillow, numpy, and torch.")

    state.dpg = dpg
    state.np = np
    state.torch = torch
    state.Image = Image
    state.ImageFilter = ImageFilter


def select_device(torch: Any, requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        fail("CUDA was requested, but torch.cuda.is_available() is false.")
    if requested == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if not mps_backend or not torch.backends.mps.is_available():
            fail("MPS was requested, but torch.backends.mps.is_available() is false.")
    return requested


def load_backend(state: AppState) -> None:
    try:
        from transformers import Sam3Model, Sam3Processor
    except ImportError:
        fail(
            "This Transformers install does not expose Sam3Model/Sam3Processor. "
            "Install a SAM3-capable Transformers build, for example from the current "
            "Transformers main branch, then rerun this script."
        )

    device = select_device(state.torch, state.requested_device)
    state.device_label = device

    try:
        processor = Sam3Processor.from_pretrained(state.model_id)
    except Exception as exc:
        fail(format_hf_load_error(state.model_id, exc))

    try:
        if device == "cuda":
            model = Sam3Model.from_pretrained(state.model_id, device_map="auto")
        else:
            model = Sam3Model.from_pretrained(state.model_id)
            model.to(state.torch.device(device))
    except TypeError:
        try:
            model = Sam3Model.from_pretrained(state.model_id)
            model.to(state.torch.device(device))
        except Exception as exc:
            fail(format_hf_load_error(state.model_id, exc))
    except Exception as exc:
        fail(format_hf_load_error(state.model_id, exc))

    model.eval()
    state.processor = processor
    state.model = model
    state.device_label = str(getattr(model, "device", device))


def format_hf_load_error(model_id: str, exc: Exception) -> str:
    text = str(exc)
    if "gated repo" in text.lower() or "401" in text or "unauthorized" in text.lower():
        return (
            f"Cannot load `{model_id}` because it is a gated Hugging Face repo and this "
            "process is not authenticated or does not have accepted model access. "
            "Accept access on the Hugging Face model page, then run `hf auth login`.\n\n"
            f"Original error: {exc}"
        )

    if "pytorch_model.bin" in text or "model.safetensors" in text or "does not appear" in text:
        return (
            f"`{model_id}` is reachable, but it does not expose standard Transformers "
            "model weights at the location `Sam3Model.from_pretrained(...)` expects. "
            "Use a Hugging Face SAM3 repo that includes Transformers-compatible weights, "
            "or pass one with `--model`.\n\n"
            f"Original error: {exc}"
        )

    return f"Could not load SAM3 model `{model_id}`.\n\nOriginal error: {exc}"


def tensor_to_numpy(value: Any, np: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if hasattr(value, "item"):
            return float(value.item())
        return float(value)
    except Exception:
        return default


def color_for_id(instance_id: int) -> tuple[int, int, int]:
    # Hash ids into stable, saturated colors with good visual separation.
    hue = (instance_id * 0.61803398875) % 1.0
    c = 0.88
    x = c * (1 - abs((hue * 6) % 2 - 1))
    m = 0.08
    if hue < 1 / 6:
        rgb = (c, x, 0)
    elif hue < 2 / 6:
        rgb = (x, c, 0)
    elif hue < 3 / 6:
        rgb = (0, c, x)
    elif hue < 4 / 6:
        rgb = (0, x, c)
    elif hue < 5 / 6:
        rgb = (x, 0, c)
    else:
        rgb = (c, 0, x)
    return tuple(int((channel + m) * 255) for channel in rgb)


def texture_data_from_rgba(np: Any, rgba: Any) -> list[float]:
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    return arr.reshape(-1).tolist()


def fit_rect(image_w: int, image_h: int) -> tuple[int, int, int, int, float]:
    if image_w <= 0 or image_h <= 0:
        return 0, 0, CANVAS_W, CANVAS_H, 1.0
    scale = min(CANVAS_W / image_w, CANVAS_H / image_h)
    fit_w = max(1, int(round(image_w * scale)))
    fit_h = max(1, int(round(image_h * scale)))
    fit_x = (CANVAS_W - fit_w) // 2
    fit_y = (CANVAS_H - fit_h) // 2
    return fit_x, fit_y, fit_w, fit_h, scale


def bilinear_resample(state: AppState) -> Any:
    return getattr(getattr(state.Image, "Resampling", state.Image), "BILINEAR")


def mask_alpha(
    state: AppState,
    mask: Any,
    size: tuple[int, int] | None = None,
    opacity: float = 1.0,
) -> Any:
    np = state.np
    mask_img = state.Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, mode="L")
    radius = max(0.0, float(state.edge_feather))
    if radius > 0:
        mask_img = mask_img.filter(state.ImageFilter.GaussianBlur(radius=radius))
    if size is not None and mask_img.size != size:
        mask_img = mask_img.resize(size, resample=bilinear_resample(state))
    alpha = np.asarray(mask_img, dtype=np.float32) * max(0.0, min(1.0, opacity))
    return np.clip(alpha, 0, 255).astype(np.uint8)


def visible_mask_alpha(state: AppState, size: tuple[int, int]) -> Any | None:
    if not state.masks:
        return None
    visible_union = state.np.zeros((state.image_h, state.image_w), dtype=bool)
    for inst in state.masks:
        if inst.selected:
            visible_union |= state.np.asarray(inst.mask, dtype=bool)
    return mask_alpha(state, visible_union, size=size)


def render_preview_canvas(state: AppState, transparent_background: bool = False) -> Any:
    np = state.np
    if state.image is None:
        blank = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
        if not transparent_background:
            blank[..., 3] = 255
        return blank

    fit_x, fit_y, fit_w, fit_h, scale = fit_rect(state.image_w, state.image_h)
    state.fit_x = fit_x
    state.fit_y = fit_y
    state.fit_w = fit_w
    state.fit_h = fit_h
    state.fit_scale = scale

    base = state.image.resize((fit_w, fit_h))
    canvas = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    if not transparent_background:
        canvas[..., :3] = 28
        canvas[..., 3] = 255
    rgb = np.asarray(base.convert("RGB"), dtype=np.uint8)
    image_alpha = np.full((fit_h, fit_w), 255, dtype=np.uint8)
    if state.masks:
        visible_alpha = visible_mask_alpha(state, size=(fit_w, fit_h))
        if visible_alpha is None:
            visible_alpha = np.zeros((fit_h, fit_w), dtype=np.uint8)
        rgb = (
            rgb.astype(np.float32) * (visible_alpha[..., None].astype(np.float32) / 255.0)
        ).astype(np.uint8)
        image_alpha = visible_alpha
    canvas[fit_y : fit_y + fit_h, fit_x : fit_x + fit_w, :3] = rgb
    if transparent_background:
        canvas[fit_y : fit_y + fit_h, fit_x : fit_x + fit_w, 3] = image_alpha
    else:
        canvas[fit_y : fit_y + fit_h, fit_x : fit_x + fit_w, 3] = 255

    if state.masks and state.show_mask_overlay:
        selected_overlay = np.zeros((fit_h, fit_w, 4), dtype=np.uint8)
        for inst in state.masks:
            if not inst.selected:
                continue
            mask = np.asarray(inst.mask, dtype=bool)
            alpha = mask_alpha(
                state,
                mask,
                size=(fit_w, fit_h),
                opacity=max(0.0, min(1.0, state.overlay_opacity)),
            )
            active = alpha > 0
            selected_overlay[active, :3] = inst.color
            selected_overlay[active, 3] = alpha[active]

        overlay = selected_overlay
        alpha_f = overlay[..., 3:4].astype(np.float32) / 255.0
        dst = canvas[fit_y : fit_y + fit_h, fit_x : fit_x + fit_w, :3].astype(np.float32)
        src = overlay[..., :3].astype(np.float32)
        canvas[fit_y : fit_y + fit_h, fit_x : fit_x + fit_w, :3] = (
            src * alpha_f + dst * (1.0 - alpha_f)
        ).astype(np.uint8)

    return canvas


def refresh_texture(state: AppState) -> None:
    canvas = render_preview_canvas(state)
    state.dpg.set_value("image_texture", texture_data_from_rgba(state.np, canvas))


def set_status(state: AppState, message: str) -> None:
    if state.dpg.does_item_exist("status_text"):
        state.dpg.set_value("status_text", message)


def update_mask_table(state: AppState) -> None:
    dpg = state.dpg
    if not dpg.does_item_exist("mask_rows"):
        return
    dpg.delete_item("mask_rows", children_only=True)
    with dpg.group(horizontal=True, parent="mask_rows"):
        dpg.add_text("ID", bullet=True)
        dpg.add_text("Label")
        dpg.add_text("Score")
        dpg.add_text("Vis")
        dpg.add_text("Del")
    for inst in state.masks:
        with dpg.group(horizontal=True, parent="mask_rows"):
            dpg.add_text(str(inst.instance_id))
            dpg.add_text(inst.label)
            dpg.add_text(f"{inst.score:.3f}")
            dpg.add_button(
                label="Eye" if inst.selected else "Hide",
                width=42,
                user_data=inst.instance_id,
                callback=lambda sender, app_data, user_data: toggle_mask_visibility(
                    state, user_data
                ),
            )
            dpg.add_button(
                label="Del",
                width=34,
                user_data=inst.instance_id,
                callback=lambda sender, app_data, user_data: delete_mask(state, user_data),
            )


def toggle_mask_visibility(state: AppState, instance_id: int) -> None:
    for inst in state.masks:
        if inst.instance_id == instance_id:
            inst.selected = not inst.selected
            break
    update_mask_table(state)
    refresh_texture(state)


def delete_mask(state: AppState, instance_id: int) -> None:
    state.masks = [inst for inst in state.masks if inst.instance_id != instance_id]
    update_mask_table(state)
    refresh_texture(state)
    set_status(state, f"Deleted mask {instance_id}.")


def begin_new_mask(state: AppState) -> None:
    if state.image is None:
        set_status(state, "Open an image before creating a new mask.")
        return
    state.pending_new_mask = True
    set_status(state, "New mask mode: enter a query or drag a prompt box.")


def result_to_instances(state: AppState, result: dict[str, Any], label: str) -> list[MaskInstance]:
    np = state.np
    masks = result.get("masks", [])
    scores = result.get("scores", result.get("iou_scores", []))
    boxes = result.get("boxes", result.get("input_boxes", []))
    labels = result.get("labels", [])

    instances: list[MaskInstance] = []
    for idx, raw_mask in enumerate(masks):
        mask_arr = tensor_to_numpy(raw_mask, np)
        if mask_arr.ndim > 2:
            mask_arr = np.squeeze(mask_arr)
        mask_bool = mask_arr > 0
        if mask_bool.shape != (state.image_h, state.image_w):
            mask_img = state.Image.fromarray(mask_bool.astype(np.uint8) * 255)
            mask_img = mask_img.resize((state.image_w, state.image_h))
            mask_bool = np.asarray(mask_img) > 127
        if not mask_bool.any():
            continue

        score = safe_float(scores[idx], 1.0) if idx < len(scores) else 1.0
        box = None
        if idx < len(boxes):
            box_arr = tensor_to_numpy(boxes[idx], np).reshape(-1)
            if box_arr.size >= 4:
                box = [safe_float(v) for v in box_arr[:4]]
        out_label = label
        if idx < len(labels):
            candidate = labels[idx]
            if isinstance(candidate, str):
                out_label = candidate
        instance_id = state.next_instance_id
        state.next_instance_id += 1
        instances.append(
            MaskInstance(
                instance_id=instance_id,
                label=out_label or "object",
                score=score,
                mask=mask_bool,
                box=box,
                color=color_for_id(instance_id),
            )
        )
    return instances


def run_segmentation(
    state: AppState,
    text: str | None,
    boxes: list[list[int]] | None = None,
    labels: list[int] | None = None,
    append: bool = False,
) -> bool:
    if state.image is None:
        set_status(state, "Open an image first.")
        return False
    if state.model is None or state.processor is None:
        set_status(state, "Model is not loaded.")
        return False

    set_status(state, "Running segmentation...")

    processor_kwargs: dict[str, Any] = {
        "images": state.image,
        "return_tensors": "pt",
    }
    if text:
        processor_kwargs["text"] = text
    if boxes:
        processor_kwargs["input_boxes"] = [boxes]
        processor_kwargs["input_boxes_labels"] = [labels or [1] * len(boxes)]

    try:
        inputs = state.processor(**processor_kwargs)
        model_device = getattr(state.model, "device", state.device_label)
        if hasattr(inputs, "to"):
            inputs = inputs.to(model_device)
        with state.torch.no_grad():
            outputs = state.model(**inputs)
        target_sizes = inputs.get("original_sizes")
        if hasattr(target_sizes, "tolist"):
            target_sizes = target_sizes.tolist()
        if target_sizes is None:
            target_sizes = [[state.image_h, state.image_w]]
        results = state.processor.post_process_instance_segmentation(
            outputs,
            threshold=state.threshold,
            mask_threshold=state.mask_threshold,
            target_sizes=target_sizes,
        )
    except Exception as exc:
        set_status(state, f"Segmentation failed: {exc}")
        return False

    result = results[0] if isinstance(results, (list, tuple)) else results
    state.query = text or state.query
    if not append:
        state.next_instance_id = 1
    new_instances = result_to_instances(state, result, text or "box prompt")
    if append:
        state.masks.extend(new_instances)
    else:
        state.masks = new_instances
    update_mask_table(state)
    refresh_texture(state)
    state.pending_new_mask = False
    verb = "Added" if append else "Found"
    set_status(state, f"{verb} {len(new_instances)} mask(s).")
    return True


def run_query_from_ui(state: AppState) -> None:
    text = state.dpg.get_value("query_input").strip() or None
    append = state.pending_new_mask
    run_segmentation(state, text, append=append)


def load_image(state: AppState, path: str) -> None:
    image_path = Path(path)
    if not image_path.exists():
        set_status(state, f"File does not exist: {image_path}")
        return
    try:
        image = state.Image.open(image_path).convert("RGB")
    except Exception as exc:
        set_status(state, f"Could not open image: {exc}")
        return

    state.image_path = image_path
    state.image = image
    state.image_w, state.image_h = image.size
    state.image_np = state.np.asarray(image, dtype=state.np.uint8)
    state.masks = []
    state.next_instance_id = 1
    state.pending_new_mask = False
    state.query = ""
    state.last_prompt_boxes = []
    refresh_texture(state)
    update_mask_table(state)
    set_status(state, f"Loaded {image_path.name} ({state.image_w}x{state.image_h}).")


def resolve_manifest_path(manifest_path: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return manifest_path.parent / path


def load_saved_state(state: AppState, manifest_path_str: str) -> None:
    manifest_path = Path(manifest_path_str)
    if not manifest_path.exists():
        set_status(state, f"State manifest does not exist: {manifest_path}")
        return

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        set_status(state, f"Could not read state manifest: {exc}")
        return

    exports = data.get("exports", {})
    id_path = resolve_manifest_path(manifest_path, exports.get("id_png"))
    if id_path is None or not id_path.exists():
        set_status(state, f"Could not find ID mask PNG for {manifest_path.name}.")
        return

    source_path = resolve_manifest_path(manifest_path, data.get("source_image"))
    if source_path is None or not source_path.exists():
        set_status(state, f"Could not find source image from {manifest_path.name}.")
        return

    try:
        image = state.Image.open(source_path).convert("RGB")
        ids = state.np.asarray(state.Image.open(id_path))
    except Exception as exc:
        set_status(state, f"Could not load saved state images: {exc}")
        return

    image_w, image_h = image.size
    if ids.shape[:2] != (image_h, image_w):
        set_status(
            state,
            f"State size mismatch: ID mask is {ids.shape[1]}x{ids.shape[0]}, "
            f"source image is {image_w}x{image_h}.",
        )
        return

    restored_masks: list[MaskInstance] = []
    missing_ids: list[int] = []
    max_id = 0
    for raw_inst in data.get("instances", []):
        try:
            instance_id = int(raw_inst.get("id"))
        except Exception:
            continue
        max_id = max(max_id, instance_id)
        mask = ids == instance_id
        if not mask.any():
            missing_ids.append(instance_id)
            continue

        raw_color = raw_inst.get("color_rgb")
        if isinstance(raw_color, list) and len(raw_color) >= 3:
            color = tuple(int(max(0, min(255, c))) for c in raw_color[:3])
        else:
            color = color_for_id(instance_id)

        restored_masks.append(
            MaskInstance(
                instance_id=instance_id,
                label=str(raw_inst.get("label") or "object"),
                score=safe_float(raw_inst.get("score"), 1.0),
                mask=mask,
                box=raw_inst.get("box_xyxy"),
                color=color,
                selected=bool(raw_inst.get("visible", raw_inst.get("selected", True))),
            )
        )

    state.image_path = source_path
    state.image = image
    state.image_w, state.image_h = image.size
    state.image_np = state.np.asarray(image, dtype=state.np.uint8)
    state.masks = restored_masks
    state.next_instance_id = max(max_id + 1, 1)
    state.pending_new_mask = False
    state.query = str(data.get("query") or "")
    state.last_prompt_boxes = data.get("prompt_boxes_xyxy") or []
    state.edge_feather = safe_float(data.get("preview_feather_px"), state.edge_feather)
    state.show_mask_overlay = bool(data.get("show_mask_overlay", state.show_mask_overlay))
    if state.dpg.does_item_exist("query_input"):
        state.dpg.set_value("query_input", state.query)
    if state.dpg.does_item_exist("feather_slider"):
        state.dpg.set_value("feather_slider", state.edge_feather)
    if state.dpg.does_item_exist("show_overlay_checkbox"):
        state.dpg.set_value("show_overlay_checkbox", state.show_mask_overlay)
    update_mask_table(state)
    refresh_texture(state)

    message = f"Loaded {len(restored_masks)} mask(s) from {manifest_path.name}."
    if missing_ids:
        missing = ", ".join(str(i) for i in missing_ids[:5])
        message += f" Missing ID pixels for: {missing}."
    set_status(state, message)


def mouse_canvas_xy(state: AppState) -> tuple[float, float]:
    dpg = state.dpg
    mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
    item_x, item_y = dpg.get_item_rect_min("image_view")
    return mouse_x - item_x, mouse_y - item_y


def canvas_to_image_xy(state: AppState, clamp: bool = False) -> tuple[int, int] | None:
    if state.image is None:
        return None
    canvas_x, canvas_y = mouse_canvas_xy(state)
    if not (
        state.fit_x <= canvas_x < state.fit_x + state.fit_w
        and state.fit_y <= canvas_y < state.fit_y + state.fit_h
    ):
        if not clamp:
            return None
        canvas_x = max(state.fit_x, min(state.fit_x + state.fit_w - 1, canvas_x))
        canvas_y = max(state.fit_y, min(state.fit_y + state.fit_h - 1, canvas_y))
    image_x = int((canvas_x - state.fit_x) / state.fit_scale)
    image_y = int((canvas_y - state.fit_y) / state.fit_scale)
    image_x = max(0, min(state.image_w - 1, image_x))
    image_y = max(0, min(state.image_h - 1, image_y))
    return image_x, image_y


def select_mask_at(state: AppState, image_x: int, image_y: int) -> None:
    matches = [inst for inst in state.masks if bool(inst.mask[image_y, image_x])]
    if not matches:
        set_status(state, f"No mask at ({image_x}, {image_y}).")
        return
    winner = max(matches, key=lambda inst: inst.score)
    for inst in state.masks:
        inst.selected = inst.instance_id == winner.instance_id
    update_mask_table(state)
    refresh_texture(state)
    set_status(state, f"Selected mask {winner.instance_id} at ({image_x}, {image_y}).")


def box_from_points(start_xy: tuple[int, int], end_xy: tuple[int, int]) -> list[int]:
    x0 = min(start_xy[0], end_xy[0])
    y0 = min(start_xy[1], end_xy[1])
    x1 = max(start_xy[0], end_xy[0])
    y1 = max(start_xy[1], end_xy[1])
    return [x0, y0, x1, y1]


def on_canvas_click(state: AppState) -> None:
    xy = canvas_to_image_xy(state)
    if xy is None:
        return
    mode = state.dpg.get_value("click_mode")
    image_x, image_y = xy
    if mode == "Prompt Box":
        return
    else:
        select_mask_at(state, image_x, image_y)


def image_xy_to_canvas_xy(state: AppState, image_xy: tuple[int, int]) -> tuple[float, float]:
    return (
        state.fit_x + image_xy[0] * state.fit_scale,
        state.fit_y + image_xy[1] * state.fit_scale,
    )


def update_prompt_box_preview(state: AppState) -> None:
    dpg = state.dpg
    if not dpg.does_item_exist("image_view"):
        return
    if dpg.does_item_exist("prompt_box_preview"):
        dpg.delete_item("prompt_box_preview")
    if not state.drag_start_xy or not state.drag_current_xy:
        return

    x0, y0, x1, y1 = box_from_points(state.drag_start_xy, state.drag_current_xy)
    pmin = image_xy_to_canvas_xy(state, (x0, y0))
    pmax = image_xy_to_canvas_xy(state, (x1, y1))
    dpg.draw_rectangle(
        pmin,
        pmax,
        color=(255, 230, 64, 255),
        fill=(255, 230, 64, 45),
        thickness=2,
        parent="image_view",
        tag="prompt_box_preview",
    )


def clear_prompt_box_preview(state: AppState) -> None:
    state.drag_start_xy = None
    state.drag_current_xy = None
    if state.dpg.does_item_exist("prompt_box_preview"):
        state.dpg.delete_item("prompt_box_preview")


def on_mouse_down(state: AppState, app_data: Any) -> None:
    if state.image is None or state.dpg.get_value("click_mode") != "Prompt Box":
        return
    if state.drag_start_xy is not None:
        return
    button = app_data[0] if isinstance(app_data, (list, tuple)) else app_data
    if button != state.dpg.mvMouseButton_Left:
        return
    xy = canvas_to_image_xy(state)
    if xy is None:
        return
    state.drag_start_xy = xy
    state.drag_current_xy = xy
    update_prompt_box_preview(state)
    set_status(state, f"Prompt box start: ({xy[0]}, {xy[1]}).")


def on_mouse_drag(state: AppState, app_data: Any) -> None:
    if state.drag_start_xy is None or state.dpg.get_value("click_mode") != "Prompt Box":
        return
    xy = canvas_to_image_xy(state, clamp=True)
    if xy is None:
        return
    state.drag_current_xy = xy
    update_prompt_box_preview(state)


def on_mouse_release(state: AppState, app_data: Any) -> None:
    if state.drag_start_xy is None or state.dpg.get_value("click_mode") != "Prompt Box":
        return
    button = app_data if not isinstance(app_data, (list, tuple)) else app_data[0]
    if button != state.dpg.mvMouseButton_Left:
        return
    end_xy = canvas_to_image_xy(state, clamp=True)
    if end_xy is None:
        clear_prompt_box_preview(state)
        return

    box = box_from_points(state.drag_start_xy, end_xy)
    clear_prompt_box_preview(state)
    if box[2] - box[0] < MIN_PROMPT_BOX_PIXELS or box[3] - box[1] < MIN_PROMPT_BOX_PIXELS:
        set_status(state, "Prompt box is too small; drag a larger box.")
        return

    state.last_prompt_boxes = [box]
    text = state.dpg.get_value("query_input").strip() or None
    set_status(state, f"Running prompt box [{box[0]}, {box[1]}, {box[2]}, {box[3]}]...")
    run_segmentation(state, text=text, boxes=[box], labels=[1], append=state.pending_new_mask)


def combined_id_mask(state: AppState, visible_only: bool = True) -> Any:
    np = state.np
    ids = np.zeros((state.image_h, state.image_w), dtype=np.uint32)
    for inst in state.masks:
        if inst.selected or not visible_only:
            ids[np.asarray(inst.mask, dtype=bool)] = inst.instance_id
    return ids


def manifest(state: AppState, stem: str) -> dict[str, Any]:
    return {
        "source_image": str(state.image_path) if state.image_path else None,
        "model": state.model_id,
        "device": state.device_label,
        "query": state.query,
        "image_size": {"width": state.image_w, "height": state.image_h},
        "prompt_boxes_xyxy": state.last_prompt_boxes,
        "preview_feather_px": state.edge_feather,
        "show_mask_overlay": state.show_mask_overlay,
        "exports": {
            "id_png": f"{stem}_ids.png",
            "preview_png": f"{stem}_preview.png",
            "metadata_json": f"{stem}_manifest.json",
            "cryptomatte_exr": f"{stem}_crypto.exr",
        },
        "instances": [
            {
                "id": inst.instance_id,
                "label": inst.label,
                "score": inst.score,
                "selected": inst.selected,
                "visible": inst.selected,
                "color_rgb": list(inst.color),
                "box_xyxy": inst.box,
            }
            for inst in state.masks
        ],
    }


def color_preview_mask(state: AppState) -> Any:
    np = state.np
    preview = np.zeros((state.image_h, state.image_w, 4), dtype=np.uint8)
    for inst in state.masks:
        if inst.selected:
            mask = np.asarray(inst.mask, dtype=bool)
            alpha = mask_alpha(state, mask)
            active = alpha > 0
            preview[active, :3] = inst.color
            preview[active, 3] = alpha[active]
    return preview


def export_png_and_json(state: AppState, base_path: Path) -> tuple[Path, Path, Path]:
    ids = combined_id_mask(state, visible_only=False)
    png_path = base_path.with_name(f"{base_path.stem}_ids.png")
    preview_path = base_path.with_name(f"{base_path.stem}_preview.png")
    json_path = base_path.with_name(f"{base_path.stem}_manifest.json")

    max_id = int(ids.max()) if ids.size else 0
    if max_id <= 65535:
        png_arr = ids.astype(state.np.uint16)
        img = state.Image.fromarray(png_arr, mode="I;16")
    else:
        png_arr = ids.astype(state.np.int32)
        img = state.Image.fromarray(png_arr, mode="I")
    img.save(png_path)
    state.Image.fromarray(color_preview_mask(state), mode="RGBA").save(preview_path)
    json_path.write_text(json.dumps(manifest(state, base_path.stem), indent=2), encoding="utf-8")
    return png_path, preview_path, json_path


def cryptomatte_hash(name: str) -> float:
    hashed = murmurhash3_32(name.encode("utf-8"))
    exp = hashed >> 23 & 0xFF
    if exp == 0 or exp == 255:
        hashed ^= 1 << 23
    return stateful_uint32_to_float(hashed)


def murmurhash3_32(data: bytes, seed: int = 0) -> int:
    c1 = 0xCC9E2D51
    c2 = 0x1B873593
    h1 = seed & 0xFFFFFFFF
    rounded_end = len(data) & 0xFFFFFFFC

    for i in range(0, rounded_end, 4):
        k1 = (
            data[i]
            | (data[i + 1] << 8)
            | (data[i + 2] << 16)
            | (data[i + 3] << 24)
        )
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xFFFFFFFF
        h1 = (h1 * 5 + 0xE6546B64) & 0xFFFFFFFF

    k1 = 0
    tail = data[rounded_end:]
    if len(tail) == 3:
        k1 ^= tail[2] << 16
    if len(tail) >= 2:
        k1 ^= tail[1] << 8
    if len(tail) >= 1:
        k1 ^= tail[0]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1

    h1 ^= len(data)
    h1 ^= h1 >> 16
    h1 = (h1 * 0x85EBCA6B) & 0xFFFFFFFF
    h1 ^= h1 >> 13
    h1 = (h1 * 0xC2B2AE35) & 0xFFFFFFFF
    h1 ^= h1 >> 16
    return h1 & 0xFFFFFFFF


def stateful_uint32_to_float(value: int) -> float:
    import struct

    return struct.unpack("!f", struct.pack("!I", value & 0xFFFFFFFF))[0]


def export_exr(state: AppState, base_path: Path) -> Path | None:
    try:
        import Imath  # type: ignore
        import OpenEXR  # type: ignore
    except ImportError:
        return None

    np = state.np
    exr_path = base_path.with_name(f"{base_path.stem}_crypto.exr")
    ids = combined_id_mask(state, visible_only=True)
    crypto_r = np.zeros((state.image_h, state.image_w), dtype=np.float32)
    crypto_g = np.zeros((state.image_h, state.image_w), dtype=np.float32)
    crypto_b = np.zeros((state.image_h, state.image_w), dtype=np.float32)
    crypto_a = np.zeros((state.image_h, state.image_w), dtype=np.float32)

    name_manifest: dict[str, str] = {}
    for inst in state.masks:
        if not inst.selected:
            continue
        name = f"{inst.label}_{inst.instance_id}"
        crypto_id = cryptomatte_hash(name)
        mask = ids == inst.instance_id
        crypto_r[mask] = crypto_id
        crypto_g[mask] = 1.0
        name_manifest[name] = f"{crypto_id:.9g}"

    header = OpenEXR.Header(state.image_w, state.image_h)
    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
    header["channels"] = {
        "CryptoObject00.R": Imath.Channel(pixel_type),
        "CryptoObject00.G": Imath.Channel(pixel_type),
        "CryptoObject00.B": Imath.Channel(pixel_type),
        "CryptoObject00.A": Imath.Channel(pixel_type),
    }
    header["cryptomatte/crypto_object/name"] = "CryptoObject"
    header["cryptomatte/crypto_object/hash"] = "MurmurHash3_32"
    header["cryptomatte/crypto_object/conversion"] = "uint32_to_float32"
    header["cryptomatte/crypto_object/manifest"] = json.dumps(name_manifest)

    out = OpenEXR.OutputFile(str(exr_path), header)
    try:
        out.writePixels(
            {
                "CryptoObject00.R": crypto_r.tobytes(),
                "CryptoObject00.G": crypto_g.tobytes(),
                "CryptoObject00.B": crypto_b.tobytes(),
                "CryptoObject00.A": crypto_a.tobytes(),
            }
        )
    finally:
        out.close()
    return exr_path


def export_all(state: AppState, path: str) -> None:
    if state.image is None:
        set_status(state, "Open an image before exporting.")
        return
    if not state.masks:
        set_status(state, "No masks to export.")
        return

    base_path = Path(path)
    if base_path.suffix:
        base_path = base_path.with_suffix("")
    try:
        png_path, preview_path, json_path = export_png_and_json(state, base_path)
        exr_path = export_exr(state, base_path)
    except Exception as exc:
        set_status(state, f"Export failed: {exc}")
        return

    if exr_path:
        set_status(
            state,
            f"Saved {png_path.name}, {preview_path.name}, {json_path.name}, and {exr_path.name}.",
        )
    else:
        set_status(
            state,
            f"Saved {png_path.name}, {preview_path.name}, and {json_path.name}. "
            "Install OpenEXR/Imath for EXR.",
        )


def export_current_preview(state: AppState, path: str) -> None:
    if state.image is None:
        set_status(state, "Open an image before exporting the preview.")
        return
    output_path = Path(path)
    if output_path.suffix.lower() != ".png":
        output_path = output_path.with_suffix(".png")
    try:
        canvas = render_preview_canvas(state, transparent_background=True)
        state.Image.fromarray(canvas, mode="RGBA").save(output_path)
    except Exception as exc:
        set_status(state, f"Preview export failed: {exc}")
        return
    set_status(state, f"Saved preview {output_path.name}.")


def build_ui(state: AppState, initial_state_path: str | None = None) -> None:
    dpg = state.dpg
    dpg.create_context()

    blank = state.np.zeros((CANVAS_H, CANVAS_W, 4), dtype=state.np.uint8)
    blank[..., :3] = 28
    blank[..., 3] = 255
    with dpg.texture_registry():
        dpg.add_dynamic_texture(
            CANVAS_W,
            CANVAS_H,
            texture_data_from_rgba(state.np, blank),
            tag="image_texture",
        )

    def file_open_callback(sender: Any, app_data: dict[str, Any]) -> None:
        path = app_data.get("file_path_name")
        if path:
            load_image(state, path)

    def state_open_callback(sender: Any, app_data: dict[str, Any]) -> None:
        path = app_data.get("file_path_name")
        if path:
            load_saved_state(state, path)

    def save_callback(sender: Any, app_data: dict[str, Any]) -> None:
        path = app_data.get("file_path_name")
        if path:
            export_all(state, path)

    def save_preview_callback(sender: Any, app_data: dict[str, Any]) -> None:
        path = app_data.get("file_path_name")
        if path:
            export_current_preview(state, path)

    with dpg.file_dialog(
        directory_selector=False,
        show=False,
        callback=file_open_callback,
        width=700,
        height=420,
        tag="open_dialog",
    ):
        for ext in IMAGE_EXTENSIONS:
            dpg.add_file_extension(ext)
        dpg.add_file_extension("")

    with dpg.file_dialog(
        directory_selector=False,
        show=False,
        callback=state_open_callback,
        width=700,
        height=420,
        tag="state_open_dialog",
    ):
        dpg.add_file_extension(".json")
        dpg.add_file_extension("")

    with dpg.file_dialog(
        directory_selector=False,
        show=False,
        callback=save_callback,
        width=700,
        height=420,
        tag="save_dialog",
    ):
        dpg.add_file_extension(".png")
        dpg.add_file_extension("")

    with dpg.file_dialog(
        directory_selector=False,
        show=False,
        callback=save_preview_callback,
        width=700,
        height=420,
        tag="preview_save_dialog",
    ):
        dpg.add_file_extension(".png")
        dpg.add_file_extension("")

    with dpg.window(label="SAM3.1 Segmentation", tag="main_window", width=1280, height=820):
        with dpg.group(horizontal=True):
            with dpg.child_window(width=280, height=-1):
                dpg.add_text("Controls")
                dpg.add_button(
                    label="Open Image",
                    width=-1,
                    callback=lambda sender=None, app_data=None, user_data=None: dpg.show_item(
                        "open_dialog"
                    ),
                )
                dpg.add_button(
                    label="Load State",
                    width=-1,
                    callback=lambda sender=None, app_data=None, user_data=None: dpg.show_item(
                        "state_open_dialog"
                    ),
                )
                dpg.add_spacer(height=8)
                dpg.add_input_text(
                    label="Query",
                    tag="query_input",
                    hint="yellow school bus",
                    width=-1,
                    on_enter=True,
                    callback=lambda sender=None, app_data=None, user_data=None: run_query_from_ui(
                        state
                    ),
                )
                dpg.add_button(
                    label="Run Query",
                    width=-1,
                    callback=lambda sender=None, app_data=None, user_data=None: run_query_from_ui(
                        state
                    ),
                )
                dpg.add_button(
                    label="+ New Mask",
                    width=-1,
                    callback=lambda sender=None, app_data=None, user_data=None: begin_new_mask(
                        state
                    ),
                )
                dpg.add_combo(
                    ("Select Mask", "Prompt Box"),
                    default_value="Select Mask",
                    label="Click Mode",
                    tag="click_mode",
                    width=-1,
                )
                dpg.add_slider_float(
                    label="Score",
                    tag="threshold_slider",
                    default_value=state.threshold,
                    min_value=0.0,
                    max_value=1.0,
                    callback=lambda sender, app_data: setattr(state, "threshold", float(app_data)),
                )
                dpg.add_slider_float(
                    label="Mask",
                    tag="mask_threshold_slider",
                    default_value=state.mask_threshold,
                    min_value=0.0,
                    max_value=1.0,
                    callback=lambda sender, app_data: setattr(
                        state, "mask_threshold", float(app_data)
                    ),
                )
                dpg.add_slider_float(
                    label="Opacity",
                    tag="opacity_slider",
                    default_value=state.overlay_opacity,
                    min_value=0.0,
                    max_value=1.0,
                    callback=lambda sender, app_data: (
                        setattr(state, "overlay_opacity", float(app_data)),
                        refresh_texture(state),
                    ),
                )
                dpg.add_checkbox(
                    label="Show Mask Color",
                    tag="show_overlay_checkbox",
                    default_value=state.show_mask_overlay,
                    callback=lambda sender, app_data: (
                        setattr(state, "show_mask_overlay", bool(app_data)),
                        refresh_texture(state),
                    ),
                )
                dpg.add_slider_float(
                    label="Feather",
                    tag="feather_slider",
                    default_value=state.edge_feather,
                    min_value=0.0,
                    max_value=64.0,
                    callback=lambda sender, app_data: (
                        setattr(state, "edge_feather", float(app_data)),
                        refresh_texture(state),
                    ),
                )
                dpg.add_button(
                    label="Export Masks",
                    width=-1,
                    callback=lambda sender=None, app_data=None, user_data=None: dpg.show_item(
                        "save_dialog"
                    ),
                )
                dpg.add_button(
                    label="Export Preview",
                    width=-1,
                    callback=lambda sender=None, app_data=None, user_data=None: dpg.show_item(
                        "preview_save_dialog"
                    ),
                )
                dpg.add_spacer(height=8)
                dpg.add_text(f"Model: {state.model_id}")
                dpg.add_text(f"Device: {state.device_label}")
                dpg.add_text("", tag="status_text", wrap=250)
                dpg.add_spacer(height=8)
                dpg.add_text("Masks")
                with dpg.child_window(tag="mask_rows", height=260, width=-1):
                    dpg.add_text("No masks yet.")

            with dpg.child_window(width=-1, height=-1):
                with dpg.drawlist(width=CANVAS_W, height=CANVAS_H, tag="image_view"):
                    dpg.draw_image("image_texture", [0, 0], [CANVAS_W, CANVAS_H])
                with dpg.item_handler_registry(tag="image_click_handler"):
                    dpg.add_item_clicked_handler(
                        callback=lambda sender=None, app_data=None, user_data=None: on_canvas_click(
                            state
                        )
                    )
                dpg.bind_item_handler_registry("image_view", "image_click_handler")

    with dpg.handler_registry(tag="mouse_drag_handlers"):
        dpg.add_mouse_down_handler(
            button=dpg.mvMouseButton_Left,
            callback=lambda sender=None, app_data=None, user_data=None: on_mouse_down(
                state, app_data
            ),
        )
        dpg.add_mouse_drag_handler(
            button=dpg.mvMouseButton_Left,
            callback=lambda sender=None, app_data=None, user_data=None: on_mouse_drag(
                state, app_data
            ),
        )
        dpg.add_mouse_release_handler(
            button=dpg.mvMouseButton_Left,
            callback=lambda sender=None, app_data=None, user_data=None: on_mouse_release(
                state, app_data
            ),
        )

    set_status(
        state,
        "Open an image, enter a query, or switch click mode to Prompt Box and drag a box.",
    )
    if initial_state_path:
        load_saved_state(state, initial_state_path)
    dpg.create_viewport(title="SAM3.1 Segmentation", width=1280, height=820)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_window", True)
    dpg.start_dearpygui()
    dpg.destroy_context()


def main() -> None:
    args = parse_args()
    state = AppState(model_id=args.model, requested_device=args.device)
    lazy_import_runtime(state)
    load_backend(state)
    build_ui(state, args.state)


if __name__ == "__main__":
    main()
