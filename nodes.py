"""Sino洗图插件：MOSS 语义洗图 / MOSS 人像洗图。

两个节点都通过视觉塔把参考图变成视觉 token（不写字幕、不用参考 latent）：
- SinoSemanticWashEncode：保留 pool / shuffle / seed，可抽稀或打乱布局。
- SinoPhotoSemanticWash：人像语义参考，支持 strength / extract / position 等控制。

两个节点共享同一套 vision_px 逻辑：
  0 = 不缩放，保留原图尺寸（大图可能更耗显存/时间）
  >0 = 长边上限，缩小到该上限并做 32 对齐（只缩不放）。
"""
import inspect
import math

import comfy.utils
import torch
import torch.nn.functional as F

FACTOR = 32
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"

STYLE_DIRECTIVE = (
    " Use the reference image only as a style guide: adopt its color palette,"
    " lighting, texture, tone and overall mood, but do not copy its subjects,"
    " people, objects, layout or composition. "
)
SUBJECT_DIRECTIVE = (
    " Use the reference image as a subject guide: depict the same subject and"
    " composition, while the text description controls the style, medium and"
    " look. "
)
BOTH_DIRECTIVE = (
    " Use the reference image as a combined guide: keep its subject, pose and"
    " composition, and also adopt its palette, lighting, texture and overall"
    " look. "
)

CROP_ORDERS = {
    2: (2, 0, 3, 1),
    4: (10, 3, 12, 5, 0, 15, 6, 9, 2, 13, 4, 11, 8, 1, 14, 7),
}


def _fit_vision_px(image, vision_px, snap=FACTOR):
    """Resize an IMAGE tensor so its long edge <= vision_px, aligned to snap.

    vision_px <= 0 leaves the image untouched. Larger-than-limit images are
    downscaled with area interpolation; small images are not upscaled.
    """
    vision_px = int(vision_px)
    if vision_px <= 0:
        return image
    b, h, w, c = image.shape
    long_edge = max(h, w)
    limit = max(snap, (vision_px // snap) * snap)
    if long_edge > limit:
        scale = limit / float(long_edge)
    else:
        scale = 1.0
    th = max(snap, int(round(h * scale / snap)) * snap)
    tw = max(snap, int(round(w * scale / snap)) * snap)
    if max(th, tw) > limit:
        if th >= tw:
            th = limit
            tw = max(snap, int(round(w * (th / h) / snap)) * snap)
        else:
            tw = limit
            th = max(snap, int(round(h * (tw / w) / snap)) * snap)
    if (th, tw) == (h, w):
        return image
    x = image.permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(th, tw), mode="area")
    return x.permute(0, 2, 3, 1)


def _rows_of(samples):
    """Vision rows produced for one image tensor (B,H,W,3)."""
    h, w = int(samples.shape[1]), int(samples.shape[2])
    rh = max(1, int(round(h / 32.0)))
    rw = max(1, int(round(w / 32.0)))
    return rh, rw, rh * rw


def _token_grid(h, w):
    rows = max(1, int(round(h / FACTOR)))
    cols = max(1, int(round(w / FACTOR)))
    return rows, cols


def _expand_crops(images, n):
    crops = []
    order = CROP_ORDERS.get(n) or tuple(range(n * n))
    for image in images:
        h, w = image.shape[1] // n, image.shape[2] // n
        grid = [image[:, r * h:(r + 1) * h, c * w:(c + 1) * w]
                for r in range(n) for c in range(n)]
        crops.extend(grid[i] for i in order)
    return crops


def _supports_keep_vision(clip):
    try:
        sig = inspect.signature(clip.tokenizer.tokenize_with_weights)
        return "keep_vision" in sig.parameters
    except (TypeError, ValueError, AttributeError):
        return False


def _has_image_token(tokens):
    for token_lists in tokens.values():
        if not isinstance(token_lists, list):
            continue
        for lst in token_lists:
            if not isinstance(lst, list):
                continue
            for tok in lst:
                if isinstance(tok, tuple) and tok and isinstance(tok[0], dict) \
                        and tok[0].get("type") == "image":
                    return True
    return False


def _encode_vision(clip, image, prompt, keep_vision):
    kwargs = {"keep_vision": True} if keep_vision else {}
    images = [image[i:i + 1] for i in range(image.shape[0])]
    tokens = clip.tokenize(prompt, images=images, **kwargs)
    if not _has_image_token(tokens):
        prefix = "".join("Picture {}: {}".format(i + 1, VISION_BLOCK)
                         for i in range(len(images)))
        tokens = clip.tokenize(prefix + prompt, images=images, **kwargs)
    return clip.encode_from_tokens_scheduled(tokens)


def _locate_image_span(clip, ref, prompt, keep_vision, cond):
    """Find the first index of the vision block in the encoded sequence."""
    seq = cond.shape[1]
    grey = torch.full_like(ref, 0.5)
    other = _encode_vision(clip, grey, prompt, keep_vision)
    if not other:
        return None
    b = other[0][0]
    if b.shape != cond.shape:
        return None
    diff = (b[0] - cond[0]).abs().mean(dim=-1)
    thr = max(1e-6, float(diff.max()) * 0.05)
    idx = (diff > thr).nonzero()
    if idx.numel() == 0:
        return None
    return int(idx[0, 0])


def _first_seq(tokens):
    for key in tokens:
        data = tokens[key]
        if isinstance(data, list) and data and isinstance(data[0], list):
            return data[0]
    return None


def _tokenize_new(clip, text, images_vl):
    return clip.tokenize(text, images=images_vl) if images_vl else clip.tokenize(text)


def _locate_new_span(clip, text, images_vl, cond, total):
    greys = [torch.full_like(img, 0.5) for img in images_vl]
    try:
        other = clip.encode_from_tokens_scheduled(_tokenize_new(clip, text, greys))
    except Exception as exc:  # noqa: BLE001
        print(f"[SinoPhotoSemanticWash] 灰图编码失败：{exc}")
        return None
    if not other:
        return None
    b = other[0][0]
    if b.shape != cond.shape:
        return None
    diff = (b[0] - cond[0]).abs().mean(dim=-1)
    thr = max(1e-6, float(diff.max()) * 0.05)
    idx = (diff > thr).nonzero()
    if idx.numel() == 0:
        return None
    start = int(idx[0, 0])
    if start + total > cond.shape[1]:
        return None
    return start


def _mix(cond, start, total, strength, extract):
    out = cond.clone()
    span = out[:, start:start + total]
    mu = span.mean(dim=1, keepdim=True)
    sigma = span.std(dim=1, keepdim=True) + 1e-6
    style_t = torch.cat([mu, mu + sigma, mu - sigma], dim=1)
    style_t = style_t[:, torch.arange(total, device=span.device) % 3]
    subject_t = (span - mu) / sigma
    if extract == "subject":
        target = subject_t
    elif extract == "style":
        target = style_t
    else:
        target = 0.5 * subject_t + 0.5 * style_t
    out[:, start:start + total] = strength * span + (1.0 - strength) * target
    return out


class SinoSemanticWashEncode:
    """moss洗图：保留语义 token，pool/shuffle 打破空间布局。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {
                    "tooltip": "接 MOSS / Qwen-Image 2.1 的文本编码器（含视觉塔）。参考图经视觉塔变成图像 token，不是先转写成文字描述。"}),
                "image": ("IMAGE", {
                    "tooltip": "参考图。vision_px=0 时保留原始尺寸；4K 以上大图可能更耗显存、耗时更长。"}),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "可选提示词：文字负责风格、细节方向；视觉 token 负责参考图中的主体与元素。"}),
                "vision_px": ("INT", {
                    "default": 1024, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "视觉塔输入的长边上限（上限，不是面积）。0 = 不缩放原图；>0 = 超过上限时缩小并做 32 对齐。默认 1024。处理 4K 以上原图时用 0 可能更慢、更吃显存。"}),
                "pool": ("INT", {
                    "default": 2, "min": 1, "max": 8, "step": 1,
                    "tooltip": "沿每个轴每隔 N 个视觉 token 保留 1 个。1 = 保留原始布局（更贴近姿势/构图）；2-3 = 只保留语义、构图更自由；数值越高越抽象。"}),
                "shuffle": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "打乱保留下来的 token 顺序（不减少 token 数量），破坏空间邻接关系，让模型不照搬原始 token 网格。想增加姿势/构图变化时开启。"}),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "shuffle 打乱用的随机种子；shuffle=False 时无影响。"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "IMAGE")
    RETURN_NAMES = ("conditioning", "reference_seen")
    FUNCTION = "encode"
    CATEGORY = "Sino洗图插件"
    DESCRIPTION = (
        "moss洗图：参考图 → 视觉语义 token（不写字幕、不用参考 latent）。"
        "通过 pool 抽稀和 shuffle 打乱，弱化布局照搬、保留主体语义。"
    )

    def encode(self, clip, image, prompt, vision_px, pool, shuffle, seed):
        ref = _fit_vision_px(image, int(vision_px))
        keep_vision = _supports_keep_vision(clip)
        cond_list = _encode_vision(clip, ref, prompt, keep_vision)
        pool = int(pool)
        if pool > 1 and cond_list:
            rows, cols = _token_grid(ref.shape[1], ref.shape[2])
            total = rows * cols
            ph, pw = rows // pool, cols // pool
            cond = cond_list[0][0]
            seq = cond.shape[1]
            if ph >= 1 and pw >= 1 and total <= seq:
                start = _locate_image_span(clip, ref, prompt, keep_vision, cond)
                if start is not None and start + total <= seq:
                    grid = cond[:, start:start + total].reshape(1, rows, cols, -1)
                    thinned = grid[:, :ph * pool:pool, :pw * pool:pool]
                    packed = thinned.reshape(1, ph * pw, -1).contiguous()
                    if shuffle:
                        gen = torch.Generator().manual_seed(int(seed) & 0xFFFFFFFF)
                        packed = packed[:, torch.randperm(ph * pw, generator=gen).to(packed.device), :]
                    extra = self._slice_extra(cond_list[0][1], start, total, ph * pw)
                    cond_list[0] = [
                        torch.cat([cond[:, :start], packed, cond[:, start + total:]], dim=1),
                        extra,
                    ]
                else:
                    print("[SinoSemanticWashEncode] 未定位到视觉段，保留原始 tokens")
        return (cond_list, ref)

    @staticmethod
    def _slice_extra(extra, start, total, new_total):
        mask = extra.get("attention_mask", None)
        if mask is None:
            return extra
        out = dict(extra)
        out["attention_mask"] = torch.cat(
            [mask[:, :start],
             torch.ones(1, new_total, dtype=mask.dtype, device=mask.device),
             mask[:, start + total:]], dim=1)
        return out


class SinoPhotoSemanticWash:
    """moss人像洗图：人像参考的 strength/extract/position 控制。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {
                    "tooltip": "接 MOSS / Qwen-Image 2.1 的文本编码器（含视觉塔），参考图经视觉塔变成视觉 token。"}),
                "prompt": ("STRING", {
                    "multiline": True, "dynamicPrompts": True,
                    "tooltip": "描述词。参考图的视觉 token 与文字一起编码：文字负责风格与细节，图负责主体与构图。"}),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "1.0 = 完整保留视觉 token（人像推荐）；调低会向均值/风格特征混合，画面更精致但仍尽量保留同一个人。"}),
                "vision_px": ("INT", {
                    "default": 1024, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "视觉塔输入的长边上限（上限，不是面积）。0 = 不缩放原图；>0 = 超过上限时缩小并做 32 对齐。默认 1024；4K 以上原图用 0 可能更慢、更吃显存。"}),
            },
            "optional": {
                "image": ("IMAGE", {
                    "tooltip": "参考图；不接就是纯文本编码。"}),
                "extract": (["subject", "style", "both"], {
                    "default": "subject",
                    "tooltip": "参考提取方向：subject = 保留人物与构图；style = 只取色调/光线/质地；both = 构图与风格都保留（低 strength 时各取一半）。"}),
                "position": (["before", "after"], {
                    "default": "before",
                    "tooltip": "视觉 token 放在提示词前（before）或后（after）；after 通常更少内容泄漏，但可能稍弱于 before。"}),
                "style_directive": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "是否在编码时插入“把参考图当主体/风格参考”的英文指令句。"}),
                "reference_processing": (["full", "2x2 crops", "4x4 tiles"], {
                    "default": "full",
                    "tooltip": "参考图切块方式：full 使用整图；2x2 crops / 4x4 tiles 会切块重排，通常会破坏构图，人像建议 full。"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "Sino洗图插件"
    DESCRIPTION = (
        "moss人像洗图：参考人像 → 视觉 token 条件，可控制强度、提取主体/风格、"
        "视觉 token 前后位置和参考图切块方式。"
    )

    def encode(self, clip, prompt, strength, vision_px, image=None,
               extract="subject", position="before", style_directive=True,
               reference_processing="full"):
        images = []
        if image is not None:
            images = [image[b:b + 1] for b in range(image.shape[0])]

        if not images:
            return (clip.encode_from_tokens_scheduled(clip.tokenize(prompt)),)

        if reference_processing == "2x2 crops":
            images = _expand_crops(images, 2)
        elif reference_processing == "4x4 tiles":
            images = _expand_crops(images, 4)

        images_vl = []
        total = 0
        for img in images:
            t = _fit_vision_px(img, vision_px)[:, :, :, :3].contiguous()
            images_vl.append(t)
            total += _rows_of(t)[2]

        directive = ""
        if style_directive:
            directive = {
                "subject": SUBJECT_DIRECTIVE,
                "style": STYLE_DIRECTIVE,
                "both": BOTH_DIRECTIVE,
            }.get(extract, SUBJECT_DIRECTIVE)

        vision_prompt = VISION_BLOCK * len(images_vl)
        text = (vision_prompt + directive + prompt) if position == "before" else (prompt + directive + vision_prompt)

        tokens = _tokenize_new(clip, text, images_vl)
        if _first_seq(tokens) is None:
            print("[SinoPhotoSemanticWash] tokenizer 未接受图像，回退为纯文本")
            return (clip.encode_from_tokens_scheduled(clip.tokenize(prompt)),)

        conditioning = clip.encode_from_tokens_scheduled(tokens)
        out = []
        for cond, extras in conditioning:
            new_extras = extras.copy()
            new_extras.pop("attention_mask", None)
            c = cond
            if strength < 0.999 and total > 0:
                start = _locate_new_span(clip, text, images_vl, cond, total)
                if start is None:
                    print("[SinoPhotoSemanticWash] 未定位到视觉段，保持原条件")
                else:
                    c = _mix(cond, start, total, float(strength), extract)
            out.append([c, new_extras])
        print(f"[SinoPhotoSemanticWash] vision {total} tok | vision_px {vision_px} | strength {strength} | {extract}")
        return (out,)


NODE_CLASS_MAPPINGS = {
    "SinoSemanticWashEncode": SinoSemanticWashEncode,
    "SinoPhotoSemanticWash": SinoPhotoSemanticWash,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SinoSemanticWashEncode": "SemanticWash Encode（moss洗图）",
    "SinoPhotoSemanticWash": "SemanticWash Encode（moss人像洗图）",
}
