"""Sino Strong Pose Encode（moss强构图/姿势语义节点）。

在原有语义 wash token 的基础上，把参考图的 VAE latent 也作为
reference_latents 注入（MOSS-Image-Edit 的 index_timestep_zero_text_start
layout），让 DiT 同时获得语义 token 与真正的布局/姿势参考。

仅靠节点自身（Qwen vision tokens + VAE reference_latents）即可工作，
实测无需额外 Edit LoRA；走 Base+SFT 模型链即可。
"""
import comfy.utils

from .nodes import (
    SinoSemanticWashEncode,
    _fit_vision_px,
    _supports_keep_vision,
    _encode_vision,
    _locate_image_span,
    _token_grid,
)
from .dual_nodes import DEFAULT_POSITIVE_PROMPT, DEFAULT_NEGATIVE_PROMPT

REF_METHOD = "index_timestep_zero_text_start"


def _fit_reference(image, reference_px, snap=16):
    """Scale image to reference_px on the long side, aligned to snap.

    Unlike vision_px this also upscales, because reference_latents are used as
    structure tokens at the output aspect/size. reference_px <= 0 keeps input.
    """
    reference_px = int(reference_px)
    if reference_px <= 0:
        return image
    b, h, w, c = image.shape
    scale = reference_px / float(max(h, w))
    tw = max(snap, int(round(w * scale / snap)) * snap)
    th = max(snap, int(round(h * scale / snap)) * snap)
    if (th, tw) == (h, w):
        return image
    x = image.permute(0, 3, 1, 2)
    x = comfy.utils.common_upscale(x, tw, th, "lanczos", "center")
    return x.permute(0, 2, 3, 1)


def _attach_reference_latents(cond_list, refs):
    out = []
    for cond, extra in cond_list:
        e = dict(extra)
        e["reference_latents"] = refs
        e["reference_latents_method"] = REF_METHOD
        out.append([cond, e])
    return out


def _semantic_pool(clip, ref, prompt, keep_vision, cond_list, pool, shuffle, seed):
    if int(pool) <= 1 or not cond_list:
        return cond_list
    pool = int(pool)
    rows, cols = _token_grid(ref.shape[1], ref.shape[2])
    total = rows * cols
    ph, pw = rows // pool, cols // pool
    if ph < 1 or pw < 1 or total > cond_list[0][0].shape[1]:
        return cond_list
    import torch
    cond = cond_list[0][0]
    start = _locate_image_span(clip, ref, prompt, keep_vision, cond)
    if start is None or start + total > cond.shape[1]:
        return cond_list
    grid = cond[:, start:start + total].reshape(1, rows, cols, -1)
    thinned = grid[:, :ph * pool:pool, :pw * pool:pool]
    packed = thinned.reshape(1, ph * pw, -1).contiguous()
    if shuffle:
        gen = torch.Generator().manual_seed(int(seed) & 0xFFFFFFFF)
        packed = packed[:, torch.randperm(ph * pw, generator=gen).to(packed.device), :]
    extra = SinoSemanticWashEncode._slice_extra(cond_list[0][1], start, total, ph * pw)
    return [[torch.cat([cond[:, :start], packed, cond[:, start + total:]], dim=1), extra]]


class SinoStrongPoseEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {
                    "tooltip": "MOSS / Qwen 文本编码器（含视觉塔）。"}),
                "vae": ("VAE", {
                    "tooltip": "用于把参考图编码成 reference_latents（布局/姿势结构 token）。"}),
                "image": ("IMAGE", {
                    "tooltip": "参考图：同时提供语义 token 与 reference_latents 姿势/构图锁定。"}),
                "positive_prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": DEFAULT_POSITIVE_PROMPT,
                    "tooltip": "正向提示词。视觉 token + 参考 latent 锁构图姿势，文字描述主体/风格/体型。"}),
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": DEFAULT_NEGATIVE_PROMPT,
                    "tooltip": "负向提示词（纯文本 + 同样的 reference_latents）。"}),
                "vision_px": ("INT", {
                    "default": 1024, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "语义视觉 token 的长边上限；0 = 不缩放。默认 1024。"}),
                "reference_px": ("INT", {
                    "default": 1792, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "reference_latents 参考图长边（会等比缩放并对齐 16）；建议与出图长边一致。默认 1792。"}),
                "pool": ("INT", {
                    "default": 1, "min": 1, "max": 8, "step": 1,
                    "tooltip": "语义 token 抽稀；强姿势时保持 1。"}),
                "shuffle": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "打乱语义 token 顺序；强姿势时保持关闭。"}),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "semantic_tokens": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "是否同时注入参考图的 Qwen 语义 token。关闭则只用文字 + reference_latents（Edit 模式）。"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "IMAGE")
    RETURN_NAMES = ("positive", "negative", "reference_seen")
    FUNCTION = "encode"
    CATEGORY = "Sino洗图插件"
    DESCRIPTION = (
        "moss强构图/姿势语义节点：语义 wash tokens + reference_latents 同时锁定"
        "构图/姿势。无需额外 Edit LoRA，直接用 Base+SFT 模型链。"
    )

    def encode(self, clip, vae, image, positive_prompt, negative_prompt,
               vision_px, reference_px, pool, shuffle, seed, semantic_tokens=True):
        ref_for_latent = _fit_reference(image, int(reference_px))
        refs = [vae.encode(ref_for_latent[i:i + 1, :, :, :3]) for i in range(ref_for_latent.shape[0])]

        if semantic_tokens:
            ref_seen = _fit_vision_px(image, int(vision_px))
            keep_vision = _supports_keep_vision(clip)
            positive = _encode_vision(clip, ref_seen, positive_prompt, keep_vision)
            positive = _semantic_pool(clip, ref_seen, positive_prompt, keep_vision,
                                      positive, pool, shuffle, seed)
        else:
            ref_seen = image
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(positive_prompt))

        negative = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt))
        positive = _attach_reference_latents(positive, refs)
        negative = _attach_reference_latents(negative, refs)
        return (positive, negative, ref_seen)


NODE_CLASS_MAPPINGS = {"SinoStrongPoseEncode": SinoStrongPoseEncode}
NODE_DISPLAY_NAME_MAPPINGS = {"SinoStrongPoseEncode": "SemanticWash Encode（moss强构图姿势）"}
