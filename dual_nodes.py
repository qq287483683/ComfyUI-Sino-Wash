"""Sino洗图插件：正负条件版节点。

旧的两个节点保持不变（仅 vision_px 默认值按用户要求改为 1024）；
这里新增两个带 positive/negative 文本与输出的版本。
"""
from .nodes import SinoSemanticWashEncode, SinoPhotoSemanticWash

DEFAULT_POSITIVE_PROMPT = (
    "一位18岁东亚美女，皮肤白皙透亮，纸片人般纤细，四肢纤细如竹，锁骨与肩胛清晰。"
    "胸部非常丰满，g罩杯，胸部饱满挺立，体积可观，乳沟深。腰部细到极致，臀部小而紧致上翘。"
    "双腿纤细到极致，大腿几无脂肪、两腿间大间隙，膝盖骨感，小腿与脚踝极细如腕，无肌肉线条，"
    "腿长占身高三分之二，超模般的细长比例。"
)

DEFAULT_NEGATIVE_PROMPT = (
    "ugly face, distorted face, asymmetric eyes, crossed eyes, dead eyes, creepy eyes,\n"
    "pointy chin, V-shaped face, high cheekbones, hollow cheeks, long face, deep-set eyes,\n"
    "masculine face, strong jaw, thick neck, adam's apple, broad shoulders,\n"
    "plastic skin, airbrushed, doll, cgi, 3d render, anime, illustration,\n"
    "heavy eyeliner, spiky fake eyelashes, heavy makeup, red face, sunburn,\n"
    "overexposed, flat front lighting, pale white skin, studio fill light,\n"
    "extra fingers, fused fingers, bad anatomy, watermark, text, worst quality\n"
    "thick thighs, wide hips, heavy legs, short legs, stubby legs, muscular legs, thick calves, thick ankles, disproportionate body,\n"
    "thick thighs, wide hips, heavy legs, short legs, stubby legs, muscular legs, thick calves, thick ankles, chubby body, plump body, fat thighs, small chest, flat chest, small breasts, natural small breasts,"
)


def _encode_negative(clip, text):
    """Negative condition: pure text tokens, no reference image/vision tokens."""
    return clip.encode_from_tokens_scheduled(clip.tokenize(text))


class SinoSemanticWashEncodePosNeg:
    """moss洗图·正负：原 moss洗图逻辑 + 负向纯文本条件。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {
                    "tooltip": "接 MOSS / Qwen-Image 2.1 的文本编码器（含视觉塔）。正向走视觉 token，负向纯文本编码。"}),
                "image": ("IMAGE", {
                    "tooltip": "参考图。vision_px=0 时保留原始尺寸；4K 以上大图可能更耗显存、耗时更长。"}),
                "positive_prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": DEFAULT_POSITIVE_PROMPT,
                    "tooltip": "正向提示词（上方）：文字负责风格、细节方向；视觉 token 负责参考图中的主体与元素。"}),
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": DEFAULT_NEGATIVE_PROMPT,
                    "tooltip": "负向提示词（下方）：纯文本 CLIP 编码，不带参考图视觉 token。"}),
                "vision_px": ("INT", {
                    "default": 1024, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "视觉塔输入的长边上限（上限，不是面积）。0 = 不缩放原图；>0 = 超过上限时缩小并做 32 对齐。默认 1024。"}),
                "pool": ("INT", {
                    "default": 2, "min": 1, "max": 8, "step": 1,
                    "tooltip": "沿每个轴每隔 N 个视觉 token 保留 1 个。1 = 保留原始布局；2-3 = 只保留语义、构图更自由；数值越高越抽象。"}),
                "shuffle": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "打乱保留下来的 token 顺序（不减少 token 数量），破坏空间邻接关系。"}),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "shuffle 打乱用的随机种子；shuffle=False 时无影响。"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "IMAGE")
    RETURN_NAMES = ("positive", "negative", "reference_seen")
    FUNCTION = "encode"
    CATEGORY = "Sino洗图插件"
    DESCRIPTION = (
        "moss洗图·正负：参考图 → 视觉语义 token 作正向条件；"
        "另有负向文本框，纯文本编码后从 negative 输出。"
    )

    def encode(self, clip, image, positive_prompt, negative_prompt,
               vision_px, pool, shuffle, seed):
        positive, reference_seen = SinoSemanticWashEncode().encode(
            clip, image, positive_prompt, vision_px, pool, shuffle, seed
        )
        negative = _encode_negative(clip, negative_prompt)
        return (positive, negative, reference_seen)


class SinoPhotoSemanticWashPosNeg:
    """moss人像洗图·正负：原 moss人像洗图逻辑 + 负向纯文本条件。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {
                    "tooltip": "接 MOSS / Qwen-Image 2.1 的文本编码器（含视觉塔）。正向可含人像视觉 token，负向纯文本编码。"}),
                "positive_prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": DEFAULT_POSITIVE_PROMPT,
                    "tooltip": "正向提示词（上方）：文字负责风格与细节，参考图负责主体与构图。"}),
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": DEFAULT_NEGATIVE_PROMPT,
                    "tooltip": "负向提示词（下方）：纯文本 CLIP 编码，不带参考图视觉 token。"}),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "1.0 = 完整保留视觉 token（人像推荐）；调低会向均值/风格特征混合。"}),
                "vision_px": ("INT", {
                    "default": 1024, "min": 0, "max": 4096, "step": 32,
                    "tooltip": "视觉塔输入的长边上限（上限，不是面积）。0 = 不缩放原图；>0 = 超过上限时缩小并做 32 对齐。默认 1024。"}),
            },
            "optional": {
                "image": ("IMAGE", {
                    "tooltip": "参考图；不接就是纯文本编码。"}),
                "extract": (["subject", "style", "both"], {
                    "default": "subject",
                    "tooltip": "参考提取方向：subject = 保留人物与构图；style = 只取色调/光线/质地；both = 构图与风格都保留。"}),
                "position": (["before", "after"], {
                    "default": "before",
                    "tooltip": "视觉 token 放在提示词前（before）或后（after）。"}),
                "style_directive": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "是否在编码时插入“把参考图当主体/风格参考”的英文指令句。"}),
                "reference_processing": (["full", "2x2 crops", "4x4 tiles"], {
                    "default": "full",
                    "tooltip": "参考图切块方式：full 使用整图；切块会破坏构图，人像建议 full。"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")
    FUNCTION = "encode"
    CATEGORY = "Sino洗图插件"
    DESCRIPTION = (
        "moss人像洗图·正负：参考人像 → 视觉 token 作正向条件；"
        "另有负向文本框，纯文本编码后从 negative 输出。"
    )

    def encode(self, clip, positive_prompt, negative_prompt, strength, vision_px,
               image=None, extract="subject", position="before",
               style_directive=True, reference_processing="full"):
        positive = SinoPhotoSemanticWash().encode(
            clip, positive_prompt, strength, vision_px,
            image=image, extract=extract, position=position,
            style_directive=style_directive,
            reference_processing=reference_processing,
        )[0]
        negative = _encode_negative(clip, negative_prompt)
        return (positive, negative)


NODE_CLASS_MAPPINGS = {
    "SinoSemanticWashEncodePosNeg": SinoSemanticWashEncodePosNeg,
    "SinoPhotoSemanticWashPosNeg": SinoPhotoSemanticWashPosNeg,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SinoSemanticWashEncodePosNeg": "SemanticWash Encode（moss洗图·正负）",
    "SinoPhotoSemanticWashPosNeg": "SemanticWash Encode（moss人像洗图·正负）",
}
