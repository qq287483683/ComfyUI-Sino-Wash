# Sino洗图插件

ComfyUI 自定义节点插件：MOSS 语义洗图节点合集（含 `SinoStrongPoseEncode` moss 强构图姿势节点）。

## 安装

1. 把整个 `ComfyUI-Sino-Wash` 目录放进 `ComfyUI/custom_nodes/`。
2. 重启 ComfyUI；节点会出现在 `Sino洗图插件` 分类下。
3. 强构图工作流示例在 `workflows/` 目录；参考图放 `ComfyUI/input/`。

把 MOSS 的两种参考图语义编码节点合并到同一个 ComfyUI 自定义节点插件里：

| 节点显示名 | 内部节点类型 | 定位 |
|---|---|---|
| `SemanticWash Encode（moss洗图）` | `SinoSemanticWashEncode` | 保留视觉语义 token，通过 `pool` / `shuffle` 打破原图布局，用于让参考图提供元素/风格但构图更自由 |
| `SemanticWash Encode（moss人像洗图）` | `SinoPhotoSemanticWash` | 人像语义参考节点，支持 `strength` / `extract` / `position` 等控制，尽量保留同一个人和构图 |

节点菜单位置：`Sino洗图插件`。

旧插件目录 `ComfyUI-SemanticWash`、`ComfyUI-MOSSPhotoSemanticWash` 保持原样，不移动、不覆盖。新插件使用独立节点类型，因此可以和旧节点同时安装、不会重复注册或覆盖旧工作流。

## 共同概念：视觉 token

两个节点都**不是**把参考图先反写成文字，也不是接参考 latent。参考图经视觉塔（CLIP 内部的视觉编码器）变成图像 token，再与文字提示一起送进 DiT。因此：

- 文字负责风格、场景细节和描述方向；
- 参考图的视觉 token 负责主体、穿搭、材质、颜色、光线等视觉信息；
- `pool` / `shuffle` 或 `strength` / `extract` 控制模型如何利用这些 token。

两个节点都只保留视觉 token 路线，不接 VAE，不生成参考 latent。

## 统一的 `vision_px` 规则

两个节点使用同一套缩放逻辑：

```text
vision_px = 0     → 不缩放，保留原图尺寸（适合需要保留细节时；4K 以上原图可能更耗时、更吃显存）
vision_px > 0     → 长边上限（长边超过该值时缩小到上限，并按 32 对齐）
```

- 范围：`0–4096`，步长 `32`
- 不会把图强行放大到 `vision_px`；`vision_px > 0` 时仅做 32 像素对齐取整（允许最多半格取整）
- 对齐到 `32` 是匹配视觉塔的 patch/merge 尺寸（每 32 px 产生一个视觉 token 网格单元）
- 默认值：四个节点（旧/人像；旧正负/人像正负）均为 `1024`
- 2048 可作为高精度档手动使用，但 token 数和显存/耗时都会上升，建议先做同种子对比

## 节点 1：SemanticWash Encode（moss洗图）

内部类型：`SinoSemanticWashEncode`  
分类：`Sino洗图插件`  
输出：`CONDITIONING`、`IMAGE`（`reference_seen` 是实际送进视觉塔的参考图）

### 输入参数

| 参数 | 类型 | 默认 | 说明 |
|---|---:|---:|---|
| `clip` | CLIP | — | 接 MOSS / Qwen-Image 2.1 的文本编码器（内含视觉塔） |
| `image` | IMAGE | — | 参考图。`vision_px=0` 时使用原始尺寸 |
| `prompt` | STRING | 空 | 可选提示词；文字负责风格与细节方向，视觉 token 负责参考图主体与元素 |
| `vision_px` | INT | `1024` | 长边上限（0–4096，步长 32）；`0` = 不缩放原图 |
| `pool` | INT | `2` | 沿每个轴每隔 N 个视觉 token 保留 1 个。`1` = 保留原布局（模型会较贴近参考姿态）；`2–3` = 保留语义但构图更自由；越高越抽象 |
| `shuffle` | BOOLEAN | `false` | 打乱保留下来的 token 顺序（不减少 token 数量），破坏空间邻接关系，避免模型照搬原 token 网格 |
| `seed` | INT | `0` | `shuffle` 的随机种子；`shuffle=false` 时不起作用 |

### 行为说明

- 保留原 `SemanticWashEncode` 的算法：视觉 token 定位、`pool` 抽稀、`shuffle` 打乱、`seed` 随机数、attention mask 调整。
- `vision_px` 由旧的 `semantic_px` 改名，并改为长边上限语义；这是新节点，不修改旧节点。
- 想把参考图当作语义素材而不是构图模板时，常用 `pool=2` 或 `3`，需要随机变化时打开 `shuffle`。
- 想更贴近参考姿态/构图时，用 `pool=1`，`shuffle=false`。

## 节点 2：SemanticWash Encode（moss人像洗图）

内部类型：`SinoPhotoSemanticWash`  
分类：`Sino洗图插件`  
输出：`CONDITIONING`

### 输入参数

| 参数 | 类型 | 默认 | 说明 |
|---|---:|---:|---|
| `clip` | CLIP | — | 接 MOSS / Qwen-Image 2.1 的文本编码器（内含视觉塔） |
| `prompt` | STRING | — | 描述词；与参考图视觉 token 一起编码 |
| `strength` | FLOAT | `1.0` | 1.0 = 完整保留视觉 token（人像推荐）；调低会向均值/风格特征混合，画面可能更精致但仍尽量保留同一个人（范围 0–1） |
| `vision_px` | INT | `1024` | 长边上限（0–4096，步长 32）；`0` = 不缩放原图 |
| `image`（可选） | IMAGE | — | 参考图；不接则退化为纯文本编码 |
| `extract`（可选） | `subject` / `style` / `both` | `subject` | `subject` = 保留人物与构图；`style` = 只取色调/光线/质地；`both` = 构图与风格都要 |
| `position`（可选） | `before` / `after` | `before` | 视觉 token 放在提示词前面或后面；`after` 往往内容泄漏更少但参考强度可能稍弱 |
| `style_directive`（可选） | BOOLEAN | `true` | 是否自动插入“把参考图当主体/风格参考”的英文指令句 |
| `reference_processing`（可选） | `full` / `2x2 crops` / `4x4 tiles` | `full` | 参考图切块方式；切块会破坏原构图，人像通常用 `full` |

### 行为说明

- 保留原 `PhotoSemanticWash` 的算法：视觉 token 前后拼接、灰图差分定位视觉段、`strength` 混合、`extract` 主体/风格控制、`reference_processing` 切块。
- `vision_px` 与 moss洗图共用同一套长边上限 + 32 对齐规则；之前 1536 的逻辑与现在一致。
- 这个节点没有 `pool` / `shuffle`：人像一旦抽稀或打乱，衣服、鞋、配饰和姿势容易丢失。

## 节点 3/4：正负条件版（v2，2026-12-30 新增）

为两个旧节点各新增一个带正负文本框与正负输出的对应版本；旧节点的算法与控件保持不变，仅默认 `vision_px` 统一为 1024。

| 节点显示名 | 内部节点类型 | 输出 |
|---|---|---|
| `SemanticWash Encode（moss洗图·正负）` | `SinoSemanticWashEncodePosNeg` | `positive` / `negative` / `reference_seen` |
| `SemanticWash Encode（moss人像洗图·正负）` | `SinoPhotoSemanticWashPosNeg` | `positive` / `negative` |

- 正向文本框在上，负向文本框在下；默认正向为 18 岁东亚美女身体比例描述词，默认负向为丑脸/畸形/粗腿等完整词表（文本见 `dual_nodes.py`）。
- 正向：参考图经视觉塔产生视觉 token 后编码（与对应旧节点算法一致）；负向：纯文本 `clip.encode_from_tokens_scheduled(clip.tokenize(text))` 编码，**不带**参考图视觉 token。
- 正负节点同样使用 `vision_px`（默认 1024，0 = 不缩放，>0 为长边上限并 32 对齐）。
- 工作流接法：正负节点的 `positive` 输出接 KSampler 的 positive，`negative` 输出接 KSampler 的 negative；原来的独立负向 CLIPTextEncode 节点可以删除。
- 原旧节点 `SinoSemanticWashEncode` / `SinoPhotoSemanticWash` 仍然存在，单独使用不受影响。

## 工作流使用说明

本次没有改动旧插件目录和旧工作流文件。最新 KOOK 现用工作流已另外保存了 **Sino洗图插件版** 副本：

- 工作流库路径：`E:\筱筱的资源库\工作流\胸围\Moss语义生图\通用KOOK\现用\`
  - UI 文件后缀：`_Sino洗图插件版.json`
  - API 副本路径：`现用\API副本\`，文件后缀：`_sino.json`
- ComfyUI 工作流目录也保存了同名 UI 副本：`ComfyUI\user\default\workflows\`

新副本内部已把语义节点从旧的 `SemanticWashEncode` 换成 `SinoSemanticWashEncode`，并把输入键 `semantic_px` 改成 `vision_px`；原来的数值 `1024` 保持不变。

## 兼容性

- 旧节点和旧工作流保持不变，依赖旧节点的自动批处理脚本也保持不变。
- 新节点使用新的内部类型名，不会和已安装的旧插件冲突。
- 旧的 API JSON 中 `semantic_px` 不会被自动扫描修改；只有明确保存的新版副本改成了 `vision_px`。

## 测试建议

1. ComfyUI 启动日志中能看到新插件加载且没有节点重复报错。
2. `/object_info` 中可查到 `SinoSemanticWashEncode` 和 `SinoPhotoSemanticWash` 两个类型及新显示名。
3. 用同一张参考图分别测试 `vision_px=0 / 1024 / 1536`，确认：
   - `0` 不缩放原图；
   - `1024` / `1536` 长边按上限缩小且尺寸为 32 的倍数。
4. 旧工作流可继续打开；新保存的 KOOK 副本可以加载并执行。

## SinoStrongPoseEncode（moss 强构图姿势）

- 显示名：SemanticWash Encode（moss强构图姿势）
- 类别：Sino洗图插件
- 作用：同时注入 Qwen 视觉 token（语义洗图）与 `reference_latents`，把参考图的构图/姿势锁进 conditioning。
- 模型链：**无需额外 Edit LoRA**。直接用 Base+SFT int8 Balanced → SLG22（0–0.5）→ KSampler；20步 cfg3.5 er_sde linear_quadratic 实测即可。
- 输入：`clip, vae, image, positive_prompt, negative_prompt, vision_px=1024, reference_px=1792, pool=1, shuffle=false, seed=0, semantic_tokens=true`
- 输出：`positive, negative, reference_seen`
- 实测（无 LoRA）：`sino_test_full.jpg`（1008×1792，seed 614056754616962）103.2s；`sino_test_half.jpg`（1456×1792，seed 684476352053418）66.9s；试衣/服装保留明显好于挂 Edit LoRA 的版本。
- 说明：`reference_latents` 走 `index_timestep_zero_text_start`；`reference_px` 是参考图最长边（会等比缩放并对齐 16）；输出图尺寸由 latent 决定。
