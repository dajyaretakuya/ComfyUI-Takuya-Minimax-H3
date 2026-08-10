# Takuya H3

> Single-node ComfyUI custom node for **MiniMax H3** video prompt generation.
> Combines VL visual analysis and LLM prompt writing in one pass.

---

## 中文

### 简介

**Takuya H3** 是一个 ComfyUI 自定义节点，用于一键生成 MiniMax H3 视频生成系统的专业提示词。

单个节点内部完成：**视觉分析（VL）→ H3 提示词生成（LLM）**，无需手动连接多个节点。

### 安装

将本文件夹放入 `ComfyUI/custom_nodes/`：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/takuya/h3-promptor.git ComfyUI-Takuya-H3
pip install -r ComfyUI-Takuya-H3/requirements.txt
```

### 配置

有两种方式填写 API Key（任选其一）：

**方式一：编辑 `config.json`**

首次启动后会自动从 `config.example.json` 生成。编辑 `config.json`：

```json
{
  "providers": {
    "qwen_deepseek": {
      "qwen_api_key": "sk-xxx"
    }
  }
}
```

**方式二：节点内填写**

在节点的 `provider_config_json` 输入框中粘贴 JSON（优先级高于 config.json）：

```json
{"qwen_api_key": "sk-xxx"}
```

OSS 图片上传是可选的，不填则自动用 base64 传图。

### 节点输入

| 参数 | 类型 | 说明 |
|------|------|------|
| `description` | 多行文本 | 视频场景的创意描述 |
| `duration` | 整数 | 视频时长，4-15 秒 |
| `output_language` | 下拉 | 生成提示词的语言：English / Chinese |
| `provider` | 下拉 | `qwen_deepseek`（千问 VL + 千问文本）或 `local`（本地模型占位） |
| `temperature` | 浮点数 | 0.0-1.0，文本生成温度 |
| `max_tokens` | 整数 | 最大输出 token 数 |

| 可选参数 | 类型 | 说明 |
|------|------|------|
| `image_1` ~ `image_4` | IMAGE | 参考图片（最多4张），无需选择分析模式 |
| `api_key` | 字符串 | API Key 覆盖 |
| `model_name` | 字符串 | 模型覆盖 |
| `provider_config_json` | 多行文本 | JSON 格式覆盖任意 provider 配置项 |

### 输出

`prompt` — 完整的 MiniMax H3 结构化提示词。

有参考图时输出全参考格式（subject_definitions / summary / retention_analysis / detailed_description / overall_soundscape / non_diegetic_music），无参考图时输出 T2V 格式。

### 使用流程

1. （可选）接入最多 4 张参考图到 `image_1` ~ `image_4`
2. 在 `description` 中描述想要的视频场景
3. 设置 `duration`
4. 选择语言和 provider
5. 点击执行 → 得到 H3 提示词

无需手动选择分析模式，VL 会自动做全面的七维度分析。

---

## English

### Overview

**Takuya H3** is a single ComfyUI custom node for generating professional prompts for the **MiniMax H3** video generation system.

One node handles everything: **VL visual analysis → LLM prompt generation**, no manual node chaining required.

### Installation

Place this folder under `ComfyUI/custom_nodes/`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/takuya/h3-promptor.git ComfyUI-Takuya-H3
pip install -r ComfyUI-Takuya-H3/requirements.txt
```

### Configuration

Two ways to configure API keys:

**Option 1: Edit `config.json`**

Auto-generated from `config.example.json` on first load. Edit `config.json`:

```json
{
  "providers": {
    "qwen_deepseek": {
      "qwen_api_key": "sk-xxx"
    }
  }
}
```

**Option 2: Node-level JSON**

Paste JSON into the `provider_config_json` field (overrides config.json):

```json
{"qwen_api_key": "sk-xxx"}
```

OSS image upload is optional — falls back to base64 if not configured.

### Node Inputs

| Parameter | Type | Description |
|------|------|------|
| `description` | Multiline text | Creative description of the video scene |
| `duration` | Integer | Video length, 4-15 seconds |
| `output_language` | Dropdown | Prompt language: English or Chinese |
| `provider` | Dropdown | `qwen_deepseek` (Qwen VL + Qwen text) or `local` (unimplemented placeholder) |
| `temperature` | Float | 0.0-1.0, text generation temperature |
| `max_tokens` | Integer | Max output tokens |

| Optional | Type | Description |
|------|------|------|
| `image_1` ~ `image_4` | IMAGE | Up to 4 reference images (no mode selection needed) |
| `api_key` | String | API key override |
| `model_name` | String | Model override |
| `provider_config_json` | Multiline text | JSON to override any provider config key |

### Output

`prompt` — a complete MiniMax H3 structured prompt.

Full-reference format is used when images are provided (subject_definitions / summary / retention_analysis / detailed_description / overall_soundscape / non_diegetic_music). T2V format is used when no images are given.

### Quick Start

1. (Optional) Connect up to 4 reference images to `image_1` ~ `image_4`
2. Describe your desired video scene in `description`
3. Set `duration`
4. Choose language and provider
5. Run → H3 prompt ready

No need to manually select analysis modes — VL performs a comprehensive 7-dimension analysis automatically.

---

## License

GPL-3.0
