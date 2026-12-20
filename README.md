# Bode_ai_chat — 从零训练的 24.83M 参数中文对话模型（纯 CPU）

[![GitHub](https://img.shields.io/badge/GitHub-BS--O%2FBode__ai_chat-181717?logo=github)](https://github.com/BS-O/Bode_ai_chat)
[![GitCode](https://img.shields.io/badge/GitCode-blocksoft%2FBode__ai_chat-FC6D26?logo=git)](https://gitcode.com/blocksoft/Bode_ai_chat)
[![Params](https://img.shields.io/badge/params-24.83M-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)](https://github.com/BS-O/Bode_ai_chat)

**Bode_ai_chat** 是由 **BS（Blocksoft）** 研发的 24.83M 参数中文对话语言模型，
**从零训练**，纯 CPU（4 线程、无 GPU），不借助任何预训练权重。

Bode 的人设：三岁、无性别、住在服务器里、只用电、由 BS(Blocksoft) 研发。

---

## 1. 模型卡片

| 项目 | 值 |
|---|---|
| 名称 | Bode_ai_chat（Bode） |
| 研发方 | BS（Blocksoft） |
| 参数量 | 24.83M（总参数 / 含 embedding） |
| 架构 | Llama 同构：RMSNorm + RoPE + SwiGLU + 权重共享（tied embeddings） |
| 层数 / 头数 | 12 层 / 6 头（head dim 64，无 GQA） |
| 隐藏维度 | d_model = 384，SwiGLU FFN = 1056 |
| 上下文长度 | 512 tokens |
| 词表 | 8192（ByteLevel BPE，自训练 tokenizer） |
| 训练硬件 | 纯 CPU，4 线程 |
| 语料规模 | 91.89M train tokens + 0.92M val tokens |
| 训练阶段 | Stage 1：6000 步；Stage 2：强化至 step 6400（计划 7000） |
| 最优 checkpoint | best.pt：step 2100，val loss 0.9011；最新 ckpt.pt：step 6400 |
| 推理格式 | PyTorch checkpoint；GGUF（f16 / Q8_0） |

### 能做什么

- ✅ 命中内置 115 条问答库时秒回（身份、人设、别名问法、算术），答案准确
- ✅ 儿童故事 / TinyStories 风格续写
- ✅ 简单中文闲聊（身份、情绪、常识边界题）
- ⚠️ **不能**开放域知识问答、逻辑推理或复杂多轮对话

### 已知限制

- 24.83M 参数 + 约 92M tokens 的能力上限是「短问答 + 续写」，不是 ChatGPT 式助手。
- 开放知识题经常答非所问；未命中问答库时由便携脚本 fallback。
- Stage 2 训练在 step 6450 中断，可用 checkpoint 为 step 6400（未跑满 7000 步）。

---

## 2. 仓库结构

```text
Bode_ai_chat/
├── README.md               # 本文件
├── eval_chat.py            # 22 题自由回答抽测脚本（PyTorch）
├── eval_report.txt         # step 6000 与 step 6400 评测报告
├── portable/
│   ├── bode.bat            # 双击启动（Windows）
│   ├── bode.ps1            # 便携版对话脚本（检索问答库 + 模型 + 故事）
│   ├── qa.json             # 115 条问答库
│   ├── Bode_ai_chat-f16.gguf
│   ├── llama-completion.exe / llama.dll / ggml*.dll 等运行时
│   └── README.txt          # 便携版说明
├── Bode_ai_chat-Q8_0.gguf  # Q8_0 量化模型（26.8 MB，未入 git）
└── Bode_ai_chat-Portable.zip  # 便携包（未入 git）
```

权重与压缩包不入 git（见 `.gitignore`）。
训练代码与数据在 `cpu-gpt-35m` 工作目录（`train.py`、`model.py`、`tools/`）。

---

## 3. 快速开始

### 3.1 便携版（Windows x64，解压即用）

```powershell
# 解压后双击 bode.bat，或命令行：
.\portable\bode.bat "你叫什么名字？"
powershell -ExecutionPolicy Bypass -File .\portable\bode.ps1 -Ask "天空为什么是蓝的？"
```

- 自带 `llama-completion.exe`、运行库、`qa.json`（115 条）、`Bode_ai_chat-f16.gguf`
- 纯 CPU、不联网、无需 Python / PyTorch
- 问答库命中的问题秒回；`给我讲个故事吧` / `从前……` 用模型续写；其余问题交给模型自由回答

### 3.2 手动用 llama.cpp 调用（纯续写）

```powershell
# 把 prompt 写入 UTF-8 文件，内容为：
#   问：你叫什么名字？
#   答：
# 注意"答："后必须有换行；不要用 ChatML/[INST] 聊天模板
.\portable\llama-completion.exe -m .\portable\Bode_ai_chat-f16.gguf -f prompt.txt -n 40 -t 4 --temp 0.3 --top-k 40 --no-display-prompt
# 输出：我叫Bode。
```

```powershell
# llama-cli 纯续写（-no-cnv 避免套用对话模板）
llama-cli.exe -m Bode_ai_chat-Q8_0.gguf -no-cnv -p "问：你叫什么名字？`n答：" -n 40 --temp 0.3 --top-k 40
```

### 3.3 从源代码推理（PyTorch）

```python
import torch
from model import GPT, GPTConfig, generate
from tokenizers import Tokenizer

ck = torch.load("runs/bode_chat/ckpt.pt", map_location="cpu", weights_only=False)
model = GPT(GPTConfig(**ck["config"]))
model.load_state_dict(ck["model"])
model.eval()
tok = Tokenizer.from_file("data/chat_bin/tokenizer.json")

prompt = "问：你叫什么名字？\n答："
ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long)
out = generate(model, ids, 40, temperature=0.3, top_k=40, eos_id=0)
print(tok.decode(out[0].tolist()[len(ids):]))
```

---

## 4. 训练与评测

### 4.1 训练

| 超参 | 值 |
|---|---|
| 有效 batch | 8192 tokens/step（batch_size 2 × block 512 × grad_accum 8） |
| 优化器 | AdamW，weight_decay 0.1，grad clip 1.0 |
| 学习率 | 峰值 4e-4，min_lr 4e-5，warmup 200，cosine 衰减 |
| Eval | interval 100，eval_iters 5 |
| 运行参数 | 2 线程（≤50% CPU）、block 512 |

阶段记录：

| 阶段 | 起点 | 步数 | 结果 |
|---|---|---|---|
| Stage 1 | 从零 | 6000 | best.pt：step 2100，val 0.9011 |
| Stage 2 | step 6000 | 计划 7000，实际停在 6450 | 最新 ckpt.pt 为 step 6400 |

### 4.2 评测报告（eval_chat.py，22 题抽测）

| 模型 | 结果 | 说明 |
|---|---|---|
| step 6000 | 22/22 通过（中文 20/20、英文 2/2） | 见 eval_report.txt 首段 |
| step 6400 | 22/22 通过 | 个别措辞更自然（见 eval_report.txt 末段） |

已知限制：「活着好累」误判为"上班累"（stage 6000 抽测）。

---

## 5. GGUF 文件

| 文件 | 大小 | 说明 |
|---|---|---|
| `Bode_ai_chat-f16.gguf` | 48 MB | 完整 f16 权重（便携包自带） |
| `Bode_ai_chat-Q8_0.gguf` | 26.8 MB | Q8_0 量化（已验证可正常加载/生成） |

> 注意：本次没有生成 Q4_K_M 版本（本机工具不支持所需量化格式）。

---

## 6. 检索外壳（portable/bode.ps1）

115 条问答库（`qa.json`）：身份 / 年龄 / 人设 / 别名问法 / 算术。三层匹配：
1. 规范化后精确匹配（去标点/空格/大小写前缀）
2. 包含匹配 + 模糊匹配（阈值 0.6）
3. 未命中：含「故事」→ 模型续写；`从前…` → 直接续写；其余交给模型自由回答

---

## 7. 常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| 输出伪英文、数字串、乱码 | 用了 ChatML / Llama 聊天模板 | 只用 raw completion（`问：…\n答：`） |
| 输出和问题无关 | prompt 没带 `问：…\n答：` 格式 | 按训练格式拼 prompt |
| 复读、越来越乱 | 温度太高 | `--temp 0.3 --top-k 40` |
| 中文乱码 | 控制台编码非 UTF-8 | 把 prompt 写入 UTF-8 文件用 `-f` |

---

## 8. 链接

| | 地址 |
|---|---|
| GitHub | <https://github.com/BS-O/Bode_ai_chat> |
| GitCode（镜像） | <https://gitcode.com/blocksoft/Bode_ai_chat> |

## 9. License

MIT © 2026 BS (Blocksoft)
