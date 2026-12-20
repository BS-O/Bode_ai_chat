Bode_ai_chat 便携版（Windows x64）
================================

Bode_ai_chat 是由 BS(Blocksoft) 研发的 24.83M 参数中文对话语言模型，纯 CPU 从零训练。
本便携包不需要安装 Python / PyTorch，不需要联网，解压即用。

一、运行
--------
1. 双击 bode.bat
   （如果 Windows 提示"已保护你的电脑"，点"更多信息 -> 仍要运行"；
     或先右键 zip -> 属性 -> 解除锁定，再解压）
2. 在黑色窗口里输入问题，回车发送。
3. 输入 退出 结束。

命令行单次提问：
  bode.bat "你叫什么名字？"
  powershell -ExecutionPolicy Bypass -File bode.ps1 -Ask "天空为什么是蓝的？"

二、它能做什么
--------------
- 命中内置 115 条问答库（身份、年龄、人设、别名问法、算术）：秒回，答案准确
- "给我讲个故事吧" 或 "从前……"：用模型续写 TinyStories 风格的故事
- 其它任意问题：交给 24.83M 模型自由回答（配合 问：… 答： 格式）
  注意：24M 参数太小，开放知识题经常答非所问，这是模型能力上限。

三、文件说明
------------
bode.bat                  双击启动
bode.ps1                  对话脚本（检索问答库 + 调用模型 + 故事模式）
qa.json                   115 条问答库
Bode_ai_chat-f16.gguf     f16 模型（本包自带，48 MB）
llama-completion.exe      llama.cpp 推理程序（b7600，CPU）
*.dll                     llama.cpp 运行库（含多种 CPU 指令集版本，自动选择）
LICENSE-*                 llama.cpp 所带第三方库的许可

想用更高精度：把 Bode_ai_chat-Q8_0.gguf 放到本目录，脚本会按 Q4_K_M -> Q8_0 -> f16
顺序自动选择（本包只有 f16 时会直接使用 f16）。

四、手动用 llama.cpp 调用（不经脚本）
-------------------------------------
1) 把 prompt 写入 UTF-8 文件 prompt.txt，内容例如：
     问：你叫什么名字？
     答：
   注意 "答：" 后面换行要有；不要用聊天模板（ChatML/[INST] 等）。

2) 运行：
     llama-completion.exe -m Bode_ai_chat-f16.gguf -f prompt.txt -n 40 -t 4 --temp 0.3 --top-k 40 --no-display-prompt
   输出：我叫Bode。

故事：
   prompt.txt 写 "从前，有一个小女孩"，-n 120 --temp 0.8 --top-k 50

五、模型信息
------------
架构   Llama 同构：RMSNorm + RoPE + SwiGLU + tied embeddings
规格   12 层 / 6 头 / d_model 384 / FFN 1056 / 上下文 512 / 词表 8192
参数   24.83M（总参数）
训练   91.89M tokens 语料，Stage1 6000 步 + Stage2 至 step 6400，纯 CPU
量化   f16 50 MB（本包）；Q8_0 26.8 MB

GitHub:  https://github.com/BS-O/Bode_ai_chat
GitCode: https://gitcode.com/blocksoft/Bode_ai_chat

MIT License (c) 2026 BS (Blocksoft)
