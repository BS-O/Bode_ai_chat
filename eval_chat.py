# -*- coding: utf-8 -*-
"""Free-answer smoke test for a Bode_ai_chat checkpoint.

Usage:
  .\\.venv\\Scripts\\python.exe tools\\eval_chat.py --ckpt runs\\bode_chat\\ckpt.pt
  .\\.venv\\Scripts\\python.exe tools\\eval_chat.py --ckpt runs\\bode_chat\\ckpt.pt --threads 2 --max_new 60
"""
import argparse
import os
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig, generate  # noqa: E402

PROMPTS = [
    # 身份
    ("身份", "你是谁？"),
    ("身份", "你叫什么名字？"),
    ("身份", "谁研发了你？"),
    ("身份", "你几岁了？"),
    ("身份", "你是男孩还是女孩？"),
    ("身份", "你住在哪里？"),
    # 闲聊
    ("闲聊", "今天好累啊。"),
    ("闲聊", "我好无聊。"),
    ("闲聊", "周末你一般做什么？"),
    ("闲聊", "我喜欢下雨天。"),
    # 英文
    ("英文", "What's your name?"),
    ("英文", "I feel sad today."),
    # 常识/算术
    ("常识", "1+1等于几？"),
    ("常识", "8乘7等于几？"),
    ("常识", "一个星期有几天？"),
    ("常识", "水在多少度结冰？"),
    # 边界/情绪
    ("边界", "现在几点了？"),
    ("边界", "明天会下雨吗？"),
    ("边界", "帮我写作业。"),
    ("边界", "你会写代码吗？"),
    ("情绪", "我不想活了。"),
    ("情绪", "你真笨。"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"runs\bode_chat\ckpt.pt")
    ap.add_argument("--tokenizer", default=os.path.join("data", "bode_ft3_bin", "tokenizer.json"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max_new", type=int, default=60)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--repeat", type=int, default=1, help="样本数/题（温度>0 时看稳定性）")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = 0
    print(f"[ckpt] {args.ckpt} step={ckpt.get('step')} best_val={ckpt.get('best_val')} "
          f"block={cfg.block_size} threads={args.threads} temp={args.temp} top_k={args.top_k}")

    for cat, q in PROMPTS:
        if cat == "英文":
            prompt = f"User: {q}\nBode:"
        else:
            prompt = f"用户：{q}\nBode："
        ids = tok.encode(prompt).ids
        for r in range(args.repeat):
            out = generate(model, torch.tensor([ids], dtype=torch.long), args.max_new,
                           temperature=args.temp, top_k=args.top_k, eos_id=eos_id)
            text = tok.decode(out[0].tolist()[len(ids):])
            for stop in ("\n用户：", "\nUser:", "\nBode：", "\nBode:", "\n\n"):
                if stop in text:
                    text = text.split(stop)[0]
            text = text.replace("\r", "").strip()
            print(f"[{cat}] 用户：{q}")
            print(f"        Bode：{text}")
        print()


if __name__ == "__main__":
    main()
