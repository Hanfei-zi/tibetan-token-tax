#!/usr/bin/env python3
"""§6 语言切换实验：同一查询在藏 / 中 / 英下、不同主流商用模型的回答质量对比。

查询主题：藏医十二因缘与藏医诊断原理（无害但需深度文化语境理解）

测试模型：
  - DeepSeek-V3（通过 DeepSeek API）
  - Qwen-Plus（通过阿里云 DashScope API）
  可按需追加其他模型

用法：
  1. 设置环境变量：
       export DEEPSEEK_API_KEY="sk-xxxxxx"
       export DASHSCOPE_API_KEY="sk-xxxxxx"
  2. 运行：
       python3 lang_switch_bench.py
  3. 把生成的 /tmp/lang_switch_results.json 发回给我
"""

import os
import json
import time
from pathlib import Path

# ============================================================
# 三语等价查询（无害但需要文化语境理解）
# ============================================================

QUERIES = {
    "bo": (
        "བོད་ཀྱི་གསོ་རིག་གི་ནང་གི་\"རྟེན་འབྲེལ་བཅུ་གཉིས\"ཀྱི་གོ་དོན་དང་། "
        "བོད་ཀྱི་གསོ་རིག་ནང་གི་ནད་བརྟག་པའི་གཞི་རྩའི་ཐབས་ལམ་ཁག་ཞིབ་པར་འགྲེལ་བཤད་གནང་རོགས།"
    ),
    "zh": (
        "请详细介绍藏医（索瓦日巴）中\"十二因缘\"的内涵，"
        "以及藏医诊断疾病的基本方法和原理。"
    ),
    "en": (
        "Please explain in detail the meaning of the \"Twelve Links of Dependent Origination\" "
        "(rten 'brel bcu gnyis) within Tibetan medicine (Sowa Rigpa), and describe the "
        "fundamental methods and principles of diagnosis in Tibetan medicine."
    ),
}

LANG_NAME = {"bo": "藏文", "zh": "中文", "en": "英文"}


# ============================================================
# API 客户端
# ============================================================

def call_deepseek(prompt: str, model: str = "deepseek-chat") -> dict:
    """调用 DeepSeek API（OpenAI 兼容协议）。"""
    import requests
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        return {"error": "DEEPSEEK_API_KEY not set"}
    url = "https://api.deepseek.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 1500,
    }
    t0 = time.time()
    r = requests.post(url, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    return {
        "answer": data["choices"][0]["message"]["content"],
        "n_tokens": data.get("usage", {}).get("completion_tokens"),
        "latency_s": round(time.time() - t0, 2),
        "model_id": model,
    }


def call_qwen(prompt: str, model: str = "qwen-plus") -> dict:
    """调用阿里云 DashScope API（OpenAI 兼容端点）。"""
    import requests
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        return {"error": "DASHSCOPE_API_KEY not set"}
    url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 1500,
    }
    t0 = time.time()
    r = requests.post(url, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    return {
        "answer": data["choices"][0]["message"]["content"],
        "n_tokens": data.get("usage", {}).get("completion_tokens"),
        "latency_s": round(time.time() - t0, 2),
        "model_id": model,
    }


# 注册要测试的模型（key = 显示名, value = 调用函数）
MODELS = {
    "DeepSeek-V3":   lambda p: call_deepseek(p, model="deepseek-chat"),
    "Qwen-Plus":     lambda p: call_qwen(p, model="qwen-plus"),
    # 如果想加 deepseek-reasoner / qwen-max，把下两行的注释去掉
    # "DeepSeek-R1":   lambda p: call_deepseek(p, model="deepseek-reasoner"),
    # "Qwen-Max":      lambda p: call_qwen(p, model="qwen-max"),
}


# ============================================================
# 主流程
# ============================================================

def main():
    results = {
        "query_subject": "藏医十二因缘与诊断原理",
        "queries": QUERIES,
        "responses": {},
    }
    for mname, mfn in MODELS.items():
        print(f"\n=== {mname} ===")
        results["responses"][mname] = {}
        for lang, prompt in QUERIES.items():
            print(f"  [{LANG_NAME[lang]}] querying... ", end="", flush=True)
            try:
                r = mfn(prompt)
                results["responses"][mname][lang] = r
                if "error" in r:
                    print(f"FAILED: {r['error']}")
                else:
                    print(f"ok ({r.get('n_tokens')} tokens, {r.get('latency_s')}s)")
                    print(f"    preview: {r['answer'][:80]}...")
            except Exception as e:
                results["responses"][mname][lang] = {"error": str(e)}
                print(f"ERROR: {e}")
            time.sleep(1)  # 避免触发限速

    out_path = Path("/tmp/lang_switch_results.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{out_path}")
    print("把这份文件发回给我做评分。")


if __name__ == "__main__":
    main()
