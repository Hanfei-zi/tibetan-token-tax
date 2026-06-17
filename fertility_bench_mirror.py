#!/usr/bin/env python3
"""分词器对藏文文本的 fertility 实测脚本 — HF 镜像版

与原版的唯一差异：在脚本最顶端设置 HF_ENDPOINT 环境变量，把所有 HuggingFace
请求路由到 hf-mirror.com（中国大陆通用镜像）。autodl 默认无法直连 huggingface.co，
通过这个镜像可以无障碍下载。

用法：
    python3 fertility_bench_mirror.py

如果出现 'meta-llama/Llama-2-7b-hf' 仍然 403：那是 Meta 的访问限制，与镜像无关。
脚本会自动 fallback 到 NousResearch/Llama-2-7b-hf（无门槛公开镜像）。

输出仍是 /tmp/fertility_results.json 和 /tmp/fertility_summary.txt。
"""

import os
# 关键一行：在 import transformers / huggingface_hub 之前设镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# 可选：用 hf-transfer 加速大文件，autodl 上一般不需要
# os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import json
import re
from pathlib import Path

# ============================================================
# 测试样本：6 组 18 段（藏 / 中 / 英 平行）
# ============================================================

SAMPLES = [
    ("G1_bo", "bo",
     "བོད་སྐད་ནི་ཤར་ཨེ་ཤེ་ཡའི་ཁྱིམ་ཚང་ཞིག་གི་ནང་གི་སྐད་ཡིག་ཅིག་ཡིན། "
     "བོད་ཀྱི་ས་གནས་སུ་སྨྲ་མཁན་ས་ཡ་བདུན་ཙམ་ཡོད།"),
    ("G1_zh", "zh",
     "藏语是东亚一个语系内的一种语言。在西藏地区约有七百万人使用。"),
    ("G1_en", "en",
     "Tibetan is a language within an East Asian language family. "
     "It is spoken by about seven million people in the Tibetan region."),

    ("G2_bo", "bo",
     "ལོ་འདིའི་ནང་སྤྱི་ཚོགས་འཕྲུལ་འཁོར་གྱི་ལས་ཀ་ལ་འཕེལ་རྒྱས་ཆེན་པོ་བྱུང་ཡོད། "
     "ལོ་སྔོན་མ་དང་བསྡུར་ན་མི་མང་གི་འཚོ་བ་ལ་ལེགས་འགྱུར་ཆེན་པོ་མངོན།"),
    ("G2_zh", "zh",
     "今年人工智能技术取得了显著进展。与去年相比，民众的生活有明显改善。"),
    ("G2_en", "en",
     "This year artificial intelligence technology achieved remarkable progress. "
     "Compared with last year, the daily life of the population has notably improved."),

    ("G3_bo", "bo",
     "སེམས་ཅན་ཐམས་ཅད་བདེ་བ་དང་བདེ་བའི་རྒྱུ་དང་ལྡན་པར་གྱུར་ཅིག "
     "སེམས་ཅན་ཐམས་ཅད་སྡུག་བསྔལ་དང་སྡུག་བསྔལ་གྱི་རྒྱུ་དང་བྲལ་བར་གྱུར་ཅིག"),
    ("G3_zh", "zh",
     "愿一切众生具足安乐及安乐之因。愿一切众生远离痛苦及痛苦之因。"),
    ("G3_en", "en",
     "May all sentient beings have happiness and the causes of happiness. "
     "May all sentient beings be free from suffering and the causes of suffering."),

    ("G4_bo", "bo",
     "སློབ་ཚན་འདིའི་ནང་དུ་སློབ་མ་ཚོས་རྩིས་རིག་གི་གཞི་རྩའི་གོ་བ་དང་ལག་ལེན་གྱི་ཐབས་ལམ་སྦྱོང་དགོས། "
     "ལག་ལེན་ཐོག་གི་དཔྱད་ཞིབ་ཀྱང་ཤུགས་ཆེ་བཟོ་ངེས་ཡིན།"),
    ("G4_zh", "zh",
     "本课程要求学生学习数学的基本概念和实践方法。课程将重视实践分析能力的培养。"),
    ("G4_en", "en",
     "In this course students study the foundational concepts and applied methods of mathematics. "
     "Emphasis will be placed on practical analytical capacity."),

    ("G5_bo", "bo",
     "ནད་འགོག་གི་ཆེད་དུ་མི་སྒེར་གྱི་གཙང་སྦྲའི་ཐབས་ལམ་ལ་གཙིགས་ཆེན་པོ་འཇོག་དགོས། "
     "ཟས་གོས་གཙང་སྦྲ་དང་ལུས་སྦྱོང་ཡང་གལ་ཆེན་པོ་ཡིན།"),
    ("G5_zh", "zh",
     "为预防疾病，应当重视个人卫生方法。饮食卫生与体育锻炼同样重要。"),
    ("G5_en", "en",
     "To prevent disease, individual hygiene practices must be emphasized. "
     "Dietary hygiene and physical exercise are equally important."),

    ("G6_bo", "bo",
     "ཉི་མ་ཤར་སྐབས་རི་མཐོན་པོ་ཚོའི་སྟེང་ནས་འོད་སྣང་མཛེས་པོ་ཞིག་སྤྲོ་བཞིན་འདུག "
     "གངས་ཀྱི་མདོག་ལ་སྔོན་པོའི་འོད་འཕྲོ་སྣང་བཞིན་འདུག"),
    ("G6_zh", "zh",
     "日出之时，高山之上散发出美丽的光辉。雪峰之色彩闪耀着蓝色的光辉。"),
    ("G6_en", "en",
     "At sunrise a beautiful light radiates from the high peaks. "
     "The snow shimmers with a tint of blue."),
]


def char_count(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def get_tokenizers():
    tokenizers = {}

    # 1. tiktoken cl100k_base — GPT-4
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        tokenizers["GPT-4 (cl100k_base)"] = (lambda s, enc=enc: enc.encode(s), 100256)
        print("  ✓ GPT-4 cl100k_base")
    except Exception as e:
        print(f"  ✗ cl100k_base: {e}")

    # 2. tiktoken o200k_base — GPT-4o
    try:
        import tiktoken
        enc_o = tiktoken.get_encoding("o200k_base")
        tokenizers["GPT-4o (o200k_base)"] = (lambda s, enc=enc_o: enc.encode(s), 199997)
        print("  ✓ GPT-4o o200k_base")
    except Exception as e:
        print(f"  ✗ o200k_base: {e}")

    # 3. CINO v2
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("hfl/cino-base-v2", use_fast=False)
        tokenizers["CINO-base-v2"] = (lambda s, t=tok: t.encode(s, add_special_tokens=False), tok.vocab_size)
        print(f"  ✓ CINO-v2 (vocab={tok.vocab_size})")
    except Exception as e:
        print(f"  ✗ CINO-v2: {str(e)[:100]}")

    # 4. XLM-R base
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("xlm-roberta-base", use_fast=False)
        tokenizers["XLM-R base"] = (lambda s, t=tok: t.encode(s, add_special_tokens=False), tok.vocab_size)
        print(f"  ✓ XLM-R base (vocab={tok.vocab_size})")
    except Exception as e:
        print(f"  ✗ XLM-R: {str(e)[:100]}")

    # 5. mBERT
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("bert-base-multilingual-cased", use_fast=False)
        tokenizers["mBERT"] = (lambda s, t=tok: t.encode(s, add_special_tokens=False), tok.vocab_size)
        print(f"  ✓ mBERT (vocab={tok.vocab_size})")
    except Exception as e:
        print(f"  ✗ mBERT: {str(e)[:100]}")

    # 6. LLaMA-2 SentencePiece
    try:
        from transformers import AutoTokenizer
        loaded = False
        for repo in ["meta-llama/Llama-2-7b-hf", "NousResearch/Llama-2-7b-hf"]:
            try:
                tok = AutoTokenizer.from_pretrained(repo, use_fast=False)
                tokenizers["LLaMA-2 SentencePiece"] = (
                    lambda s, t=tok: t.encode(s, add_special_tokens=False), tok.vocab_size)
                print(f"  ✓ LLaMA-2 via {repo} (vocab={tok.vocab_size})")
                loaded = True
                break
            except Exception as e:
                print(f"    {repo}: {str(e)[:80]}")
        if not loaded:
            print("  ✗ LLaMA-2: all repos failed")
    except Exception as e:
        print(f"  ✗ LLaMA-2 outer: {str(e)[:100]}")

    # 7. Qwen-2.5
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", use_fast=False)
        tokenizers["Qwen-2.5"] = (lambda s, t=tok: t.encode(s, add_special_tokens=False), tok.vocab_size)
        print(f"  ✓ Qwen-2.5 (vocab={tok.vocab_size})")
    except Exception as e:
        print(f"  ✗ Qwen-2.5: {str(e)[:100]}")

    # 8. 藏文音节级基线
    def syllable_baseline(s: str) -> list:
        tibetan_range = re.compile(r"[\u0F00-\u0FFF]")
        if tibetan_range.search(s):
            parts = re.split(r"[\u0F0B\u0F0D\u0F0E\s]+", s)
            return [p for p in parts if p]
        else:
            return [c for c in s if not c.isspace()]
    tokenizers["音节级基线 (tsheg-split)"] = (syllable_baseline, None)
    print("  ✓ 音节级基线")

    return tokenizers


def main():
    print(f"HF_ENDPOINT = {os.environ.get('HF_ENDPOINT')}")
    print("Loading tokenizers (首次会从 hf-mirror.com 下载, 需几分钟)…\n")
    tokenizers = get_tokenizers()
    print(f"\n共加载 {len(tokenizers)} 个分词器\n")

    by_lang = {}
    for sid, lang, text in SAMPLES:
        by_lang.setdefault(lang, []).append((sid, text))

    results = {}

    for tname, (tfn, vocab_size) in tokenizers.items():
        results[tname] = {"_vocab_size": vocab_size}
        for lang, items in by_lang.items():
            n_tokens_total = 0
            n_chars_total = 0
            per_sample = []
            for sid, text in items:
                try:
                    toks = tfn(text)
                    n_t = len(toks)
                    n_c = char_count(text)
                    n_tokens_total += n_t
                    n_chars_total += n_c
                    per_sample.append({
                        "sid": sid, "n_tokens": n_t, "n_chars": n_c,
                        "fertility": round(n_t / max(n_c, 1), 3),
                    })
                except Exception as e:
                    per_sample.append({"sid": sid, "error": str(e)})
            f = n_tokens_total / max(n_chars_total, 1)
            results[tname][lang] = {
                "fertility": round(f, 3),
                "n_tokens": n_tokens_total,
                "n_chars": n_chars_total,
                "per_sample": per_sample,
            }

    rho_table = []
    for tname, langs in results.items():
        vocab = langs.get("_vocab_size")
        f_en = langs.get("en", {}).get("fertility", float("nan"))
        f_zh = langs.get("zh", {}).get("fertility", float("nan"))
        f_bo = langs.get("bo", {}).get("fertility", float("nan"))
        try:
            rho_bo = round(f_bo / f_en, 2)
            rho_zh = round(f_zh / f_en, 2)
        except (ZeroDivisionError, TypeError):
            rho_bo = rho_zh = float("nan")
        rho_table.append({
            "tokenizer": tname,
            "vocab_size": vocab,
            "f_en": f_en, "f_zh": f_zh, "f_bo": f_bo,
            "rho_zh": rho_zh, "rho_bo": rho_bo,
        })

    out_lines = []
    out_lines.append("=" * 105)
    out_lines.append(f"{'Tokenizer':<30} {'vocab':>8} {'f_en':>7} {'f_zh':>7} {'f_bo':>7} {'rho_zh':>8} {'rho_bo':>8}")
    out_lines.append("=" * 105)
    for row in rho_table:
        v = str(row['vocab_size']) if row['vocab_size'] else '—'
        out_lines.append(
            f"{row['tokenizer']:<30} {v:>8} {row['f_en']:>7.3f} {row['f_zh']:>7.3f} "
            f"{row['f_bo']:>7.3f} {row['rho_zh']:>8.2f} {row['rho_bo']:>8.2f}"
        )
    out_lines.append("=" * 105)
    summary_text = "\n".join(out_lines)
    print("\n" + summary_text)

    output = {
        "samples": [{"sid": sid, "lang": lang, "text": text, "chars": char_count(text)}
                    for sid, lang, text in SAMPLES],
        "per_tokenizer": results,
        "summary_table": rho_table,
    }
    Path("/tmp/fertility_results.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8")
    Path("/tmp/fertility_summary.txt").write_text(summary_text, encoding="utf-8")
    print("\n结果已保存：")
    print("  /tmp/fertility_results.json")
    print("  /tmp/fertility_summary.txt")


if __name__ == "__main__":
    main()
