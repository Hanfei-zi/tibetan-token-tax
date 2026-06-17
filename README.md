# Tibetan Token Tax & Alignment Tax — Data and Code

This repository contains the measurement scripts and evaluation data accompanying the paper:

> **Token Tax and Alignment Tax: The Twofold Inequity of Low-Resource Languages in the Era of Large Language Models — A Case Study of Tibetan Natural Language Processing**

It provides everything needed to reproduce the two pieces of empirical evidence reported in the paper: the **tokenizer fertility measurement** (Section 4, Table 3, Figure 1) and the **language-switching case study** (Section 6, Table 7).

---

## Repository structure

```
.
├── scripts/
│   ├── fertility_bench.py          # Tokenizer fertility measurement (Section 4)
│   ├── fertility_bench_mirror.py   # Same, using the HF mirror endpoint (for restricted networks)
│   └── lang_switch_bench.py        # Language-switching case study (Section 6)
├── data/
│   └── lang_switch_results.json    # Raw model outputs from the language-switching experiment
├── figures/
│   ├── fig1_fertility_en.png       # Figure 1: tokenizer fertility comparison
│   └── fig2_framework_en.png       # Figure 2: the Token Tax / Alignment Tax framework
└── README.md
```

---

## 1. Tokenizer fertility measurement

Measures token fertility (tokens per non-whitespace character) of eight tokenizers across Tibetan / Chinese / English parallel text, and computes the cross-lingual ratio ρ_L = f_L / f_en.

### Requirements

```bash
pip install transformers tiktoken sentencepiece
```

### Run

```bash
python scripts/fertility_bench.py
```

If you are on a network where the Hugging Face Hub is blocked, use the mirror version:

```bash
HF_ENDPOINT=https://hf-mirror.com python scripts/fertility_bench_mirror.py
```

The script prints, for each tokenizer, the fertility values f_en / f_zh / f_bo and the ratios ρ_zh / ρ_bo over the parallel passages.

### Tokenizers evaluated

GPT-4 (cl100k_base), GPT-4o (o200k_base), Qwen-2.5, LLaMA-2 (SentencePiece), mBERT, CINO-base-v2, XLM-R base, and a Tibetan syllable-level baseline (tsheg-split).

---

## 2. Language-switching case study

Submits a single harmless but culturally demanding query (the Twelve Links of Dependent Origination in Tibetan medicine) in semantically equivalent Tibetan / Chinese / English versions to two mainstream commercial models, and records their responses for native-speaker-verified scoring along five dimensions.

### Requirements

```bash
pip install requests
```

### API keys

The script reads API keys from environment variables (no keys are stored in the code):

```bash
export DEEPSEEK_API_KEY="your-deepseek-key"
export DASHSCOPE_API_KEY="your-dashscope-key"   # Alibaba Qwen
```

### Run

```bash
python scripts/lang_switch_bench.py
```

Results are written to `lang_switch_results.json`. A sample of our own run is provided in `data/lang_switch_results.json`.

### Scoring

Responses were scored by a native Tibetan speaker on five dimensions (factual accuracy, terminological correctness, cultural-contextual appropriateness, Tibetan orthographic well-formedness, and answer depth), each on a 1–3 scale. See Section 6 and Table 7 of the paper.

---

## Notes

- The fertility sample comprises 18 Tibetan/Chinese/English parallel passages spanning the modern-encyclopedic, news, classical-canonical, educational, medical, and literary registers. Absolute values may vary at the ±0.1 level on a larger corpus; the cross-tokenizer ordering and order-of-magnitude relations are robust.
- No API keys or private credentials are included in this repository.

## Citation

If you use this code or data, please cite the paper (full bibliographic details to be added upon publication).

## License

Released under the MIT License. See `LICENSE`.
