# Omni 多模态评测套件

这是当前 Omni 全量评测的交接文档。代码负责下载同一套数据、跑推理、打分。失败样本不计入分母，也不记成 0 分。

## 评测范围

| 能力 | Bench | 设定 | 主指标 |
| --- | --- | --- | --- |
| 文本理解 | MMLU-ProX | 0-shot 只答选项；官方 5-shot CoT；5-shot 只答选项对照 | 准确率 |
| 文本翻译 | WMT24++ | 英语到其他语言，跳过 `is_bad_source` | sacreBLEU、chrF、COMET、MetricX-24 |
| 图像理解 | EXAMS-V | 看图答题，语言以 parquet 的 `language` 为准 | 准确率 |
| 图像翻译 | MMTIT | 图中文字译到英语或中文 | sacreBLEU、chrF、COMET、MetricX-24 |
| 语音识别语种 | FLEURS LID | `full` 保持原来的 8 语；`dash` 是看板 32 语名称匹配 | 准确率 |
| 语音识别 | FLEURS ASR | 看板交集 32 语 | WER / CER |
| 语音翻译 | FLEURS S2TT | 历史 4 向，加上 xx-en / en-xx / xx-zh | sacreBLEU、chrF、COMET、MetricX-24 |
| 中文语音 | SEA | `asr_zh_full` | chrF、CER |
| 音频理解 | MMAU-Pro | 英文选择题 | 准确率 |
| 语音合成 | ZTTS2-Eval mini | 只评可懂度 | WER / CER |

FLEURS 没有闽南语、客家话、维吾尔语、藏语、壮语、土库曼语。这套代码不包含 FLEURS 检索或 S2ST。

当前看板语言：

- MMLU-ProX：英语、中文、西班牙语、法语、德语、日语、阿拉伯语、俄语、葡萄牙语、意大利语、越南语、印地语、泰语、印度尼西亚语、孟加拉语、乌尔都语。每种语言测试集 11759 条。
- WMT24++：`en-zh_CN` 到 `en-ur_PK` 共 19 个方向。每个方向原始 998 条，去掉坏源句后 960 条。`en-zh_TW` 不进当前看板。
- EXAMS-V 看板语言：英语、中文、西班牙语、德语、阿拉伯语、意大利语、乌尔都语、哈萨克语。

## 目录

```text
scripts/bootstrap.sh          建环境、下指标模型、下评测数据
scripts/fetch_data.py         下载并落盘 jsonl
scripts/check_counts.py       核对 data/expected_counts.json
scripts/download_models.py    下载模型权重
scripts/download_metrics.py   下载 COMET 和 MetricX-24
scripts/run_suite.py          单模型按任务排队
scripts/run_campaign.py       多模型 0-shot 全评
scripts/run_pool.py           多卡补位，含 5-shot
scripts/infer_text.py         文本 0-shot
scripts/infer_mm.py           图像 / 语音
scripts/infer_tts.py          语音合成
scripts/infer_mmlu_5shot.py   官方 5-shot CoT
scripts/infer_mmlu_5shot_letter.py  5-shot 只答选项
scripts/score_text.py         准确率、sacreBLEU、chrF
scripts/score_asr.py          WER / CER
scripts/score_mt.py           COMET、MetricX-24
scripts/score_watch.py        切片齐了再打翻译分
registry.json                 模型和任务登记
```

推理结果写到 `runs/{task}/{model}/{config}_shard{N}.jsonl`。已完成的 `qid` 会跳过，可以断点续跑。

## 环境

需要 Python 3.10+、CUDA GPU、以及能访问 Hugging Face 或镜像的网络。

```bash
export MM_EVAL_ROOT="$PWD"
export MM_EVAL_DATA="$PWD/data_local"
export HF_HOME="$PWD/.hf"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export MM_EVAL_GPUS="0"
bash scripts/bootstrap.sh
```

常用变量：

| 变量 | 作用 |
| --- | --- |
| `MM_EVAL_ROOT` | 代码和 `runs/` 根目录 |
| `MM_EVAL_DATA` | 准备好的 jsonl 和音频 / 图片 |
| `MM_EVAL_PYTHON` | 推理 Python |
| `MM_EVAL_METRIC_PYTHON` | 打分 Python。COMET 需要 transformers 4.x，推理环境通常是 5.x，所以单独建环境 |
| `MM_EVAL_GPUS` | 可用 GPU 编号，一张卡一个进程 |
| `HF_HOME` | Hugging Face 缓存 |
| `HF_ENDPOINT` | 默认 `https://hf-mirror.com`。能直接访问官网时改成 `https://huggingface.co` |

当前 8 卡机器上，如果存在 `/root/data-tmp/hongliangli/miniconda3/envs/coh-agent`，`bootstrap.sh` 会复用它，并把 conda site-packages 放到 `PYTHONPATH`。这台机器上用户目录里的 torch 是 CPU 版，必须设 `PYTHONNOUSERSITE=1`。打分环境是 `/root/data-tmp/hongliangli/mm_eval_metrics`。

依赖见 `requirements-eval.txt` 和 `requirements-metrics.txt`。TTS 打分还需要本机已安装 `faster-whisper`。

## 下载数据集

国内机器优先走镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
python scripts/fetch_data.py
python scripts/check_counts.py
```

`fetch_data.py` 会打印每个数据集的官网地址和镜像地址，然后下载并生成 jsonl。已经下好的文件不会重下。

| 数据 | 官网 | 镜像 |
| --- | --- | --- |
| WMT24++ | https://huggingface.co/datasets/google/wmt24pp | https://hf-mirror.com/datasets/google/wmt24pp |
| MMLU-ProX | https://huggingface.co/datasets/li-lab/MMLU-ProX | https://hf-mirror.com/datasets/li-lab/MMLU-ProX |
| EXAMS-V | https://huggingface.co/datasets/MBZUAI/EXAMS-V | https://hf-mirror.com/datasets/MBZUAI/EXAMS-V |
| MMTIT | https://huggingface.co/datasets/VirtualLUO/MMTIT_Bench | https://hf-mirror.com/datasets/VirtualLUO/MMTIT_Bench |
| MMAU-Pro | https://huggingface.co/datasets/gamma-lab-umd/MMAU-Pro | https://hf-mirror.com/datasets/gamma-lab-umd/MMAU-Pro |
| ZTTS2-Eval mini | https://huggingface.co/datasets/hf-audio/ztts2_eval_mini | https://hf-mirror.com/datasets/hf-audio/ztts2_eval_mini |
| SEA ASR | https://huggingface.co/datasets/MERaLiON/sea_audiobench_datasets_ASR | https://hf-mirror.com/datasets/MERaLiON/sea_audiobench_datasets_ASR |
| FLEURS | https://huggingface.co/datasets/google/fleurs | https://hf-mirror.com/datasets/google/fleurs |

打分模型：

| 模型 | 官网 | 镜像 |
| --- | --- | --- |
| COMET | https://huggingface.co/Unbabel/wmt22-comet-da | https://hf-mirror.com/Unbabel/wmt22-comet-da |
| MetricX-24 | https://huggingface.co/google/metricx-24-hybrid-xl-v2p6 | https://hf-mirror.com/google/metricx-24-hybrid-xl-v2p6 |
| MetricX tokenizer | https://huggingface.co/google/mt5-xl | https://hf-mirror.com/google/mt5-xl |

如果镜像临时失败，把 `HF_ENDPOINT` 改回 `https://huggingface.co` 再跑一次。`HF_HUB_DISABLE_XET=1` 用来避开部分镜像对 Xet 下载的兼容问题。

准备后的关键条数在 `data/expected_counts.json`。`check_counts.py` 对不上，说明新机器没有重建出同一份切片。MMLU-ProX 条数从 parquet 读取，WMT24++ 打分条数按去掉 `is_bad_source` 后计算。

FLEURS 只拉本套件用到的 32 个 test config，不拉完整 102 语。`fleurs_slu/full.jsonl` 仍是原来的 8 语 LID，共 5891 行，其中独立 `qid` 更少，打分按独立 `qid` 的最后一次写入计算。看板 LID 用 `fleurs_slu/dash.jsonl`，不要拿 `full` 去填 32 语看板。

## 下载模型

`registry.json` 里登记了候选模型。当前全评实际跑过的是：

- `qwen2.5-omni-3b`
- `qwen2.5-omni-7b`
- `lfm3-omni-2b`
- `edgein-omni-2b`
- `minicpm-o-4.5`
- `qwen3-omni`

```bash
export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_models.py
```

脚本先试 ModelScope，失败再走当前 `HF_ENDPOINT`。本地已有 `config.json` 的目录会跳过。权重默认放到 `models/{model_id}`。如果 `registry.json` 里写了 `local`，就用那个路径。

模型页面：

- https://huggingface.co/Qwen/Qwen2.5-Omni-3B
- https://huggingface.co/Qwen/Qwen2.5-Omni-7B
- https://huggingface.co/LiquidAI/LFM3-Omni-2B
- https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B
- https://huggingface.co/openbmb/MiniCPM-o-4_5
- https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct

镜像把上面地址里的 `huggingface.co` 换成 `hf-mirror.com` 即可。

## 推理

解码一律贪心：`do_sample=False`。MiniCPM 使用 `num_beams=1`、`enable_thinking=False`。

单模型：

```bash
export CUDA_VISIBLE_DEVICES=0
python scripts/run_suite.py \
  --model-id qwen2.5-omni-3b \
  --model-path /path/to/Qwen2.5-Omni-3B \
  --family qwen2.5-omni \
  --nshards 1
```

多模型 0-shot：

```bash
python scripts/run_campaign.py \
  --models qwen2.5-omni-3b lfm3-omni-2b edgein-omni-2b qwen2.5-omni-7b minicpm-o-4.5 \
  --old --new
```

后台挂起：

```bash
bash scripts/hang_campaign.sh
```

多卡补位，包含官方 5-shot 和 5-shot 只答选项：

```bash
python scripts/run_pool.py --adopt
```

`run_pool.py` 默认 GPU 列表是 `1,4,5,6,7`，这是当前机器给 GPU 0 留空、GPU 2-3 给 Qwen3-Omni 服务用的配置。换机器时改 `MM_EVAL_GPUS`，并按需要改脚本里的 GPU 注释。不要停其他用户的进程。

三种 MMLU-ProX 设定不要混用：

1. 0-shot：`infer_text.py`，提示只答选项字母，`max_new=128`，抽取用 `extract_choice.py`。
2. 官方 5-shot CoT：`infer_mmlu_5shot.py`，提示和抽取跟 EleutherAI lm-evaluation-harness 的 `mmlu_prox` 一致，`max_new=2048`。抽取是严格后缀正则，取第一次匹配。抽不出记为未命中，不算失败。
3. 5-shot 只答选项：`infer_mmlu_5shot_letter.py`，few-shot 例子与官方 5-shot 相同，但要求只输出字母，`max_new=128`，抽取用 `extract_choice.py`。这是对照设定，默认不写进官方 5-shot 看板行。

官方 5-shot 日语正则要求 `です` 前面有空格。俄语官方前缀是 `Ответ -`。格式稍有不同时，官方抽取会得到空字符串。

## 打分

```bash
python scripts/score_text.py "$MM_EVAL_ROOT/runs/mmlu_prox"
python scripts/score_asr.py --help
"$MM_EVAL_METRIC_PYTHON" scripts/score_mt.py \
  --runs "$MM_EVAL_ROOT/runs" \
  --task wmt24pp \
  --metrics bleu,chrf,comet,metricx \
  --out "$MM_EVAL_ROOT/metrics/wmt24pp.json"
```

规则：

- 失败行不进分母。
- 选择题准确率 = 命中数 / 成功推理数 * 100。
- 翻译主分数是 sacreBLEU、sacreBLEU chrF、COMET、MetricX-24。本地逐句 chrF 只作对照。
- 中文目标用 sacreBLEU `tokenize=zh`，其他语言用 `13a`。
- COMET 按 0-100 记录，越高越好。
- MetricX-24 是 0 到 25 的错误分，越低越好。
- 一个翻译切片要等全部应有行都在，才打 COMET / MetricX。
- 分数文件需要 `n` 达到预期、`err=0`、`source_missing=0` 才能写入正式结果。

`score_mt.py` 的输出是列表，正式汇总在 `list[0]`。

## 交接时注意

- 不要把这套评测和 `omni_bench`、其他项目目录混在一起。
- 不要覆盖已经填好的看板分数。
- 官方 5-shot 只在整语言切片完整且抽取复核一致后汇总。
- 5-shot 只答选项是对照实验，除非明确要求，不要另开看板行。
- `registry.json` 里还有未纳入当前全评的候选模型，下载前先确认是否真的要跑。

---

# Omni Multimodal Evaluation Suite

This is the handover note for the current full Omni evaluation. The code downloads the same datasets, runs inference, and scores the outputs. Failed items stay out of the denominator. They are not scored as zero.

## Scope

| Capability | Bench | Setup | Main metrics |
| --- | --- | --- | --- |
| Text understanding | MMLU-ProX | 0-shot letter only; official 5-shot CoT; 5-shot letter-only control | Accuracy |
| Text translation | WMT24++ | English to other languages, skip `is_bad_source` | sacreBLEU, chrF, COMET, MetricX-24 |
| Image understanding | EXAMS-V | Exam questions over images; language comes from the parquet `language` field | Accuracy |
| Image translation | MMTIT | Visible text to English or Chinese | sacreBLEU, chrF, COMET, MetricX-24 |
| Spoken LID | FLEURS LID | `full` stays the old 8-way set; `dash` is 32-way name match | Accuracy |
| Speech recognition | FLEURS ASR | 32-language dashboard intersection | WER / CER |
| Speech translation | FLEURS S2TT | Historical 4 directions, plus xx-en / en-xx / xx-zh | sacreBLEU, chrF, COMET, MetricX-24 |
| Chinese speech | SEA | `asr_zh_full` | chrF, CER |
| Audio understanding | MMAU-Pro | English multiple choice | Accuracy |
| Speech synthesis | ZTTS2-Eval mini | Intelligibility only | WER / CER |

FLEURS does not cover Minnan, Hakka, Uyghur, Tibetan, Zhuang, or Turkmen. This suite does not include FLEURS retrieval or S2ST.

Dashboard languages:

- MMLU-ProX: English, Chinese, Spanish, French, German, Japanese, Arabic, Russian, Portuguese, Italian, Vietnamese, Hindi, Thai, Indonesian, Bengali, Urdu. Each test split has 11759 items.
- WMT24++: 19 directions from `en-zh_CN` through `en-ur_PK`. Each direction has 998 raw rows and 960 rows after dropping bad sources. `en-zh_TW` is not on the current dashboard.
- EXAMS-V dashboard languages: English, Chinese, Spanish, German, Arabic, Italian, Urdu, Kazakh.

## Layout

```text
scripts/bootstrap.sh          create envs, download metric models and eval data
scripts/fetch_data.py         download datasets and write jsonl
scripts/check_counts.py       compare against data/expected_counts.json
scripts/download_models.py    download model weights
scripts/download_metrics.py   download COMET and MetricX-24
scripts/run_suite.py          queue one model across tasks
scripts/run_campaign.py       multi-model 0-shot campaign
scripts/run_pool.py           keep GPUs busy, including 5-shot
scripts/infer_text.py         text 0-shot
scripts/infer_mm.py           image / speech
scripts/infer_tts.py          speech synthesis
scripts/infer_mmlu_5shot.py   official 5-shot CoT
scripts/infer_mmlu_5shot_letter.py  5-shot letter-only control
scripts/score_text.py         accuracy, sacreBLEU, chrF
scripts/score_asr.py          WER / CER
scripts/score_mt.py           COMET and MetricX-24
scripts/score_watch.py        score a translation slice only after it is complete
registry.json                 model and task registry
```

Outputs go to `runs/{task}/{model}/{config}_shard{N}.jsonl`. Finished `qid`s are skipped, so a job can resume.

## Environment

You need Python 3.10+, a CUDA GPU, and network access to Hugging Face or the mirror.

```bash
export MM_EVAL_ROOT="$PWD"
export MM_EVAL_DATA="$PWD/data_local"
export HF_HOME="$PWD/.hf"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export MM_EVAL_GPUS="0"
bash scripts/bootstrap.sh
```

| Variable | Meaning |
| --- | --- |
| `MM_EVAL_ROOT` | Code and `runs/` root |
| `MM_EVAL_DATA` | Prepared jsonl plus audio / images |
| `MM_EVAL_PYTHON` | Inference Python |
| `MM_EVAL_METRIC_PYTHON` | Scoring Python. COMET needs transformers 4.x, while current Omni inference usually uses 5.x, so scoring stays in a separate env |
| `MM_EVAL_GPUS` | GPU ids, one process per GPU |
| `HF_HOME` | Hugging Face cache |
| `HF_ENDPOINT` | Defaults to `https://hf-mirror.com`. Set `https://huggingface.co` when the official Hub is reachable |

On the current 8-GPU machine, `bootstrap.sh` reuses `/root/data-tmp/hongliangli/miniconda3/envs/coh-agent` when that interpreter exists, and puts conda site-packages on `PYTHONPATH`. The user-local torch there is CPU-only, so `PYTHONNOUSERSITE=1` is required. The scoring env is `/root/data-tmp/hongliangli/mm_eval_metrics`.

See `requirements-eval.txt` and `requirements-metrics.txt`. TTS scoring also needs a local `faster-whisper` install.

## Download datasets

On a machine in mainland China, use the mirror first:

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
python scripts/fetch_data.py
python scripts/check_counts.py
```

`fetch_data.py` prints the official and mirror URLs, downloads the sets, and writes jsonl. Existing files are left in place.

| Dataset | Official | Mirror |
| --- | --- | --- |
| WMT24++ | https://huggingface.co/datasets/google/wmt24pp | https://hf-mirror.com/datasets/google/wmt24pp |
| MMLU-ProX | https://huggingface.co/datasets/li-lab/MMLU-ProX | https://hf-mirror.com/datasets/li-lab/MMLU-ProX |
| EXAMS-V | https://huggingface.co/datasets/MBZUAI/EXAMS-V | https://hf-mirror.com/datasets/MBZUAI/EXAMS-V |
| MMTIT | https://huggingface.co/datasets/VirtualLUO/MMTIT_Bench | https://hf-mirror.com/datasets/VirtualLUO/MMTIT_Bench |
| MMAU-Pro | https://huggingface.co/datasets/gamma-lab-umd/MMAU-Pro | https://hf-mirror.com/datasets/gamma-lab-umd/MMAU-Pro |
| ZTTS2-Eval mini | https://huggingface.co/datasets/hf-audio/ztts2_eval_mini | https://hf-mirror.com/datasets/hf-audio/ztts2_eval_mini |
| SEA ASR | https://huggingface.co/datasets/MERaLiON/sea_audiobench_datasets_ASR | https://hf-mirror.com/datasets/MERaLiON/sea_audiobench_datasets_ASR |
| FLEURS | https://huggingface.co/datasets/google/fleurs | https://hf-mirror.com/datasets/google/fleurs |

Scoring models:

| Model | Official | Mirror |
| --- | --- | --- |
| COMET | https://huggingface.co/Unbabel/wmt22-comet-da | https://hf-mirror.com/Unbabel/wmt22-comet-da |
| MetricX-24 | https://huggingface.co/google/metricx-24-hybrid-xl-v2p6 | https://hf-mirror.com/google/metricx-24-hybrid-xl-v2p6 |
| MetricX tokenizer | https://huggingface.co/google/mt5-xl | https://hf-mirror.com/google/mt5-xl |

If the mirror fails, set `HF_ENDPOINT=https://huggingface.co` and rerun. `HF_HUB_DISABLE_XET=1` avoids Xet download issues on some mirrors.

Locked slice sizes are in `data/expected_counts.json`. A mismatch from `check_counts.py` means the new machine did not rebuild the same slice. MMLU-ProX counts come from parquet. WMT24++ scoring counts drop `is_bad_source`.

FLEURS download is limited to the 32 test configs used here, not the full 102-language dump. `fleurs_slu/full.jsonl` is still the old 8-way LID file with 5891 lines and fewer unique `qid`s. Score unique last writes. Dashboard LID uses `fleurs_slu/dash.jsonl`. Do not fill the 32-way dashboard from `full`.

## Download models

`registry.json` lists candidate models. The current full eval actually ran:

- `qwen2.5-omni-3b`
- `qwen2.5-omni-7b`
- `lfm3-omni-2b`
- `edgein-omni-2b`
- `minicpm-o-4.5`
- `qwen3-omni`

```bash
export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_models.py
```

The script tries ModelScope first, then the current `HF_ENDPOINT`. A directory that already has `config.json` is skipped. Weights default to `models/{model_id}`. If `registry.json` sets `local`, that path is used.

Model pages:

- https://huggingface.co/Qwen/Qwen2.5-Omni-3B
- https://huggingface.co/Qwen/Qwen2.5-Omni-7B
- https://huggingface.co/LiquidAI/LFM3-Omni-2B
- https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B
- https://huggingface.co/openbmb/MiniCPM-o-4_5
- https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct

For the mirror, replace `huggingface.co` with `hf-mirror.com`.

## Inference

Decoding is greedy: `do_sample=False`. MiniCPM uses `num_beams=1` and `enable_thinking=False`.

One model:

```bash
export CUDA_VISIBLE_DEVICES=0
python scripts/run_suite.py \
  --model-id qwen2.5-omni-3b \
  --model-path /path/to/Qwen2.5-Omni-3B \
  --family qwen2.5-omni \
  --nshards 1
```

Multi-model 0-shot:

```bash
python scripts/run_campaign.py \
  --models qwen2.5-omni-3b lfm3-omni-2b edgein-omni-2b qwen2.5-omni-7b minicpm-o-4.5 \
  --old --new
```

Detach from the login session:

```bash
bash scripts/hang_campaign.sh
```

Keep GPUs busy, including official 5-shot and the letter-only control:

```bash
python scripts/run_pool.py --adopt
```

`run_pool.py` defaults to GPUs `1,4,5,6,7`. That matches the current machine, where GPU 0 stays free and GPUs 2-3 serve Qwen3-Omni. On another machine, set `MM_EVAL_GPUS` and edit the GPU comment in the script if needed. Do not stop other users' processes.

Do not mix the three MMLU-ProX setups:

1. 0-shot: `infer_text.py`, letter-only prompt, `max_new=128`, `extract_choice.py`.
2. Official 5-shot CoT: `infer_mmlu_5shot.py`, prompts and extraction follow EleutherAI lm-evaluation-harness `mmlu_prox`, `max_new=2048`. Extraction is a strict suffix regex and keeps the first match. An empty extract is a miss, not a failure.
3. 5-shot letter-only: `infer_mmlu_5shot_letter.py`, same few-shot examples as official 5-shot, letter-only reply, `max_new=128`, `extract_choice.py`. This is a control and is not written to the official 5-shot dashboard row by default.

The official Japanese regex requires a space before `です`. The official Russian prefix is `Ответ -`. A slightly different answer format becomes an empty extract.

## Scoring

```bash
python scripts/score_text.py "$MM_EVAL_ROOT/runs/mmlu_prox"
python scripts/score_asr.py --help
"$MM_EVAL_METRIC_PYTHON" scripts/score_mt.py \
  --runs "$MM_EVAL_ROOT/runs" \
  --task wmt24pp \
  --metrics bleu,chrf,comet,metricx \
  --out "$MM_EVAL_ROOT/metrics/wmt24pp.json"
```

Rules:

- Failed rows stay out of the denominator.
- Multiple-choice accuracy is hits / successful inferences * 100.
- Translation reports sacreBLEU, sacreBLEU chrF, COMET, and MetricX-24. Local sentence chrF is only a secondary check.
- Chinese targets use sacreBLEU `tokenize=zh`. Other languages use `13a`.
- COMET is stored on a 0-100 scale. Higher is better.
- MetricX-24 is an error score from 0 to 25. Lower is better.
- COMET / MetricX run only after every expected line of a translation slice is present.
- A score file is usable only when `n` matches the expected size, `err=0`, and `source_missing=0`.

`score_mt.py` writes a list. The aggregate record is `list[0]`.

## Handover notes

- Keep this suite separate from `omni_bench` and other project trees.
- Do not overwrite dashboard cells that are already filled.
- Summarize official 5-shot only after a full language slice is complete and the stored letter matches a fresh official extract.
- The 5-shot letter-only run is a control. Do not add a dashboard row unless asked.
- `registry.json` still lists candidate models that are not in the current full eval. Confirm before downloading or running them.
