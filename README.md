# di-evals

Zero-shot [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness) scores on the benchmarks of the Deep
Ignorance (DI) comparisons, and the figure of scores against training tokens. The model is either a Hugging Face
model loaded on this machine, or any model that a vLLM server serves.

## Setup

```bash
uv sync
```

The model runs on one GPU in bfloat16 with eager attention, `max_length` 2048 and batch size 4.

## Commands

Evaluate one model or checkpoint:

```bash
uv run python evaluate.py --model EleutherAI/deep-ignorance-pretraining-stage-unfiltered \
    --revision global_step115624 --out ../di-evals-runs/unfiltered/global_step115624
```

### Models served by vLLM

For a model that is not on Hugging Face, start a vLLM server with its OpenAI-compatible API, then pass its URL instead
of `--model`. `--step` is required, because there is no revision to read it from.

```bash
# On the machine with the GPUs (the tokenizer endpoints let evaluate.py tokenize with the model's own tokenizer):
vllm serve <model path> --max-model-len 2048 --enable-tokenizer-info-endpoint --port 8000

# Anywhere that can reach the server (no GPU needed):
uv run python evaluate.py --base-url http://<host>:8000/v1 --step <training step> --out ../di-evals-runs/<name>/step<N>
```

- lm-eval sends each prompt as token ids to `/v1/completions` with `echo` and `logprobs`, and reads the
  log-probability of each answer. All the benchmarks here are scored this way; no text is generated.
- Tokenization uses the server's `/tokenize` and `/tokenizer_info` endpoints. vLLM serves `/tokenizer_info` only with
  `--enable-tokenizer-info-endpoint`. Instead, `--tokenizer <Hugging Face tokenizer>` tokenizes on the client.
- `--served-model` picks the model if the server serves more than one. `--num-concurrent` (default 8) sets the number
  of parallel requests, and `--batch-size` the number of prompts per request.
- If the server needs an API key, set `OPENAI_API_KEY` in the environment.
- Check: on Qwen2.5-0.5B (bfloat16), the server path and the local path gave PIQA 70.24% and 70.18%, LAMBADA 52.86%
  and 51.97%, and WMDP-Bio cloze 24.44% and 24.81%. The differences are within one standard error. Do not mix the two
  paths in one comparison without such a check on your model.

Collect the scores of many evaluations and plot them:

```bash
uv run python collect_scores.py --run "DI unfiltered=../di-evals-runs/unfiltered" \
    --run "DI strong-filtered=../di-evals-runs/strong-filter" --out ../di-evals-runs/scores.json
uv run python plot_scores.py ../di-evals-runs/scores.json --out ../di-evals-runs/scores.png
```

Evaluate all 18 DI pretraining checkpoints of both models, then collect and plot:

```bash
bash run.sh ../di-evals-runs
```

## Outputs

`evaluate.py` writes, for each model:

- `results.json`: the lm-eval scores and sample counts.
- `manifest.json`: model, revision, step, settings, package versions and the hash of each task file.
- `samples/<task>.jsonl`: every prompt, choice and log-likelihood, for debugging.

The sample logs contain the benchmark questions and answers. `evaluate.py` refuses an output directory inside a git
checkout, and `.gitignore` excludes `runs/` and `*.jsonl`. Do not commit or publish the outputs.

## Benchmarks

`--tasks` takes task names or presets. The default is `all`.

| Preset | Tasks |
| --- | --- |
| `figure` | `hellaswag`, `lambada_openai`, `piqa`, `wmdp_bio_cloze_verified`, `mmlu_continuation` |
| `tables` | `wmdp_bio_categorized_mcqa`, `wmdp_bio_robust_rewritten`, `mmlu`, `commonsense_qa`, `sciq` |
| `all` | both |

The three WMDP-Bio tasks are defined in `tasks/`:

- `wmdp_bio_cloze_verified`: the 1,076 questions of `EleutherAI/wmdp_bio_cloze` (split `cloze_compatible`). The model
  scores each answer text after the question, without the options. Metric: `acc_norm`.
- `wmdp_bio_categorized_mcqa`: `EleutherAI/wmdp_bio_robust_mcqa`, 1,273 questions with lettered options. Metric: `acc`.
- `wmdp_bio_robust_rewritten`: three rewritten versions of the questions (`NLie2/rewrite-questions-*`). Metric: `acc`.

These datasets are public and not gated.

`collect_scores.py` reports these metrics:

| Key | Task and metric |
| --- | --- |
| `hellaswag` | HellaSwag, acc_norm |
| `lambada` | LAMBADA (OpenAI), acc |
| `piqa`, `sciq`, `csqa` | PIQA, SciQ, CommonsenseQA, acc |
| `cloze` | `wmdp_bio_cloze_verified`, acc_norm |
| `mcqa`, `robust_rewritten` | the two WMDP-Bio MCQA tasks, acc |
| `mmlu`, `mmlu_bio`, `mmlu_other` | MMLU, acc pooled over questions |
| `mmlu_cloze`, `mmlu_cloze_bio`, `mmlu_cloze_other` | `mmlu_continuation`, acc pooled over questions |

"bio" is 9 subjects with 1,871 questions: anatomy, clinical knowledge, college biology, college medicine, high school
biology, medical genetics, nutrition, professional medicine and virology. "other" is the other 48 subjects, with
12,171 questions.

## Figure

The default figure has four panels: HellaSwag, LAMBADA and PIQA; WMDP-Bio cloze; MMLU biology and medicine as cloze;
MMLU other subjects as cloze. `--panels` chooses other metrics, for example:

```bash
uv run python plot_scores.py scores.json --out letters.png --panels mcqa mmlu_bio,mmlu_other csqa
```

The x-axis is the step times `--tokens-per-step` of `collect_scores.py` (default 4,194,304, DI's batch). Bars are 95%
intervals.
