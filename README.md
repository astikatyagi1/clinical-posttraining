# Clinical post-training: LoRA SFT → DPO → GRPO on PubMedQA

Post-training a small open-weight model (Qwen2.5-1.5B-Instruct) to answer biomedical research questions from PubMed abstracts, then measuring what each stage actually changes.

> **Status: in progress.** The full pipeline is implemented, unit-tested, and smoke-tested end to end on a tiny model. Full training runs on BU's SCC GPU cluster are underway; results will be added below as each stage finishes.

The task: given an abstract and a research question ("Do statins reduce mortality in…?"), the model writes a short rationale and ends with `Answer: yes`, `Answer: no`, or `Answer: maybe`. Because every question has an expert label, correctness can be **checked rather than judged**, which makes it a clean setting for verifiable-reward training.

## Pipeline

```
PubMedQA ──► leakage-safe splits ──► baseline eval
                                         │
                       LoRA SFT  ◄───────┘   (stage 1: learn the format and the task)
                           │
          sample k answers per question, verify against gold
                           │
             on-policy preference pairs ──► DPO   (stage 2: prefer correct over incorrect answers)
                           │
                         GRPO with verifiable rewards  (stage 3: RL on correctness + format)
                           │
             eval every stage on the same 500 held-out questions
                 accuracy · macro-F1 · format adherence · calibration (ECE)
                 95% bootstrap CIs · paired bootstrap tests vs baseline
```

| Stage | Script | What it does |
|---|---|---|
| Data | `cpt.prepare_data` | 500 test / 50 dev from the expert-labelled set; train = remaining 450 expert questions (upsampled) + a class-balanced sample of the auto-labelled set. Any PubMed ID in test/dev is removed from training, with an assertion. |
| Baseline | `cpt.evaluate` | Greedy generation, answer parsing, metrics with CIs; direct-answer probabilities for calibration. |
| SFT | `cpt.train_sft` | LoRA (or QLoRA with `--load-in-4bit`) on prompt–completion pairs, loss on the answer only. |
| Preferences | `cpt.build_preferences` | SFT model samples *k* answers per question; the verifier labels them; pairs are correct vs. incorrect from the model's own outputs. Questions it always gets right are skipped. |
| DPO | `cpt.train_dpo` | Fresh LoRA adapter on the merged SFT model; the frozen SFT model is the reference policy. |
| GRPO | `cpt.train_grpo` | RL with two rule-based rewards (correct label, clean answer line) and a KL penalty to the SFT model. |
| Compare | `cpt.compare` | Results table and paired bootstrap tests on identical questions. |

## Results

> Fill in after running. Do not edit numbers by hand: paste `results/comparison_test.md`.

| Run | Accuracy (95% CI) | Macro-F1 | Format adherence | ECE |
|---|---|---|---|---|
| Base (zero-shot) | | | | |
| + LoRA SFT | | | | |
| + DPO | | | | |
| + GRPO | | | | |

## Running it

**Colab:** open `notebooks/colab_quickstart.ipynb` (T4 is enough for the 0.5B model).

**Locally / BU SCC:**

```bash
pip install -e .
bash scripts/run_pipeline.sh Qwen/Qwen2.5-1.5B-Instruct   # full pipeline
SKIP_GRPO=1 bash scripts/run_pipeline.sh                   # skip the slowest stage
qsub scripts/scc_job.sh                                    # BU SCC batch job (edit project name first)
```

Each stage can also be run on its own; every script has `--help`.

**Tests** (no GPU needed):

```bash
pytest                                   # verifier unit tests
python tests/make_tiny.py /tmp/smoke     # tiny random model + fake data for an offline end-to-end run
```

## Design choices

- **Held-out set is expert-labelled only.** The auto-labelled PubMedQA subset is noisy and has no "maybe" class, so it is used for training only.
- **Leakage check.** Test/dev PubMed IDs are filtered out of every training source, and the split script fails if any slip through.
- **On-policy preferences.** DPO pairs come from the SFT model's own samples, so the rejected answers are mistakes this model actually makes, not synthetic ones.
- **Verifiable rewards, not a learned reward model.** The reward is a regex check against the expert label, which removes reward-model error but invites reward hacking; format adherence and the answer distribution are tracked to catch it (for example, a model that always answers "yes").
- **Uncertainty on every number.** With 500 test questions, a 2-point difference can be noise, so improvements are reported with paired bootstrap CIs.

## Limitations

- PubMedQA is about research abstracts, not patient records; no PHI is involved.
- Small models and modest compute; the absolute numbers are not state of the art.
- The rationale is not scored for faithfulness; only the final label is verified.

## Data and model licences

PubMedQA (Jin et al., 2019, MIT licence) · Qwen2.5 (Apache 2.0).
