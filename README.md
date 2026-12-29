# MM_Audio_Qwen2Audio (S validation failed - help wanted)

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `semantics.text_language` |
| Learning paradigm (method) | multi-stage (original training; inference only here) |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **fail** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

> **Input check:** the answers in this test were strongly biased, so the input path was checked separately. The sound does reach the model (the next-token logits change by about 11 between a sound and silence), but with other orders of the options it named the right sound in only 4 of 9 cases, and its choice followed the wording of the question. The result above is kept: it is the outcome of a test fixed before the run, and says little about other uses of the model.

> **Status: S validation failed.** In our short first-pass check this model did not converge, or did not beat
> the trivial reference below. The code and the result are published so that the attempt is visible; this is
> not yet a working reference implementation.

## What failed

- Verdict: **fail** - not above 0.45
- accuracy (3 synthetic sound classes): **0.3333** (reference: 0.3333)
- Our setup is a small, simplified benchmark with a fixed budget and no tuning (see the docstring of the
  script in `code/`), so the cause may be our simplification rather than the method.

## Help wanted: making it converge

Have you trained this model successfully, or can you see what our setup is missing? We would be glad to hear
from you. Please open an **issue** or a **pull request** with:

- the settings (learning rate, schedule, batch size, number of steps) or code changes that made it converge,
- the data you used and the result you obtained,
- any known pitfalls of the method.

Contributions that reach a pass will be credited in this README.

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | 120 synthetic sounds, 3 classes |
| Verdict | **fail** - not above 0.45 |
| Metric | accuracy (3 synthetic sound classes) = **0.3333** (reference: chance / trivial baseline = 0.3333) |
| Compute | 0.064 GPU-h on one RTX 4090, seed 777 |


## Notes

Qwen2-Audio 7B Instruct; rows beep / noise / siren, columns + unparsed [[0, 0, 40, 0], [0, 0, 40, 0], [0, 0, 40, 0]]; peak VRAM 15.8 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/pub4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/pub4.py --model qwen2audio
python - <<'EOF'
import json; print(json.load(open("runs/pub4_qwen2audio/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
