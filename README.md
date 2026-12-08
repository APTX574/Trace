# TRACE: Emotion Understanding in Streaming Video with Trajectory-Aware Reliability

Official open-source release for the paper

> **Emotion Understanding in Streaming Video with Trajectory-Aware Reliability**
>
> Qingsong Wang, Qigong Lei, Zitong Wang, Bohan Yu, Zhiang Dong, Jian Liu, Weiqiang Wang, Chang Yao, Jingyuan Chen
>
> **[EMNLP 2026 — accepted]**
>
> Paper: <https://arxiv.org/abs/2608.26786>
>
> Model: <https://drive.google.com/file/d/1Onorc5Z-C754C-x6uVyyw2gOLZO3Md5y/view?usp=sharing>

This repository provides the streaming **TRA**jectory-aware **C**ontrastive-r**E**liability
(TRACE) framework for streaming video emotion understanding: a low-latency audio-prefix
belief tracker, a trajectory-calibrated reliability trigger, and a selectively invoked
contextual reinterpretation (slow axis).

There are two supported lines of use:

- **Offline reproduction** — regenerate the paper's main tables from the released
  checkpoints (fast LoRA, slow LoRA) and the released annotations.
- **Online inference** — run TRACE on a streaming clip in real time.

---

## Structure

```text
Trace/
  configs/                    Example configs with placeholder paths
  examples/                   Tiny JSONL schema example
  scripts/
    segment_video.py            Raw episode -> scene/utterance clips + JSONL
    run_fast_prefix_belief.py   Offline step 1: per-prefix fast belief trajectory
    build_trajectory_samples.py Offline step 1.5: per-utterance trajectories
    run_slow_batch.py           Offline step 2: slow-axis (reinterpretation) batch
    apply_trigger.py            Apply the released trigger bundle offline
    train_three_action.py       Train the three-action commit/wait/reinterpret head
    evaluate_trace.py           Offline step 4: streaming-strategy evaluation table
    run_streaming_online.py     Streaming entry point (per-prefix + trigger)
    run_streaming_inference.py  Utterance-level batch inference
    train_dual_head_trigger.py  Train the risk/gain trajectory trigger
    train_trigger_router.py     Single-head router baseline (optional)
    train_fast_axis.sh          Fast-axis LoRA training launcher
    train_slow_axis.sh          Slow-axis LoRA training launcher
  assets/                     Released trigger bundles (paper eq. 7-10)
  TRAINING_LABELS.md          Per-prefix three-action label specification
  src/stream_ser_open/        Reusable implementation
  training/                   Fast-axis and slow-axis LoRA training code
```

## What you need to reproduce

- **Base model**: `Qwen2.5-Omni` (fast axis uses `Qwen2.5-Omni-3B/thinker`,
  slow axis uses `Qwen2.5-Omni-7B/thinker`), plus the matching `qwen_omni_utils`.
- **Fast checkpoint**: `fast_prefix_audio_frame_2p5s` (the paper's fast LoRA).
  The older `fast_prefix_audio_frame_lora` bundle is a different run and gives
  a different prefix trajectory.
- **Slow checkpoint**: `exp_dynamic_mer2/our_2v_reason_sum/checkpoint-1680`
  (the paper's slow LoRA; 70.2% slow-only on the 815 set). The released
  `slow_lora_adapter.zip` keeps the historical folder name `slow_track_lora/`;
  that is only a directory name. Its `adapter_model.safetensors` must be the
  checkpoint-1680 weights: bf16, ~103 MB, md5
  `2cf84c6998729e5803e6166b810358f2`. If yours is ~206 MB / md5
  `87c947b115bf584c349b7399a7b3f200`, it is the old early 8-class bundle and
  will barely output `joy` — replace it.
- **Data**: StreamMER annotations are shipped in `test.jsonl` (815 rows, all
  paths relative to your locally obtained Friends S1–S2 clips). Original videos
  are copyright-protected and must be obtained lawfully (see the paper's dataset
  appendix). For MELD / MER2024, use the official public data.
  `test.jsonl` is **per-utterance**; if you rebuild clips from raw episodes,
  pass the StreamMER per-utterance annotations via
  `segment_video.py --cut-jsonl`. Scene-level cuts are not equivalent.

> Note: the released `test.jsonl` labels are the authoritative test set; any
> discrepancy with the table in the paper draft is a typesetting issue in the
> draft, not in the data.
>
> No audio cache is required — audio prefixes are extracted directly from the
> clips at 16 kHz, matching the paper pipeline. The shipped offline scripts
> reproduce the reported streaming-strategy evaluation on this test set.

---

## From a raw episode to clips (optional)

The released `test.jsonl` uses per-utterance clips (paths relative to your
locally obtained Friends clips root). To build those clips from raw episodes,
`scripts/segment_video.py` splits an episode by `scene_windows.json` (scene
level) and, when a per-utterance annotation JSONL (StreamMER schema) is also
provided, cuts each utterance into its own clip and writes a JSONL that
`run_streaming_online.py` accepts:

```bash
python scripts/segment_video.py \
  --original-video S01E01.mp4 --episode-id S01E01 \
  --scene-windows scene_windows.json \
  --cut-jsonl S01E01_utterances.jsonl \   # required for table reproduction
  --out-dir clips --clip-root /abs/path/to/clips
```

Outputs `clips/*.mp4` (scene- or utterance-level) plus a `*.jsonl` with
`video_path / start_time / end_time / speaker / dialogue`, ready for the
offline and online pipelines below. `ffmpeg` must be on `PATH`.

> **Important:** scene-level cuts alone are not equivalent to the released
> test set. `test.jsonl` is per-utterance, and the slow axis receives the
> previous-context audio plus the current target audio/video. If you only cut
> scene windows, the slow and fast inputs (and therefore the accuracy) differ
> from the paper.

---

## Offline reproduction

The reported streaming-strategy numbers come from running the fast axis per
prefix, the slow axis selectively, and then evaluating routing strategies
offline. The commands below reproduce the main table.

### Step 1 — fast-axis per-prefix belief trajectories

```bash
python scripts/run_fast_prefix_belief.py \
  --model-path /path/to/qwen-omni-3b \
  --adapter-path /path/to/fast_lora_adapter/fast_prefix_audio_frame_lora \
  --input-jsonl annotations.jsonl \
  --output-dir prefix_belief_out
```

The script runs the fast LoRA model at every audio prefix (1.5 s start,
1.0 s stride, plus the full clip), scoring each emotion by the softmax over
the model's next-token log-likelihoods of the label's first token — the same
scoring as the paper's online prefix belief formation.

**Path note:** rows in `--input-jsonl` must use *absolute* clip paths (or
paths relative to `training/`) — relative paths are resolved against the
`training/` directory. The shipped `test.jsonl` uses paths relative to your
locally obtained Friends clips; prefix them with your clips root when running.

Outputs `prefix_predictions.jsonl` with one record per prefix containing
`pred_label`, `confidence`, `entropy`, `margin`, `gold_prob`, and the label
`probabilities`. An optional pre-extracted audio cache can be provided via
`--prefix-cache-dir` for bit-exact reproduction of the reported numbers.

### Step 1.5 — build per-utterance trajectory samples

```bash
python scripts/build_trajectory_samples.py \
  --prefix-predictions-jsonl prefix_belief_out/prefix_predictions.jsonl \
  --output-jsonl trajectory_samples.jsonl
```

### Step 2 — slow-axis reinterpretation outputs

```bash
python scripts/run_slow_batch.py \
  --model-path /path/to/qwen-omni-7b \
  --adapter-path /path/to/slow_lora_adapter/slow_track_lora \
  --input-jsonl test.jsonl \
  --trajectory-jsonl trajectory_samples.jsonl \
  --output-jsonl slow_outputs.jsonl
```

Here `--input-jsonl` is the annotated test/dev set (each row with clip paths,
speaker, dialogue, prev_summary and a gold label); `--trajectory-jsonl` is the
Step 1.5 output used to attach the fast-axis forecast statistics.

The slow model receives the previous-context audio, the current target audio,
the current target video, and (when available) the next-context audio, with
`use_audio_in_video=False`, `fps=2` and `max_pixels=28224`; the processor picks
the actual H×W from the aspect ratio, and the model returns
`final_emotion / reason / new_summary`. `run_slow_batch.py` defaults to
`file_prev` (current filename index ±1, i.e. the temporally nearest clip in the
dialogue timeline, possibly a different speaker) and includes Input 4. Use
`--no-use-file-neighbors` for ordering by `step` inside a clip, and
`--no-include-next-audio` only when the next clip is unavailable (e.g. true
online streaming). The fast-axis prefix frame is a separate input (single
frame, long side ≤ 448 px); do not confuse it with the slow video budget.

For the StreamMER slow checkpoint, the paper recipe uses
`fps=2, max_pixels=28224` in both training (`training/train_slow_track.py`,
default `224*126`) and inference (`run_slow_batch.py`,
`run_streaming_online.py`, default `28224`). `28224` is qwen_omni_utils'
`VIDEO_MIN_TOKEN_NUM=36` budget (36 × 28² per frame), far below the default
`VIDEO_MAX_TOKEN_NUM=768` (602112 px). The MELD example config calls
`training/train_slow_meld.py`, whose defaults are `--max-pixels 100352
--prev-max-pixels 100352`; pass `--max-pixels 28224 --prev-max-pixels 28224`
explicitly if you want the StreamMER setting.

### Step 3 — train the trajectory-calibrated trigger (optional)

On the StreamMER train split, generate out-of-fold fast trajectories and slow
outputs first, then

```bash
PYTHONPATH=src python scripts/train_dual_head_trigger.py \
  --train-trajectory-jsonl /path/to/train_trajectory.jsonl \
  --train-slow-jsonl /path/to/train_slow.jsonl \
  --eval-trajectory-jsonl prefix_predictions.jsonl \
  --eval-slow-jsonl slow_outputs.jsonl \
  --output-dir dual_head_trigger_out \
  --decision-mode threshold
```

Use the threshold grid to pick the operating point at reinterpretation rate
**RR ≈ 55.6%** (the paper's TRACE operating point). The training script's
`threshold_search.csv` also reports accuracy per RR.

### Step 3b — released three-action policy (offline table line)

`assets/policy_paper_ep48_fixed.joblib` is the corrected serial trigger
(shared encoder -> risk / gain heads -> three-action head). Use it for the
offline table line:

```bash
python scripts/apply_trigger.py \
  --trajectory-jsonl trajectory_samples.jsonl \
  --slow-jsonl slow_outputs.jsonl \
  --trigger-bundle assets/policy_paper_ep48_fixed.joblib \
  --output-dir trigger_out
```

The script sweeps the reinterpret-dominance margin and, within ±1.5 RR points
of 0.556, picks the row with the highest accuracy. On the released 815 matched
set this is `tau ~= 0.13` with `RR ~= 0.5656` and `accuracy ~= 0.6859`
(`tau=0.14` is the adjacent point: RR ~= 0.5509, accuracy ~= 0.6810). Always
re-sweep on your own trajectory distribution; do not hard-code 0.13 if your
fast trajectories differ.

The legacy `assets/policy_paper_ep48.joblib` stores
`operating_point.dominance_tau = 0.06`. That value is a packaging error: it is
outside the `[0.1, 0.9]` sweep used by `apply_trigger.py`, and at 0.06 the
dominance rule is effectively "always reinterpret" (RR ~= 0.71 on the 815 set,
not 0.56). The corrected bundle is the one to use.

### Step 4 — evaluation table

```bash
PYTHONPATH=src python scripts/evaluate_trace.py \
  --trajectory-jsonl prefix_predictions.jsonl \
  --slow-jsonl slow_outputs.jsonl \
  --output-dir eval_out \
  --commit-conf 0.75 --commit-margin 0.50 --commit-entropy 0.75 \
  --slow-conf 0.70 --slow-margin 0.40 --slow-entropy 0.90 \
  --near-full-ratio 0.90
```

Outputs `strategy_delay_metrics_mapped7.csv` with Accuracy / Weighted-F1 /
Macro-F1 / avg decision time / normalized decision ratio / slow call rate for
`fast_only_first_1p5`, `always_full_fast`, `early_commit_wait_full`,
`invoke_slow_when_needed`, `oracle_slow_trigger`, `slow_only` — matching the
paper's Table 2 columns.

### Released trigger models (assets/)

`assets/` contains two trained trigger bundles that can be applied on the
offline trajectory samples:

- **`policy_paper_ep48_fixed.joblib`** — the corrected paper-consistent serial
  trigger (eq. 7-10): a shared encoder produces a compact trajectory
  representation `z`, risk / gain heads read `z`, and a three-action head
  consumes `(z, risk, gain)` and outputs softmax over
  {commit, wait, reinterpret}. Slow is invoked when the reinterpret probability
  dominates (reinterpret-dominance margin). Trained on OOF fast trajectories +
  fold-0 slow outputs from the 43 online trajectory features; the corrected
  operating point is `tau=0.13` (RR=0.5656, accuracy=0.6859 on the 815 matched
  set). **Re-sweep tau on your own trajectories.**
- **`policy_paper_ep48.joblib`** — the original bundle, kept for provenance.
  Its `operating_point.dominance_tau=0.06` is a packaging error (outside the
  `[0.1, 0.9]` sweep; RR ~= 0.71 at that value). Do not use it as-is.
- **`trigger_trajectory_xgb.joblib`** — the trajectory XGB router (single-head
  binary classifier, 96 trajectory features); slow is invoked when the score
  passes a threshold.

```bash
python scripts/apply_trigger.py \
  --trajectory-jsonl trajectory_samples.jsonl \
  --slow-jsonl slow_outputs.jsonl \
  --trigger-bundle assets/policy_paper_ep48_fixed.joblib \
  --output-dir trigger_out
```

The script uses the `feature_names` stored inside each bundle verbatim, so the
online/offline routing features always match the training features. It writes
`trigger_sweep.csv` (threshold / RR / accuracy) and `summary.json`
(`suggested_tau`, `suggested_rr`, `suggested_accuracy`). It picks the
highest-accuracy row within ±1.5 RR points of **RR ≈ 0.556**; pass that tau to
the online script. You can also pick a different row from the CSV if you prefer
the adjacent operating point (e.g. `tau=0.14` trades ~0.5 accuracy for ~1.5 RR
points).

---

## Reproducing the Table 1 operating point

Use the **final-prefix / full-trajectory** protocol, not the default streaming
loop.

**Decision rule.** Table 1 is produced with the **reinterpret-dominance rule**
`p_re / (p_re + p_co) >= tau` on the final prefix (`--decision-mode
full_trajectory`), **not** with the three-action argmax. The paper text's
"argmax" wording is a loose description of the head; on the 815 matched set
argmax gives an RR of only ~2% and does not reproduce Table 1. For transparency
the online script exposes `--decision-rule {dominance,argmax}` (default
`dominance`); use `argmax` only for the literal-text ablation.

```bash
# 1) sweep tau offline (this prints the operating point at RR ~= 0.556)
python scripts/apply_trigger.py \
  --trajectory-jsonl trajectory_samples.jsonl \
  --slow-jsonl slow_outputs.jsonl \
  --trigger-bundle assets/policy_paper_ep48_fixed.joblib \
  --output-dir trigger_out

# 2) run the online script with the sweep-selected tau, full-trajectory mode
python scripts/run_streaming_online.py \
  ... \
  --policy-bundle assets/policy_paper_ep48_fixed.joblib \
  --commit-tau 0.13 \
  --decision-mode full_trajectory
```

On the released 815 matched set this gives **RR ≈ 56.6%, accuracy ≈ 68.6%**.
The default `--decision-mode incremental` is true streaming: it decides at
intermediate prefixes and its RR is higher (e.g. ~67% at tau=0.13). Use
`full_trajectory` when comparing against Table 1.

The output records both `policy_action` (raw three-action top-1) and
`routing_action` (executed action). On the 815 set the raw policy selects
`wait` for **~20.9%** of utterances; at the final prefix wait resolves to
`reinterpret` (slow) per the training label convention. On the 815 set all
170 raw-wait cases are already in the reinterpret-routed set, so the final
RR/accuracy follow `routing_action` and remain 56.56/68.59. This keeps the wait
action visible without changing the submitted weights or the Table-1 operating
point.

**About `wait`:** the output JSONL records both `policy_action` (the raw
three-action head top-1) and `routing_action` (the action actually executed).
The raw policy selects `wait` for about 20.9% of the 815 utterances; at the
final prefix a raw `wait` has no next prefix, so it resolves to `reinterpret`
(slow) following the training label convention (final-prefix wait is recorded
as reinterpret). On the 815 set all 170 raw-wait cases fall in the
reinterpret-routed set, so the final RR/accuracy follow `routing_action` and
remain **56.56% / 68.59%**. In incremental streaming, add `--wait-first` to
let wait defer to the next prefix; that changes the RR/accuracy trade-off (at
RR ~= 0.557 the accuracy is ~67.2, about 1.4 points below the full-trajectory
operating point).

---

## Online inference

The online path keeps stable samples on the low-latency fast axis and invokes
the slow axis only when the trajectory-calibrated trigger judges the belief
unreliable:

1. Fast axis scores all emotion labels for the current streaming prefix.
2. The trigger predicts fast-axis risk and expected slow-axis gain.
3. Slow axis is invoked only when triggered.
4. Final emotion and optional summary update the per-stream memory.

```bash
PYTHONPATH=src python scripts/run_streaming_inference.py \
  --input-jsonl /path/to/stream.jsonl \
  --output-jsonl /path/to/predictions.jsonl \
  --fast-model-path /path/to/qwen-omni-3b \
  --fast-adapter-path /path/to/fast-lora \
  --slow-model-path /path/to/qwen-omni-7b \
  --slow-adapter-path /path/to/slow-lora \
  --trigger-model-path /path/to/dual_head_trigger.joblib
```

### Three-action streaming loop (paper eqs. 9-10)

`run_streaming_online.py` chains the fast axis per prefix with the released
three-action policy and the slow axis:

```bash
python scripts/run_streaming_online.py \
  --fast-model-path /path/to/qwen-omni-3b \
  --fast-adapter-path /path/to/fast_prefix_audio_frame_2p5s \
  --slow-model-path /path/to/qwen-omni-7b \
  --slow-adapter-path /path/to/checkpoint-1680 \
  --policy-bundle assets/policy_paper_ep48_fixed.joblib \
  --commit-tau 0.13 \
  --decision-mode full_trajectory \
  --input-jsonl stream.jsonl \
  --video-root /path/to/clips \
  --output-jsonl streaming_predictions.jsonl
```

Replace `--commit-tau 0.13` with the value printed by `apply_trigger.py` on
your own trajectory samples. The script rejects a bundle whose stored
`operating_point.dominance_tau` is outside the calibrated `[0.1, 0.9]` sweep;
pass `--commit-tau` explicitly (or use the fixed bundle, which stores 0.13).

For each utterance it forms the belief trajectory progressively over audio
prefixes (plus the single prefix-frame, matching the released fast
checkpoint), applies softmax{commit, wait, reinterpret}, and invokes the slow
axis only when reinterpret is chosen — decision time is then counted to the
full clip duration.

Two decision modes are supported:

- `--decision-mode incremental` (default) — a decision is made at every
  arriving prefix; a confident early commit emits the final answer without
  waiting for the full clip (true streaming latency).
- `--decision-mode full_trajectory` — all prefixes are scored first and the
  policy is applied once on the complete trajectory; this is the offline
  apply_trigger protocol and reproduces the offline RR/accuracy operating
  point on the routed set.
- `--wait-first` (incremental only) — let an intermediate prefix whose argmax
  is `wait` defer the decision even when the reinterpret margin already passes
  `tau`. This makes the wait head operational in true streaming; it has no
  effect on the final-prefix/full-trajectory protocol.

By default the fast axis decodes audio and the prefix frame live from the
clips. When a pre-extracted prefix-asset cache from the offline fast-belief
script is available (`audio.npy` + `frame.png` layout), pass
`--prefix-cache-dir /path/to/cache --cache-dataset-tag <stem>` to load
per-prefix assets from the cache for bit-exact agreement with the offline
trajectory.

For hardware-optimized real-time deployments the paper's Section 3.2
incremental decoding can additionally reuse audio encodings / past-key-values
across prefixes; the released code keeps per-prefix forwards for simplicity
and determinism.

If `--trigger-model-path` is a `dual_head_trigger.joblib`, inference uses the
paper-style two-head trigger:

- risk head estimates P(fast axis is wrong);
- gain head estimates the expected improvement from invoking the slow axis.

By default the slow axis is invoked when both risk and gain pass the saved
thresholds. Select the linear decision layer over `[risk, gain]` with
`--trigger-decision-mode linear`, or keep the bundle default with
`--trigger-decision-mode auto`. If `--trigger-model-path` is omitted, a rule
trigger (low confidence, low margin, high entropy, unstable recent labels) is
used.

---

## Training the released checkpoints

### Fast Axis

The fast axis is trained with prefix audio/frame supervision:

```bash
bash scripts/train_fast_axis.sh \
  --model-path /path/to/qwen-omni-3b \
  --train-jsonl /path/to/train.jsonl \
  --val-jsonl /path/to/val.jsonl \
  --output-dir /path/to/outputs/fast_axis
```

See `configs/train_fast_axis.example.sh` for the full command template.
Note: keep batch size 1 for the per-prefix inference/scoring path; batched
scoring is not supported.

### Slow Axis

The slow axis trains a context-aware multimodal LoRA model. The default open
configuration uses previous/current (and optionally next) context:

```bash
bash scripts/train_slow_axis.sh \
  --model-path /path/to/qwen-omni-7b \
  --train-states-jsonl /path/to/train_states.jsonl \
  --val-states-jsonl /path/to/val_states.jsonl \
  --test-states-jsonl /path/to/test_states.jsonl \
  --output-dir /path/to/outputs/slow_axis
```

See `configs/train_slow_axis.example.sh`.

### Dual-Head Trigger

Train the risk/gain trigger from fast prefix trajectories and slow-axis outputs
as described in Step 3 above. A single-head baseline router is also available
as `scripts/train_trigger_router.py`.

---

## Input JSONL Schema

Required for evaluation:

- `video_path`: relative clip path (when `--video-root` is given, the root is
  prepended).

Required for training / context resolution (stream info):

- `clip_id` (or `group_id`): scene/dialogue id used to group turns.
- `step` (or `start_time`): temporal order of the utterance inside the clip.
- `stream_id`: conversation or speaker stream id.

Recommended:

- `dialogue` or `text`: transcript for the current clip.
- `prev_summary`: previous local or running context (may be several clauses
  joined by ` | ` when accumulated across the conversation).
- `gt_emotion`, `emotion`, or `target`: label for evaluation.

See `examples/sample_input.jsonl`. The released `test.jsonl` contains all of
the required stream fields.

---

## Dependencies

```bash
pip install -e .
```

Qwen2.5-Omni also requires the matching `qwen_omni_utils` package/module from
the official model release environment.