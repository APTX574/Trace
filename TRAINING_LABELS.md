# Three-action policy labels

`scripts/train_three_action.py` is the training counterpart of
`assets/policy_paper_ep48_fixed.joblib`. This note documents the label
construction that was missing from the original release.

For every utterance we have a fast-axis belief trajectory
`(prefix_1, ..., prefix_T)` and one slow-axis prediction for the utterance.
The policy is trained on **per-prefix** rows:

| condition at prefix `i` | action label |
|---|---|
| `fast_pred_i == gold` | `commit` (0) |
| `fast_pred_i != gold` and `slow_pred == gold` | `reinterpret` (2) |
| `fast_pred_i != gold`, `slow_pred != gold`, `i < T` | `wait` (1) |
| `fast_pred_i != gold`, `slow_pred != gold`, `i == T` | `reinterpret` (2) |

The final prefix is always `commit` or `reinterpret`: there is no next prefix
to wait for, so `wait` is not a valid final action. This is also why the
full-trajectory/Table-1 evaluation never reports `wait`.

Model and objectives (same as the released serial bundle):

```
shared encoder z = MLP_2(features)
risk  = sigmoid(Linear(z))       # target: fast_pred_i != gold
gain  = tanh(Linear(z))          # target: slow_correct - fast_correct in {-1, 0, 1}
action = softmax(MLP([z, risk, gain]))   # target: commit / wait / reinterpret
loss = CE(action) + 0.5 * BCE(risk) + 0.5 * MSE(gain)
```

Usage:

```bash
python scripts/train_three_action.py \
  --train-trajectory-jsonl trajectory_samples.jsonl \
  --train-slow-jsonl slow_outputs.jsonl \
  --output assets/policy_three_action_custom.joblib
```

Then select the operating point on your own trajectories:

```bash
python scripts/apply_trigger.py \
  --trajectory-jsonl trajectory_samples.jsonl \
  --slow-jsonl slow_outputs.jsonl \
  --trigger-bundle assets/policy_three_action_custom.joblib \
  --output-dir trigger_out
```

Pick the `trigger_sweep.csv` row at RR ≈ 0.556 and pass that tau to
`run_streaming_online.py --commit-tau <tau> --decision-mode full_trajectory`.

The released bundle was trained on OOF fast trajectories + fold-0 slow OOF
outputs. If you train on your own data, keep the train/eval split
utterance-level (not prefix-level) to avoid leakage.