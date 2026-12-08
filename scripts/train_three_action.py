#!/usr/bin/env python
"""Train the three-action (commit / wait / reinterpret) policy head.

This is the training counterpart of ``assets/policy_paper_ep48_fixed.joblib``.
It uses the same per-prefix labels and the same serial architecture as the
released bundle:

  per (utterance, prefix i):
    commit      (0)  fast prediction at prefix i is correct
    reinterpret (2)  fast is wrong and the slow-axis prediction is correct
    wait        (1)  fast is wrong and slow is also wrong
                     (at the final prefix wait is recorded as reinterpret,
                      because there is no next prefix to wait for)

  shared encoder z -> risk head (sigmoid) / gain head (tanh)
  action head reads (z, risk, gain) -> softmax over {commit, wait, reinterpret}

The action head is trained with cross-entropy on the per-prefix labels; the
risk/gain heads are auxiliary targets (fast wrong; slow_correct - fast_correct).
No feature scaler is used.

Input files
-----------
``--train-trajectory-jsonl``
    Output of ``scripts/build_trajectory_samples.py`` (one row per utterance,
    with a per-prefix ``trajectory`` list).
``--train-slow-jsonl``
    Slow-axis outputs for the same utterances (``id`` / ``sample_id`` +
    ``output_final_emotion`` or ``corrected_emotion``).

The produced bundle can be applied with ``scripts/apply_trigger.py``. To pick
the operating point, run ``apply_trigger.py`` on your own trajectories and use
the tau from ``trigger_sweep.csv`` (target RR ~= 0.556).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_trigger import LABELS, norm, trajectory_features  # noqa: E402

# Feature order used by the released 43-feature policy bundle.
POLICY_FEATURES = [
    "final_confidence", "final_entropy", "final_margin", "switch_count", "switch_rate",
    "num_prefixes", "first_prefix_confidence", "max_confidence", "min_confidence",
    "avg_confidence", "std_confidence", "min_entropy", "max_entropy", "avg_entropy",
    "std_entropy", "max_margin", "min_margin", "avg_margin", "std_margin",
    "conf_slope", "entropy_slope", "margin_slope", "conf_gain", "entropy_change",
    "margin_gain", "last_label_stable", "label_changed_last_step",
    "high_context_fast_pred", "stable_run_length",
    *[f"fast_pred_is_{lb}" for lb in LABELS],
    *[f"final_prob_{lb}" for lb in LABELS],
]


class PaperSerial(nn.Module):
    def __init__(self, f: int, hidden: int = 128, hidden2: int = 64,
                 dropout: float = 0.3, action_hidden: int = 32) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(f, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden2), nn.BatchNorm1d(hidden2), nn.ReLU(), nn.Dropout(dropout),
        )
        self.risk = nn.Linear(hidden2, 1)
        self.gain = nn.Linear(hidden2, 1)
        self.action = nn.Sequential(nn.Linear(hidden2 + 2, action_hidden), nn.ReLU(), nn.Linear(action_hidden, 3))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.shared(x)
        risk = torch.sigmoid(self.risk(z)).squeeze(-1)
        gain = torch.tanh(self.gain(z)).squeeze(-1)
        logits = self.action(torch.cat([z, risk.unsqueeze(-1), gain.unsqueeze(-1)], dim=-1))
        return risk, gain, logits


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def load_slow(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for row in load_jsonl(path):
        sid = str(row.get("id") or row.get("sample_id") or "")
        if not sid:
            continue
        pred = row.get("output_final_emotion") or row.get("corrected_emotion") or ""
        if pred:
            out[sid] = norm(pred)
    return out


def build_rows(traj_rows: List[Dict[str, Any]], slow: Dict[str, str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for traj in traj_rows:
        sid = str(traj.get("sample_id") or traj.get("id") or "")
        slow_pred = slow.get(sid)
        if not slow_pred:
            continue
        gold = norm(traj.get("gold", "") or "")
        steps = traj.get("trajectory") or []
        if not steps:
            continue
        duration = float(traj.get("clip_duration_sec", 0.0) or 0.0)
        t_len = len(steps)
        slow_ok = slow_pred == gold
        for i in range(1, t_len + 1):
            feats = trajectory_features(steps[:i], duration)
            fast_pred = norm(steps[i - 1].get("pred", ""))
            fast_ok = fast_pred == gold
            is_last = i == t_len
            if (not fast_ok) and slow_ok:
                action = 2  # reinterpret
            elif fast_ok:
                action = 0  # commit
            else:
                action = 1 if not is_last else 2  # wait; final prefix -> reinterpret
            rows.append({
                "sid": sid,
                "action": action,
                "risk": float(not fast_ok),
                "gain": float(int(slow_ok) - int(fast_ok)),
                "feats": feats,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the three-action policy head on per-prefix trajectory labels.")
    ap.add_argument("--train-trajectory-jsonl", required=True)
    ap.add_argument("--train-slow-jsonl", required=True)
    ap.add_argument("--output", required=True, help="Output .joblib bundle.")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--hidden2", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--action-hidden", type=int, default=32)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    traj_rows = load_jsonl(args.train_trajectory_jsonl)
    slow = load_slow(args.train_slow_jsonl)
    rows = build_rows(traj_rows, slow)
    if not rows:
        raise SystemExit("No matched (trajectory, slow) rows. Check sample_id / id fields.")
    print("train utterance-prefix rows:", len(rows), "| action dist:", dict(Counter(r["action"] for r in rows)), flush=True)

    x = np.asarray([[r["feats"].get(name, 0.0) for name in POLICY_FEATURES] for r in rows], dtype=np.float32)
    y_action = np.asarray([r["action"] for r in rows], dtype=np.int64)
    y_risk = np.asarray([r["risk"] for r in rows], dtype=np.float32)
    y_gain = np.asarray([r["gain"] for r in rows], dtype=np.float32)

    x_t = torch.tensor(x, device=dev)
    ya_t = torch.tensor(y_action, device=dev)
    yr_t = torch.tensor(y_risk, device=dev)
    yg_t = torch.tensor(y_gain, device=dev)

    model = PaperSerial(len(POLICY_FEATURES), args.hidden, args.hidden2, args.dropout, args.action_hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_t), device=dev)
        total = 0.0
        for start in range(0, len(x_t), args.batch_size):
            idx = perm[start:start + args.batch_size]
            opt.zero_grad()
            risk, gain, logits = model(x_t[idx])
            loss = (
                nn.functional.cross_entropy(logits, ya_t[idx])
                + 0.5 * nn.functional.binary_cross_entropy(risk, yr_t[idx])
                + 0.5 * nn.functional.mse_loss(gain, yg_t[idx])
            )
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d} loss {total / len(x_t):.4f}", flush=True)

    model.eval()
    bundle = {
        "type": "policy_paper_serial",
        "classes": ["commit", "wait", "reinterpret"],
        "arch": {
            "F": len(POLICY_FEATURES),
            "hidden": args.hidden,
            "hidden2": args.hidden2,
            "dropout": args.dropout,
            "action_hidden": args.action_hidden,
        },
        "feature_names": POLICY_FEATURES,
        "model_state_dict": {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
        "notes": (
            "Three-action serial policy trained from per-prefix labels: commit when fast is correct; "
            "reinterpret when fast is wrong and slow corrects it; wait when fast and slow are both wrong "
            "(final prefix recorded as reinterpret). Action head: cross-entropy; risk/gain heads are "
            "auxiliary targets. Select the operating point with apply_trigger.py at RR~=0.556."
        ),
        "operating_point": {
            "dominance_tau": None,
            "note": "Sweep with scripts/apply_trigger.py on your trajectory distribution; pick RR~=0.556.",
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    print("saved", out, "| feature count", len(POLICY_FEATURES), flush=True)


if __name__ == "__main__":
    main()