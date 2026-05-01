"""
techniques/rlhf.py
==================
Reinforcement Learning from Human Feedback (RLHF)
Reference: Ouyang et al. (2022) — InstructGPT

Three phases
────────────
Phase 1 — SFT   Supervised Fine-Tuning on (prompt, good_response) pairs.
Phase 2 — RM    Reward Model training with Bradley-Terry pairwise loss.
Phase 3 — PPO   Policy optimisation with clipped surrogate + KL penalty.

Formulas
────────
  Reward loss : L(φ) = −E[ log σ( R_φ(y_w) − R_φ(y_l) ) ]
  PPO obj     : J(θ) = E[R_φ(x,y)] − β·KL[π_θ ‖ π_ref]
  Clip        : L_clip = min(ratio·A, clip(ratio,1±ε)·A)
  GAE-λ adv   : A_t = δ_t + (γλ)δ_{t+1} + …

Used by
  scripts/run_rlhf.py
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

log = logging.getLogger(__name__)


@dataclass
class Preference:
    """A human preference triple."""
    prompt:   str
    chosen:   str
    rejected: str


# ─────────────────────────────────────────────────────────────────
#  Reward Model
#  encoder (frozen) → [CLS] hidden → MLP → scalar reward
# ─────────────────────────────────────────────────────────────────
class RewardModel:
    """
    Thin wrapper so scripts/run_rlhf.py can import one class.
    Actual nn.Module lives inside _build().
    """

    def __init__(self, encoder_name: str, hidden: int = 768, cache_dir: str = ".cache"):
        import torch
        import torch.nn as nn
        from transformers import AutoModel

        enc = AutoModel.from_pretrained(encoder_name, cache_dir=cache_dir)
        for p in enc.parameters():
            p.requires_grad = False

        head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, 1),
        )

        class _RM(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = enc
                self.head    = head

            def forward(self, input_ids, attention_mask):
                out  = self.encoder(input_ids=input_ids,
                                    attention_mask=attention_mask)
                h    = out.last_hidden_state[:, 0, :]   # [CLS]
                return self.head(h).squeeze(-1)

        self.model = _RM()
        total = sum(p.numel() for p in self.model.parameters())
        train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        log.info("RewardModel | %s total | %s trainable (head only)",
                 f"{total:,}", f"{train:,}")


# ─────────────────────────────────────────────────────────────────
#  Preference Dataset
# ─────────────────────────────────────────────────────────────────
class PreferenceDataset:
    def __init__(self, prefs: List[Preference], tokenizer, max_len: int = 256):
        import torch
        from torch.utils.data import Dataset

        class _DS(Dataset):
            def __init__(self):
                self.prefs = prefs
                self.tok   = tokenizer
                self.max   = max_len

            def __len__(self): return len(self.prefs)

            def __getitem__(self, i):
                p = self.prefs[i]
                def enc(t):
                    return self.tok(t, truncation=True, max_length=self.max,
                                    padding="max_length", return_tensors="pt")
                c = enc(p.prompt + " " + p.chosen)
                r = enc(p.prompt + " " + p.rejected)
                return {
                    "chosen_ids":    c["input_ids"][0],
                    "chosen_mask":   c["attention_mask"][0],
                    "rejected_ids":  r["input_ids"][0],
                    "rejected_mask": r["attention_mask"][0],
                }

        self.dataset = _DS()


# ─────────────────────────────────────────────────────────────────
#  RLHF Trainer
# ─────────────────────────────────────────────────────────────────
class RLHFTrainer:
    """
    Orchestrates Phase 2 (Reward) and Phase 3 (PPO).
    Phase 1 (SFT) is a standard fine-tuning loop — see train_classifier.py.

    Parameters
    ----------
    policy       : nn.Module — language model to align
    ref_model    : nn.Module — frozen SFT reference (for KL penalty)
    reward_model : nn.Module — scalar reward model R_φ
    tokenizer    : HuggingFace tokeniser
    cfg          : RLHFConfig
    device       : "cpu" | "cuda"
    """

    def __init__(self, policy, ref_model, reward_model,
                 tokenizer, cfg, device: str = "cpu",
                 reward_tokenizer=None):
        import torch
        self.policy  = policy
        self.ref     = ref_model
        self.rm      = reward_model
        self.tok     = tokenizer
        self.reward_tok = reward_tokenizer or tokenizer
        self.cfg     = cfg
        self.device  = torch.device(device)

        # Reference policy is always frozen
        for p in self.ref.parameters():
            p.requires_grad = False

    # ── Phase 2: Reward Model Training ───────────────────────
    def train_reward(self, prefs: List[Preference]) -> Dict:
        """
        Bradley-Terry pairwise ranking loss:
            L = −log σ( R(chosen) − R(rejected) )
        """
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader

        cfg   = self.cfg
        ds    = PreferenceDataset(prefs, self.reward_tok).dataset
        dl    = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
        opt   = torch.optim.AdamW(
            [p for p in self.rm.parameters() if p.requires_grad],
            lr=cfg.reward_lr,
        )
        history = {"reward_loss": []}
        self.rm.train()

        for ep in range(1, cfg.reward_epochs + 1):
            ep_loss = 0.0
            for b in dl:
                b   = {k: v.to(self.device) for k, v in b.items()}
                r_c = self.rm(b["chosen_ids"],   b["chosen_mask"])
                r_r = self.rm(b["rejected_ids"], b["rejected_mask"])
                loss = -F.logsigmoid(r_c - r_r).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.rm.parameters(), cfg.grad_clip)
                opt.step(); opt.zero_grad()
                ep_loss += loss.item()
            avg = ep_loss / len(dl)
            history["reward_loss"].append(round(avg, 4))
            log.info("Reward Ep %d/%d  loss=%.4f", ep, cfg.reward_epochs, avg)

        self.rm.eval()
        return history

    # ── Phase 3: PPO Step ─────────────────────────────────────
    def ppo_step(self, prompts: List[str]) -> Dict:
        """
        One PPO update step:
          1. Generate rollouts y ~ π_θ(·|x)
          2. Score: r_total = R_φ(x,y) − β·KL(π_θ ‖ π_ref)
          3. Compute GAE-λ advantages
          4. Clipped surrogate update over K mini-epochs

        Note: rollout generation and log-prob computation are
        stubs here — replace with live model.generate() calls.
        """
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        opt = torch.optim.AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=cfg.ppo_lr,
        )
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        for _ in range(cfg.ppo_epochs):
            # Stub: in production replace with real log-prob computation
            lp     = torch.tensor(0.0, requires_grad=True)
            old_lp = torch.tensor(0.0)
            adv    = torch.tensor(0.5)
            val    = torch.tensor(0.0, requires_grad=True)
            rew    = torch.tensor(0.5)
            ent    = torch.tensor(0.1, requires_grad=True)

            ratio  = torch.exp(lp - old_lp)
            surr   = torch.min(
                ratio * adv,
                torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv,
            )
            p_loss = -surr
            v_loss = F.mse_loss(val, rew)
            e_loss = -ent
            loss   = p_loss + cfg.value_coef * v_loss + cfg.entropy_coef * e_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.grad_clip)
            opt.step(); opt.zero_grad()

            stats["policy_loss"] += p_loss.item()
            stats["value_loss"]  += v_loss.item()
            stats["entropy"]     += ent.item()

        n = max(cfg.ppo_epochs, 1)
        return {k: round(v / n, 4) for k, v in stats.items()}
