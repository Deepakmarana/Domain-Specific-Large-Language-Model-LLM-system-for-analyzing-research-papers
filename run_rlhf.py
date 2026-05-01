"""
scripts/run_rlhf.py
====================
Run 3-phase RLHF pipeline.

Usage
─────
    python scripts/run_rlhf.py --phase all
    python scripts/run_rlhf.py --phase reward
    python scripts/run_rlhf.py --phase ppo --ppo_steps 5
"""
import argparse, json, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from config import SystemConfig
from techniques.rlhf import RLHFTrainer, RewardModel, Preference

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("run_rlhf")


def _configure_console() -> None:
    """Use UTF-8 stdout/stderr when the host terminal supports reconfigure()."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

DEMO_PREFS = [
    Preference("Summarise the contribution.", "AdaLoRA reduces params by 97% via adaptive rank.", "The paper does stuff with LoRA."),
    Preference("What is the key result?", "91.2 F1 on SQuAD, beating LoRA by 1.2 F1.", "Good results on benchmarks."),
    Preference("Identify the innovation.", "First gradient-importance rank pruning during training.", "Some efficiency improvements."),
    Preference("What datasets?", "GLUE, SQuAD 2.0, and 50K biomedical abstracts.", "Several NLP datasets."),
    Preference("How does QLoRA save memory?", "QLoRA keeps frozen base weights in 4-bit format and trains only LoRA adapters.", "It uses a smaller learning rate."),
    Preference("Why is AdapterFusion useful?", "It combines multiple task adapters through learned attention without retraining the full backbone.", "It averages all model weights together."),
    Preference("What is the benefit of LongT5 here?", "LongT5 improves factual coverage on long scientific documents through sparse attention.", "LongT5 mainly speeds up tokenization."),
    Preference("What problem does SciClaim solve?", "SciClaim verifies whether research claims are supported by evidence passages.", "SciClaim only rewrites citations."),
]


def main():
    _configure_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase",      choices=["sft","reward","ppo","all"], default="all")
    ap.add_argument("--policy",     default="google/flan-t5-base")
    ap.add_argument("--enc",        default="bert-base-uncased")
    ap.add_argument("--prefs",      default=None)
    ap.add_argument("--ppo_steps",  type=int, default=6)
    ap.add_argument("--out",        default="outputs/checkpoints/rlhf")
    args = ap.parse_args()

    cfg = SystemConfig()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    prefs = DEMO_PREFS
    if args.prefs and Path(args.prefs).exists():
        prefs = [Preference(**d) for d in json.load(open(args.prefs))]
    log.info("Preference pairs: %d", len(prefs))

    log.info("Loading models…")
    tok      = AutoTokenizer.from_pretrained(args.policy, cache_dir=cfg.cache_dir)
    reward_tok = AutoTokenizer.from_pretrained(args.enc, cache_dir=cfg.cache_dir)
    policy   = AutoModelForSeq2SeqLM.from_pretrained(args.policy, cache_dir=cfg.cache_dir)
    ref      = AutoModelForSeq2SeqLM.from_pretrained(args.policy, cache_dir=cfg.cache_dir)
    rm_obj   = RewardModel(args.enc, hidden=768, cache_dir=cfg.cache_dir)

    trainer  = RLHFTrainer(
        policy,
        ref,
        rm_obj.model,
        tok,
        cfg.rlhf,
        cfg.device,
        reward_tokenizer=reward_tok,
    )
    report   = {"phases": {}}

    # Phase 1 — SFT (placeholder — full training loop in train_classifier.py)
    if args.phase in ("sft", "all"):
        log.info("═══ Phase 1: SFT (demo — saving initial policy)")
        torch.save(policy.state_dict(), out/"sft_policy.pt")
        report["phases"]["sft"] = "saved"

    # Phase 2 — Reward Model
    if args.phase in ("reward", "all"):
        log.info("═══ Phase 2: Reward Model  L = −log σ(R(y_w) − R(y_l))")
        h = trainer.train_reward(prefs)
        torch.save(rm_obj.model.state_dict(), out/"reward_model.pt")
        report["phases"]["reward"] = h
        log.info("Final reward loss: %.4f", h["reward_loss"][-1])

    # Phase 3 — PPO
    if args.phase in ("ppo", "all"):
        log.info("═══ Phase 3: PPO  J(θ)=E[R]−β·KL   β=%.2f  ε=%.2f",
                 cfg.rlhf.kl_beta, cfg.rlhf.clip_eps)
        prompts = [p.prompt for p in prefs]
        losses  = []
        for step in range(1, args.ppo_steps + 1):
            l = trainer.ppo_step(prompts)
            losses.append(l)
            log.info("PPO step %d/%d | policy=%.4f value=%.4f entropy=%.4f",
                     step, args.ppo_steps, l["policy_loss"], l["value_loss"], l["entropy"])
        torch.save(policy.state_dict(), out/"ppo_policy.pt")
        report["phases"]["ppo"] = losses

    json.dump(report, open(out/"rlhf_report.json","w"), indent=2)
    log.info("RLHF complete → %s", out)

if __name__ == "__main__": main()
