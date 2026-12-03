"""LoRA SFT and Frozen-Teacher Self-Distillation training loop with exact accum, GradScaler tracking, and full resume."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from finreason_lab.data import build_non_thinking_example, load_jsonl, sha256_file
from finreason_lab.distill import compute_lora_delta_norm, teacher_forward_logits
from finreason_lab.losses import (
    conflict_aware_self_distillation_loss,
    masked_cross_entropy,
    self_distillation_loss,
)


@dataclass
class TrainConfig:
    """Configuration for Stage 0+ LoRA SFT / KD training."""

    run_name: str
    model_name_or_path: str
    model_revision: str
    manifest_path: str
    output_dir: str
    seed: int = 42
    learning_rate: float = 5e-5
    num_epochs: int = 1
    max_seq_len: int = 2048
    micro_batch_size: int = 2
    grad_accum_steps: int = 4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    use_kd: bool = False
    kd_weight: float = 0.8
    kd_temperature: float = 1.0
    kd_chunk_size: int = 512
    kd_mode: str = "fixed"
    kd_surprise_threshold: float = 1.07576
    kd_high_conflict_weight: float = 0.2
    kd_low_conflict_weight: float = 0.8
    kd_permute_seed: int = 42
    dtype: str = "auto"
    loss_reduction_policy: str = "per_sample_mean_over_window"
    save_checkpoint_fractions: list[float] = field(default_factory=lambda: [0.5, 1.0])
    save_checkpoint_epochs: list[float] | None = None
    resume_from_checkpoint: str | None = None

    @classmethod
    def from_yaml(
        cls,
        yaml_path: Path,
        manifest_path: str,
        output_dir: str,
        use_kd: bool = False,
        run_name: str | None = None,
        resume_from_checkpoint: str | None = None,
    ) -> "TrainConfig":
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        m = cfg["model"]
        l = cfg["lora"]
        t = cfg["training"]
        d = cfg["distillation"]
        ckpt_epochs = t.get("save_checkpoint_epochs")
        ckpt_fracs = t.get("save_checkpoint_fractions", [0.5, 1.0])
        return cls(
            run_name=run_name or cfg.get("run_name", "finreason_run"),
            model_name_or_path=m["name_or_path"],
            model_revision=m["revision"],
            manifest_path=manifest_path,
            output_dir=output_dir,
            seed=int(t["seed"]),
            learning_rate=float(t["learning_rate"]),
            num_epochs=int(t["num_epochs"]),
            max_seq_len=int(t["max_seq_len"]),
            micro_batch_size=int(t["micro_batch_size"]),
            grad_accum_steps=int(t["grad_accum_steps"]),
            warmup_ratio=float(t["warmup_ratio"]),
            weight_decay=float(t["weight_decay"]),
            max_grad_norm=float(t["max_grad_norm"]),
            lora_r=int(l["r"]),
            lora_alpha=int(l["alpha"]),
            lora_dropout=float(l["dropout"]),
            target_modules=list(l["target_modules"]),
            use_kd=use_kd,
            kd_weight=float(d["kd_weight"]),
            kd_temperature=float(d["temperature"]),
            kd_chunk_size=int(d["chunk_size"]),
            kd_mode=str(d.get("kd_mode", "fixed")),
            kd_surprise_threshold=float(d.get("surprise_threshold", 1.07576)),
            kd_high_conflict_weight=float(d.get("high_conflict_weight", 0.2)),
            kd_low_conflict_weight=float(d.get("low_conflict_weight", 0.8)),
            kd_permute_seed=int(d.get("permute_seed", 42)),
            dtype=str(m.get("dtype", "auto")),
            loss_reduction_policy=str(t.get("loss_reduction_policy", "per_sample_mean_over_window")),
            save_checkpoint_fractions=[float(x) for x in ckpt_fracs],
            save_checkpoint_epochs=[float(x) for x in ckpt_epochs] if ckpt_epochs is not None else None,
            resume_from_checkpoint=resume_from_checkpoint,
        )


class TokenizedSFTDataset(Dataset):
    """In-memory dataset of non-thinking tokenized prompt+target pairs."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.examples: list[dict[str, Any]] = []
        self.truncated_count = 0
        self.total_supervised_tokens = 0
        self.total_non_pad_tokens = 0

        for r in rows:
            ex = build_non_thinking_example(
                tokenizer=tokenizer,
                user_prompt=r["prompt"],
                assistant_target=r["target"],
                max_length=max_length,
            )
            if ex["truncated"]:
                self.truncated_count += 1
            self.total_supervised_tokens += ex["supervised_tokens"]
            self.total_non_pad_tokens += len(ex["input_ids"])
            self.examples.append(ex)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.examples[idx]


def collate_sft_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, x in enumerate(batch):
        seq_len = len(x["input_ids"])
        input_ids[i, :seq_len] = torch.tensor(x["input_ids"], dtype=torch.long)
        attention_mask[i, :seq_len] = torch.tensor(x["attention_mask"], dtype=torch.long)
        labels[i, :seq_len] = torch.tensor(x["labels"], dtype=torch.long)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _resolve_dtype(dtype_str: str) -> torch.dtype:
    if dtype_str == "auto":
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            return torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        return torch.float32
    return {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16}.get(
        dtype_str.lower(), torch.float32
    )


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "uncommitted_or_no_git"


def compute_source_tree_sha256(src_dir: Path | None = None) -> str:
    """Deterministic SHA256 digest of all package Python sources for non-git/Colab traceability."""
    root = src_dir or Path(__file__).resolve().parent
    h = hashlib.sha256()
    for py_path in sorted(root.rglob("*.py")):
        rel = str(py_path.relative_to(root)).replace("\\", "/")
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(py_path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _base_param_checksum(model: torch.nn.Module) -> float:
    total = 0.0
    for name, p in model.named_parameters():
        if not p.requires_grad and "lora_" not in name:
            total += float(p.detach().float().abs().sum().item())
    return total


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_grad_accum_window_divisor(batch_idx: int, total_batches: int, grad_accum_steps: int) -> int:
    """Return exact micro-batch count in the accumulation window containing `batch_idx`.

    Fixes incomplete final windows so every micro-batch in that tail window receives equal weight
    1 / window_size (instead of dividing earlier tail batches by full `grad_accum_steps`).
    """
    window_start = (batch_idx // grad_accum_steps) * grad_accum_steps
    return max(1, min(grad_accum_steps, total_batches - window_start))


def _resolve_checkpoint_step_targets(
    config: TrainConfig, steps_per_epoch: int, total_steps: int
) -> dict[int, float]:
    """Map optimizer step indices to checkpoint milestones (fraction of total or explicit epochs)."""
    targets: dict[int, float] = {}
    if config.save_checkpoint_epochs:
        for ep in sorted(set(float(e) for e in config.save_checkpoint_epochs)):
            if 0.0 < ep <= float(config.num_epochs) + 1e-9:
                step_idx = max(1, min(total_steps, int(round(ep * steps_per_epoch))))
                targets[step_idx] = ep
        return targets
    for frac in sorted(set(float(f) for f in config.save_checkpoint_fractions)):
        if 0.0 < frac < 1.0:
            step_idx = max(1, min(total_steps, int(round(frac * total_steps))))
            targets[step_idx] = frac
    return targets


def _epoch_ordered_loader(
    dataset: TokenizedSFTDataset,
    epoch: int,
    seed: int,
    micro_batch_size: int,
    pad_token_id: int,
) -> DataLoader:
    """Deterministic per-epoch sample order enabling exact batch-level checkpoint resume."""
    indices = list(range(len(dataset)))
    random.Random(seed + epoch).shuffle(indices)
    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=micro_batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_sft_batch(b, pad_token_id=pad_token_id),
    )


def _save_training_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    epoch: int,
    next_batch_idx: int,
    global_step: int,
    attempted_steps: int,
    completed_optimizer_steps: int,
    skipped_optimizer_steps: int,
    step_logs: list[dict[str, Any]],
    saved_checkpoints: list[dict[str, Any]],
    kd_stats_state: dict[str, float | int] | None = None,
) -> None:
    """Save adapter weights alongside full optimizer, scheduler, GradScaler, RNG, and position state."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    state = {
        "epoch": epoch,
        "next_batch_idx": next_batch_idx,
        "global_step": global_step,
        "attempted_steps": attempted_steps,
        "completed_optimizer_steps": completed_optimizer_steps,
        "skipped_optimizer_steps": skipped_optimizer_steps,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "rng_state_python": random.getstate(),
        "rng_state_torch": torch.get_rng_state(),
        "rng_state_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "step_logs": step_logs,
        "saved_checkpoints": saved_checkpoints,
        "kd_stats_state": kd_stats_state or {},
    }
    torch.save(state, ckpt_dir / "trainer_state.pt")


def run_sft(
    config: TrainConfig,
    model_override: torch.nn.Module | None = None,
    tokenizer_override: Any | None = None,
    verify_reload: bool = True,
) -> dict[str, Any]:
    """Execute LoRA SFT (or frozen-teacher KD SFT) with exact window reduction and resume support."""
    _set_seed(config.seed)
    out_dir = Path(config.output_dir)
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"{config.run_name}_{uuid.uuid4().hex[:8]}"
    torch_dtype = _resolve_dtype(config.dtype) if model_override is None else next(model_override.parameters()).dtype
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model_override is None
        else next(model_override.parameters()).device
    )

    if tokenizer_override is not None:
        tokenizer = tokenizer_override
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, revision=config.model_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    manifest_path = Path(config.manifest_path)
    rows = load_jsonl(manifest_path)
    dataset = TokenizedSFTDataset(rows, tokenizer=tokenizer, max_length=config.max_seq_len)
    if len(dataset) == 0:
        raise ValueError(f"Empty dataset loaded from {manifest_path}")

    batches_per_epoch = math.ceil(len(dataset) / config.micro_batch_size)
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / config.grad_accum_steps))
    total_steps = steps_per_epoch * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)

    if model_override is not None:
        base_model = model_override
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            config.model_name_or_path,
            revision=config.model_revision,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
        ).to(device)
        if device.type == "cuda":
            base_model.gradient_checkpointing_enable()
            base_model.enable_input_require_grads()
            base_model.config.use_cache = False

    resume_dir = Path(config.resume_from_checkpoint) if config.resume_from_checkpoint else None
    if resume_dir is not None:
        model = PeftModel.from_pretrained(base_model, resume_dir, is_trainable=True).to(device)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules,
            bias="none",
        )
        model = get_peft_model(base_model, lora_cfg)
    model.train()

    use_fp16_amp = device.type == "cuda" and torch_dtype == torch.float16
    use_bf16_amp = device.type == "cuda" and torch_dtype == torch.bfloat16
    if use_fp16_amp:
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_amp)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    base_checksum_before = _base_param_checksum(model)
    delta_norm_before = compute_lora_delta_norm(model)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    start_epoch = 0
    resume_batch_idx = 0
    global_step = 0
    attempted_steps = 0
    completed_optimizer_steps = 0
    skipped_optimizer_steps = 0
    step_logs: list[dict[str, Any]] = []
    saved_checkpoints: list[dict[str, Any]] = []
    kd_stats: dict[str, float | int] = {
        "sum_batch_lambda": 0.0,
        "sum_tok_lambda": 0.0,
        "sum_high_conflict_tokens": 0,
        "sum_batch_high_frac": 0.0,
        "sum_surprise_tok": 0.0,
        "total_valid_tokens_seen": 0,
        "total_batches_seen": 0,
    }

    if resume_dir is not None:
        state_file = resume_dir / "trainer_state.pt"
        if not state_file.exists():
            raise FileNotFoundError(f"Cannot resume: missing {state_file}")
        ckpt_state = torch.load(state_file, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(ckpt_state["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt_state["scheduler_state_dict"])
        if use_fp16_amp and ckpt_state.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt_state["scaler_state_dict"])
        start_epoch = int(ckpt_state["epoch"])
        resume_batch_idx = int(ckpt_state["next_batch_idx"])
        global_step = int(ckpt_state["global_step"])
        attempted_steps = int(ckpt_state.get("attempted_steps", global_step))
        completed_optimizer_steps = int(ckpt_state.get("completed_optimizer_steps", global_step))
        skipped_optimizer_steps = int(ckpt_state.get("skipped_optimizer_steps", 0))
        step_logs = list(ckpt_state.get("step_logs", []))
        saved_checkpoints = list(ckpt_state.get("saved_checkpoints", []))
        if ckpt_state.get("kd_stats_state"):
            kd_stats.update(ckpt_state["kd_stats_state"])
        random.setstate(ckpt_state["rng_state_python"])
        torch.set_rng_state(ckpt_state["rng_state_torch"])
        if torch.cuda.is_available() and ckpt_state.get("rng_state_cuda") is not None:
            torch.cuda.set_rng_state_all(ckpt_state["rng_state_cuda"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    log_path = out_dir / "training_log.jsonl"
    t0 = time.perf_counter()
    checkpoint_steps = _resolve_checkpoint_step_targets(config, steps_per_epoch, total_steps)

    log_mode = "a" if (resume_dir is not None and log_path.exists()) else "w"
    with log_path.open(log_mode, encoding="utf-8", newline="\n") as log_f:
        for epoch in range(start_epoch, config.num_epochs):
            loader = _epoch_ordered_loader(
                dataset=dataset,
                epoch=epoch,
                seed=config.seed,
                micro_batch_size=config.micro_batch_size,
                pad_token_id=int(tokenizer.pad_token_id),
            )
            num_batches = len(loader)
            optimizer.zero_grad(set_to_none=True)
            accum_ce = 0.0
            accum_kd = 0.0
            accum_total = 0.0
            accum_tokens = 0
            accum_batch_lambda = 0.0
            accum_tok_lambda = 0.0
            accum_high_tokens = 0
            accum_surprise_tok = 0.0
            micro_in_step = 0

            for batch_idx, batch in enumerate(loader):
                if epoch == start_epoch and batch_idx < resume_batch_idx:
                    continue

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                if config.use_kd:
                    with torch.amp.autocast("cuda", dtype=torch_dtype, enabled=(use_fp16_amp or use_bf16_amp)):
                        teacher_logits = teacher_forward_logits(model, input_ids=input_ids, attention_mask=attention_mask)
                        student_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                        if config.kd_mode in ("conflict_aware", "random_permuted"):
                            perm_gen = None
                            if config.kd_mode == "random_permuted":
                                perm_gen = torch.Generator(device="cpu").manual_seed(
                                    int(config.kd_permute_seed) + epoch * 100000 + batch_idx
                                )
                            loss_out = conflict_aware_self_distillation_loss(
                                student_logits=student_out.logits,
                                teacher_logits=teacher_logits,
                                labels=labels,
                                threshold=config.kd_surprise_threshold,
                                high_conflict_weight=config.kd_high_conflict_weight,
                                low_conflict_weight=config.kd_low_conflict_weight,
                                temperature=config.kd_temperature,
                                chunk_size=config.kd_chunk_size,
                                random_permute=(config.kd_mode == "random_permuted"),
                                permute_generator=perm_gen,
                            )
                        else:
                            loss_out = self_distillation_loss(
                                student_logits=student_out.logits,
                                teacher_logits=teacher_logits,
                                labels=labels,
                                kd_weight=config.kd_weight,
                                temperature=config.kd_temperature,
                                chunk_size=config.kd_chunk_size,
                            )
                    loss = loss_out.total_loss
                    ce_val = float(loss_out.ce_loss.detach().item())
                    kd_val = float(loss_out.kd_loss.detach().item())
                    valid_toks = loss_out.num_valid_tokens
                    eff_lam = float(loss_out.effective_kd_weight) if loss_out.effective_kd_weight is not None else float(config.kd_weight)
                    hi_toks = int(loss_out.high_conflict_tokens or 0)
                    mean_sur = float(loss_out.mean_teacher_surprise or 0.0)
                    del teacher_logits, student_out, loss_out
                else:
                    with torch.amp.autocast("cuda", dtype=torch_dtype, enabled=(use_fp16_amp or use_bf16_amp)):
                        student_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                        loss, valid_toks = masked_cross_entropy(student_out.logits, labels)
                    ce_val = float(loss.detach().item())
                    kd_val = 0.0
                    eff_lam = 0.0
                    hi_toks = 0
                    mean_sur = 0.0
                    del student_out

                is_last_batch = batch_idx == (num_batches - 1)
                micro_in_step += 1
                denom = compute_grad_accum_window_divisor(batch_idx, num_batches, config.grad_accum_steps)
                scaled_loss = loss / denom
                if use_fp16_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                accum_ce += ce_val
                accum_kd += kd_val
                accum_total += float(loss.detach().item())
                accum_tokens += valid_toks
                accum_batch_lambda += eff_lam
                accum_tok_lambda += eff_lam * valid_toks
                accum_high_tokens += hi_toks
                accum_surprise_tok += mean_sur * valid_toks

                kd_stats["sum_batch_lambda"] = float(kd_stats["sum_batch_lambda"]) + eff_lam
                kd_stats["sum_tok_lambda"] = float(kd_stats["sum_tok_lambda"]) + eff_lam * valid_toks
                kd_stats["sum_high_conflict_tokens"] = int(kd_stats["sum_high_conflict_tokens"]) + hi_toks
                kd_stats["sum_batch_high_frac"] = float(kd_stats["sum_batch_high_frac"]) + (hi_toks / max(1, valid_toks))
                kd_stats["sum_surprise_tok"] = float(kd_stats["sum_surprise_tok"]) + mean_sur * valid_toks
                kd_stats["total_valid_tokens_seen"] = int(kd_stats["total_valid_tokens_seen"]) + valid_toks
                kd_stats["total_batches_seen"] = int(kd_stats["total_batches_seen"]) + 1

                if (batch_idx + 1) % config.grad_accum_steps == 0 or is_last_batch:
                    if use_fp16_amp:
                        scaler.unscale_(optimizer)
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], config.max_grad_norm
                        ).item()
                    )
                    attempted_steps += 1
                    step_skipped = False
                    if use_fp16_amp:
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        step_skipped = scaler.get_scale() < scale_before
                        if step_skipped:
                            skipped_optimizer_steps += 1
                    else:
                        optimizer.step()

                    if not step_skipped:
                        completed_optimizer_steps += 1
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    entry = {
                        "step": global_step,
                        "epoch": epoch + (batch_idx + 1) / num_batches,
                        "loss": accum_total / micro_in_step,
                        "ce_loss": accum_ce / micro_in_step,
                        "kd_loss": accum_kd / micro_in_step,
                        "effective_kd_weight_step_sample_mean": accum_batch_lambda / micro_in_step,
                        "effective_kd_weight_step_token_mean": (accum_tok_lambda / accum_tokens) if accum_tokens > 0 else 0.0,
                        "high_conflict_token_fraction_step": (accum_high_tokens / accum_tokens) if accum_tokens > 0 else 0.0,
                        "mean_teacher_surprise_step": (accum_surprise_tok / accum_tokens) if accum_tokens > 0 else 0.0,
                        "grad_norm": grad_norm,
                        "lr": float(scheduler.get_last_lr()[0]),
                        "supervised_tokens_step": accum_tokens,
                        "window_divisor": denom,
                        "optimizer_step_skipped": step_skipped,
                        "scaler_scale": float(scaler.get_scale()) if use_fp16_amp else 1.0,
                    }
                    step_logs.append(entry)
                    log_f.write(json.dumps(entry) + "\n")
                    log_f.flush()
                    print(
                        f"  [sft] step {global_step}/{total_steps} loss={entry['loss']:.4f}"
                        + (" (SKIPPED_INF_NAN)" if step_skipped else ""),
                        flush=True,
                    )

                    if global_step in checkpoint_steps:
                        ckpt_dir = out_dir / f"checkpoint_step_{global_step}"
                        milestone = checkpoint_steps[global_step]
                        next_ep = epoch + 1 if is_last_batch else epoch
                        next_b = 0 if is_last_batch else (batch_idx + 1)
                        ckpt_info = {
                            "step": global_step,
                            "fraction": global_step / total_steps,
                            "milestone": milestone,
                            "epoch": entry["epoch"],
                            "path": str(ckpt_dir),
                            "lora_delta_norm": compute_lora_delta_norm(model),
                        }
                        saved_checkpoints.append(ckpt_info)
                        _save_training_checkpoint(
                            ckpt_dir=ckpt_dir,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            scaler=scaler,
                            epoch=next_ep,
                            next_batch_idx=next_b,
                            global_step=global_step,
                            attempted_steps=attempted_steps,
                            completed_optimizer_steps=completed_optimizer_steps,
                            skipped_optimizer_steps=skipped_optimizer_steps,
                            step_logs=step_logs,
                            saved_checkpoints=saved_checkpoints,
                            kd_stats_state=dict(kd_stats),
                        )

                    accum_ce = accum_kd = accum_total = 0.0
                    accum_batch_lambda = accum_tok_lambda = accum_surprise_tok = 0.0
                    accum_tokens = accum_high_tokens = 0
                    micro_in_step = 0

    wall_time = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
    )

    base_checksum_after = _base_param_checksum(model)
    delta_norm_after = compute_lora_delta_norm(model)
    assert abs(base_checksum_before - base_checksum_after) < 1e-3, "Frozen base weights unexpectedly modified!"
    if completed_optimizer_steps > 0:
        assert delta_norm_after > delta_norm_before, "LoRA adapter parameters did not update!"

    model.save_pretrained(adapter_dir)
    adapter_weights_file = adapter_dir / "adapter_model.safetensors"
    if not adapter_weights_file.exists():
        adapter_weights_file = adapter_dir / "adapter_model.bin"
    adapter_hash = sha256_file(adapter_weights_file) if adapter_weights_file.exists() else "unknown"

    reload_max_logit_diff: float | None = None
    if verify_reload:
        model.eval()
        probe_loader = _epoch_ordered_loader(
            dataset=dataset,
            epoch=0,
            seed=config.seed,
            micro_batch_size=config.micro_batch_size,
            pad_token_id=int(tokenizer.pad_token_id),
        )
        probe = next(iter(probe_loader))
        p_ids = probe["input_ids"][:1, :64].to(device)
        p_mask = probe["attention_mask"][:1, :64].to(device)
        with torch.no_grad():
            logits_before = model(input_ids=p_ids, attention_mask=p_mask, use_cache=False).logits.detach().cpu()

        if model_override is not None:
            unwrapped = model.unload() if hasattr(model, "unload") else base_model
            reloaded = PeftModel.from_pretrained(unwrapped, adapter_dir).to(device)
        else:
            del model, base_model, optimizer, scheduler
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            fresh_base = AutoModelForCausalLM.from_pretrained(
                config.model_name_or_path,
                revision=config.model_revision,
                dtype=torch_dtype,
                low_cpu_mem_usage=True,
            ).to(device)
            reloaded = PeftModel.from_pretrained(fresh_base, adapter_dir).to(device)
        reloaded.eval()
        with torch.no_grad():
            logits_after = reloaded(input_ids=p_ids, attention_mask=p_mask, use_cache=False).logits.detach().cpu()
        reload_max_logit_diff = float((logits_before.float() - logits_after.float()).abs().max().item())
        if model_override is None:
            del reloaded
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    meta = {
        "run_id": run_id,
        "git_sha": _git_sha(),
        "source_tree_sha256": compute_source_tree_sha256(),
        "resumed_from": str(resume_dir) if resume_dir else None,
        "config": asdict(config),
        "manifest_sha256": sha256_file(manifest_path),
        "sample_ids": [r["id"] for r in rows],
        "num_examples": len(dataset),
        "truncated_examples": dataset.truncated_count,
        "supervised_tokens_total": dataset.total_supervised_tokens,
        "non_pad_tokens_total": dataset.total_non_pad_tokens,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_ratio": trainable_params / total_params,
        "base_checksum_before": base_checksum_before,
        "base_checksum_after": base_checksum_after,
        "base_weights_frozen_verified": abs(base_checksum_before - base_checksum_after) < 1e-3,
        "lora_delta_norm_before": delta_norm_before,
        "lora_delta_norm_after": delta_norm_after,
        "steps": global_step,
        "attempted_steps": attempted_steps,
        "completed_optimizer_steps": completed_optimizer_steps,
        "skipped_optimizer_steps": skipped_optimizer_steps,
        "final_loss": step_logs[-1]["loss"] if step_logs else None,
        "final_ce_loss": step_logs[-1]["ce_loss"] if step_logs else None,
        "final_kd_loss": step_logs[-1]["kd_loss"] if step_logs else None,
        "effective_kd_weight_sample_mean": (
            float(kd_stats["sum_batch_lambda"]) / int(kd_stats["total_batches_seen"])
            if int(kd_stats["total_batches_seen"]) > 0
            else None
        ),
        "effective_kd_weight_global_token": (
            float(kd_stats["sum_tok_lambda"]) / int(kd_stats["total_valid_tokens_seen"])
            if int(kd_stats["total_valid_tokens_seen"]) > 0
            else None
        ),
        "high_conflict_token_fraction": (
            int(kd_stats["sum_high_conflict_tokens"]) / int(kd_stats["total_valid_tokens_seen"])
            if int(kd_stats["total_valid_tokens_seen"]) > 0
            else None
        ),
        "high_conflict_sample_mean_fraction": (
            float(kd_stats["sum_batch_high_frac"]) / int(kd_stats["total_batches_seen"])
            if int(kd_stats["total_batches_seen"]) > 0
            else None
        ),
        "mean_teacher_surprise_global_token": (
            float(kd_stats["sum_surprise_tok"]) / int(kd_stats["total_valid_tokens_seen"])
            if int(kd_stats["total_valid_tokens_seen"]) > 0
            else None
        ),
        "wall_time_sec": wall_time,
        "tokens_per_sec": (dataset.total_non_pad_tokens * config.num_epochs) / max(wall_time, 1e-6),
        "peak_vram_mb": peak_vram_mb,
        "hardware": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "CPU",
        "adapter_dir": str(adapter_dir),
        "adapter_sha256": adapter_hash,
        "intermediate_checkpoints": saved_checkpoints,
        "reload_max_logit_diff": reload_max_logit_diff,
        "software_versions": {"torch": torch.__version__},
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
