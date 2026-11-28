"""LoRA SFT and Frozen-Teacher Self-Distillation training loop with integrity & reload checks."""

from __future__ import annotations

import gc
import json
import math
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from finreason_lab.data import build_non_thinking_example, load_jsonl, sha256_file
from finreason_lab.distill import compute_lora_delta_norm, teacher_forward_logits
from finreason_lab.losses import masked_cross_entropy, self_distillation_loss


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
    dtype: str = "auto"
    save_checkpoint_fractions: list[float] = field(default_factory=lambda: [0.5, 1.0])

    @classmethod
    def from_yaml(
        cls,
        yaml_path: Path,
        manifest_path: str,
        output_dir: str,
        use_kd: bool = False,
        run_name: str | None = None,
    ) -> "TrainConfig":
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        m = cfg["model"]
        l = cfg["lora"]
        t = cfg["training"]
        d = cfg["distillation"]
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
            dtype=str(m.get("dtype", "auto")),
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


def _base_param_checksum(model: torch.nn.Module) -> float:
    total = 0.0
    for name, p in model.named_parameters():
        if not p.requires_grad and "lora_" not in name:
            total += float(p.detach().float().abs().sum().item())
    return total


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_sft(
    config: TrainConfig,
    model_override: torch.nn.Module | None = None,
    tokenizer_override: Any | None = None,
    verify_reload: bool = True,
) -> dict[str, Any]:
    """Execute LoRA SFT (or frozen-teacher KD SFT), save adapter, and verify base freeze + reload."""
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

    loader = DataLoader(
        dataset,
        batch_size=config.micro_batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_sft_batch(b, pad_token_id=int(tokenizer.pad_token_id)),
    )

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
        # Keep frozen base in FP16 while promoting trainable LoRA parameters to FP32 for GradScaler stability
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
    steps_per_epoch = max(1, math.ceil(len(loader) / config.grad_accum_steps))
    total_steps = steps_per_epoch * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    log_path = out_dir / "training_log.jsonl"
    t0 = time.perf_counter()
    global_step = 0
    step_logs: list[dict[str, Any]] = []
    checkpoint_fractions = sorted(
        {float(f) for f in config.save_checkpoint_fractions if 0.0 < float(f) < 1.0}
    )
    checkpoint_steps = {max(1, int(round(f * total_steps))): f for f in checkpoint_fractions}
    saved_checkpoints: list[dict[str, Any]] = []

    with log_path.open("w", encoding="utf-8", newline="\n") as log_f:
        for epoch in range(config.num_epochs):
            optimizer.zero_grad(set_to_none=True)
            accum_ce = 0.0
            accum_kd = 0.0
            accum_total = 0.0
            accum_tokens = 0
            micro_in_step = 0

            for batch_idx, batch in enumerate(loader):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                if config.use_kd:
                    teacher_logits = teacher_forward_logits(model, input_ids=input_ids, attention_mask=attention_mask)
                    with torch.amp.autocast("cuda", dtype=torch_dtype, enabled=(use_fp16_amp or use_bf16_amp)):
                        student_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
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
                else:
                    with torch.amp.autocast("cuda", dtype=torch_dtype, enabled=(use_fp16_amp or use_bf16_amp)):
                        student_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                        loss, valid_toks = masked_cross_entropy(student_out.logits, labels)
                    ce_val = float(loss.detach().item())
                    kd_val = 0.0

                is_last_batch = batch_idx == (len(loader) - 1)
                micro_in_step += 1
                denom = config.grad_accum_steps if not is_last_batch else micro_in_step
                scaled_loss = loss / max(1, denom)
                if use_fp16_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                accum_ce += ce_val
                accum_kd += kd_val
                accum_total += float(loss.detach().item())
                accum_tokens += valid_toks

                if (batch_idx + 1) % config.grad_accum_steps == 0 or is_last_batch:
                    if use_fp16_amp:
                        scaler.unscale_(optimizer)
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], config.max_grad_norm
                        ).item()
                    )
                    if use_fp16_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    entry = {
                        "step": global_step,
                        "epoch": epoch + (batch_idx + 1) / len(loader),
                        "loss": accum_total / micro_in_step,
                        "ce_loss": accum_ce / micro_in_step,
                        "kd_loss": accum_kd / micro_in_step,
                        "grad_norm": grad_norm,
                        "lr": float(scheduler.get_last_lr()[0]),
                        "supervised_tokens_step": accum_tokens,
                    }
                    step_logs.append(entry)
                    log_f.write(json.dumps(entry) + "\n")
                    print(f"  [sft] step {global_step}/{total_steps} loss={entry['loss']:.4f}", flush=True)
                    if global_step in checkpoint_steps:
                        ckpt_dir = out_dir / f"checkpoint_step_{global_step}"
                        ckpt_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(ckpt_dir)
                        saved_checkpoints.append(
                            {
                                "step": global_step,
                                "fraction": checkpoint_steps[global_step],
                                "path": str(ckpt_dir),
                                "lora_delta_norm": compute_lora_delta_norm(model),
                            }
                        )
                    accum_ce = accum_kd = accum_total = 0.0
                    accum_tokens = 0
                    micro_in_step = 0

    wall_time = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
    )

    base_checksum_after = _base_param_checksum(model)
    delta_norm_after = compute_lora_delta_norm(model)
    assert abs(base_checksum_before - base_checksum_after) < 1e-3, "Frozen base weights unexpectedly modified!"
    assert delta_norm_after > delta_norm_before, "LoRA adapter parameters did not update!"

    model.save_pretrained(adapter_dir)
    adapter_weights_file = adapter_dir / "adapter_model.safetensors"
    if not adapter_weights_file.exists():
        adapter_weights_file = adapter_dir / "adapter_model.bin"
    adapter_hash = sha256_file(adapter_weights_file) if adapter_weights_file.exists() else "unknown"

    reload_max_logit_diff: float | None = None
    if verify_reload:
        model.eval()
        probe = next(iter(loader))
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
        "final_loss": step_logs[-1]["loss"] if step_logs else None,
        "final_ce_loss": step_logs[-1]["ce_loss"] if step_logs else None,
        "final_kd_loss": step_logs[-1]["kd_loss"] if step_logs else None,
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
