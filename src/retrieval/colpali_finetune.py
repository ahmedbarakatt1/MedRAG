"""LoRA domain-adaptation fine-tuning of ColPali (vidore/colpali-v1.3-hf) on MIMIC-CXR.

ColPali was originally pre-trained on PDFs, slides, and document screenshots (ViDoRe).
Because chest radiographs are grayscale medical images paired with clinical terminology,
zero-shot ColPali exhibits a significant domain gap. This trainer adapts ColPali via
LoRA (r=16, alpha=32) using symmetric in-batch length-normalized MaxSim InfoNCE loss.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import ColPaliForRetrieval, ColPaliProcessor, get_cosine_schedule_with_warmup

from src.config import ColPaliLoRAConfig
from src.retrieval.base import load_pil_rgb
from src.retrieval.colpali_retriever import batched_maxsim_score


class MIMICCXRPairDataset(Dataset):
    """Dataset of `(PIL Image, report_text)` pairs for contrastive ColPali LoRA fine-tuning."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        return {
            "image": load_pil_rgb(row["image_path"]),
            "text": str(row["report_text"])[:900],
        }


def symmetric_maxsim_infonce_loss(
    query_embs: torch.Tensor,
    query_mask: torch.Tensor,
    doc_embs: torch.Tensor,
    temperature: float = 0.05,
) -> torch.Tensor:
    """
    Differentiable symmetric in-batch MaxSim InfoNCE loss.

    Args:
        query_embs: [B, L_q, D] L2-normalized query token embeddings
        query_mask: [B, L_q] attention mask (1 for valid tokens, 0 for padding)
        doc_embs:   [B, L_d, D] L2-normalized image patch embeddings
        temperature: Softmax temperature scaling (default 0.05)
    """
    # Pairwise dot products: [B_q, B_d, L_q, L_d]
    sim = torch.einsum("iqd,jkd->ijqk", query_embs.float(), doc_embs.float())
    max_over_patches = sim.max(dim=-1).values  # [B_q, B_d, L_q]
    mask = query_mask.float().unsqueeze(1)  # [B_q, 1, L_q]
    denom = mask.sum(dim=-1).clamp(min=1.0)  # [B_q, 1]
    score_matrix = (max_over_patches * mask).sum(dim=-1) / denom  # [B_q, B_d]

    logits = score_matrix / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss_t2i = F.cross_entropy(logits, labels)
    loss_i2t = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_t2i + loss_i2t)


@torch.inference_mode()
def _evaluate_val_retrieval(
    model: torch.nn.Module,
    processor: ColPaliProcessor,
    val_df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 16,
    max_length: int = 192,
) -> Dict[str, float]:
    model.eval()
    img_chunks = []
    q_list = []

    for i in range(0, len(val_df), batch_size):
        sub = val_df.iloc[i: i + batch_size]
        imgs = [load_pil_rgb(p) for p in sub["image_path"].tolist()]
        txts = [str(t)[:900] for t in sub["report_text"].tolist()]

        img_in = processor(images=imgs).to(device)
        img_out = model(**img_in)
        img_e = F.normalize(img_out.embeddings, p=2, dim=-1).to(torch.bfloat16).cpu()
        img_chunks.append(img_e)

        txt_in = processor(text=txts).to(device)
        if txt_in["input_ids"].shape[1] > max_length:
            txt_in["input_ids"] = txt_in["input_ids"][:, :max_length]
            txt_in["attention_mask"] = txt_in["attention_mask"][:, :max_length]
        txt_out = model(**txt_in)
        txt_e = F.normalize(txt_out.embeddings, p=2, dim=-1).to(torch.bfloat16).cpu()
        for b in range(txt_e.shape[0]):
            vlen = int(txt_in["attention_mask"][b].sum().item())
            q_list.append(txt_e[b, :vlen])

    doc_embs = torch.cat(img_chunks, dim=0)
    scores = batched_maxsim_score(q_list, doc_embs, doc_chunk_size=128, device=device)

    n = scores.shape[0]
    r1 = r5 = r10 = mrr = 0.0
    for i in range(n):
        ranked = np.argsort(-scores[i])
        pos = int(np.where(ranked == i)[0][0]) + 1
        if pos <= 1:
            r1 += 1.0
        if pos <= 5:
            r5 += 1.0
        if pos <= 10:
            r10 += 1.0
        mrr += 1.0 / pos

    return {
        "val_recall@1": round(r1 / n, 4),
        "val_recall@5": round(r5 / n, 4),
        "val_recall@10": round(r10 / n, 4),
        "val_mrr": round(mrr / n, 4),
    }


def finetune_colpali_lora(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: Path,
    model_id: str = "vidore/colpali-v1.3-hf",
    cfg: ColPaliLoRAConfig | None = None,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    """Fine-tune ColPali on MIMIC-CXR using LoRA and save the best adapter checkpoint."""
    cfg = cfg or ColPaliLoRAConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    processor = ColPaliProcessor.from_pretrained(model_id)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    # Auto-adapt batch size & QLoRA for available GPU VRAM (G4 96GB / A100 80GB / L4 24GB / T4 15GB)
    eff_batch = cfg.batch_size
    eff_accum = cfg.grad_accum_steps
    load_kwargs: Dict[str, Any] = {
        "device_map": device if device.type == "cuda" else None,
    }
    if 0 < total_vram_gb < 20.0:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            import subprocess, sys
            print("[ColPali LoRA] Installing bitsandbytes for 4-bit QLoRA...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes"])
        from transformers import BitsAndBytesConfig
        eff_batch = 2
        eff_accum = max(1, (cfg.batch_size * cfg.grad_accum_steps) // eff_batch)
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=amp_dtype,
            bnb_4bit_use_double_quant=True,
        )
        print(f"[ColPali LoRA] Detected {total_vram_gb:.1f} GB VRAM -> enabling 4-bit QLoRA (batch={eff_batch}, accum={eff_accum}, dtype={amp_dtype})")
    else:
        load_kwargs["torch_dtype"] = amp_dtype
        if 0 < total_vram_gb < 45.0:
            eff_batch = min(cfg.batch_size, 4)
            eff_accum = max(1, (cfg.batch_size * cfg.grad_accum_steps) // eff_batch)
            print(f"[ColPali LoRA] Detected {total_vram_gb:.1f} GB VRAM -> BF16 LoRA (batch={eff_batch}, accum={eff_accum})")

    base_model = ColPaliForRetrieval.from_pretrained(model_id, **load_kwargs)

    # Enable activation/gradient checkpointing cleanly
    if hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            try:
                base_model.gradient_checkpointing_enable()
            except Exception:
                pass

    # Dynamically verify target modules exist
    available_linear_names = {
        name.split(".")[-1]
        for name, mod in base_model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    targets = [t for t in cfg.target_modules if t in available_linear_names]
    if "embedding_proj_layer" in available_linear_names:
        targets.append("embedding_proj_layer")
    if "custom_text_proj" in available_linear_names:
        targets.append("custom_text_proj")

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=targets,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"[ColPali LoRA] Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%) | targets={targets}")

    # Evaluate zero-shot validation baseline before epoch 1
    history: Dict[str, Any] = {
        "model_id": model_id,
        "trainable_params": int(trainable),
        "total_params": int(total),
        "target_modules": targets,
        "epochs": [],
        "step_losses": [],
    }
    zs_metrics = _evaluate_val_retrieval(model, processor, val_df, device, batch_size=16, max_length=cfg.max_text_length)
    print(f"[ColPali LoRA] Epoch 0 (Zero-Shot): {zs_metrics}")
    history["epochs"].append({"epoch": 0, "train_loss": None, **zs_metrics})

    dataset = MIMICCXRPairDataset(train_df)

    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
        return {
            "images": [b["image"] for b in batch],
            "texts": [b["text"] for b in batch],
        }

    loader = DataLoader(
        dataset,
        batch_size=eff_batch,
        shuffle=True,
        drop_last=True,
        collate_fn=_collate,
        num_workers=2,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    total_opt_steps = max(1, math.ceil(len(loader) / eff_accum) * cfg.num_epochs)
    warmup_steps = max(1, int(total_opt_steps * cfg.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    best_mrr = zs_metrics["val_mrr"]
    t_start = time.perf_counter()
    global_step = 0
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(loader, desc=f"ColPali LoRA Epoch {epoch}/{cfg.num_epochs}")
        for step, batch in enumerate(pbar, start=1):
            img_in = processor(images=batch["images"]).to(device)
            txt_in = processor(text=batch["texts"]).to(device)
            if txt_in["input_ids"].shape[1] > cfg.max_text_length:
                txt_in["input_ids"] = txt_in["input_ids"][:, :cfg.max_text_length]
                txt_in["attention_mask"] = txt_in["attention_mask"][:, :cfg.max_text_length]

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                img_out = model(**img_in)
                txt_out = model(**txt_in)
                doc_embs = F.normalize(img_out.embeddings, p=2, dim=-1)
                qry_embs = F.normalize(txt_out.embeddings, p=2, dim=-1)
                loss = symmetric_maxsim_infonce_loss(
                    qry_embs, txt_in["attention_mask"], doc_embs, temperature=cfg.temperature
                )
                scaled_loss = loss / eff_accum

            scaler.scale(scaled_loss).backward()
            raw_loss = float(loss.item())
            running_loss += raw_loss
            n_batches += 1

            if step % eff_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                history["step_losses"].append({"step": global_step, "epoch": epoch, "loss": round(raw_loss, 4)})
                pbar.set_postfix(loss=f"{raw_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        avg_loss = round(running_loss / max(1, n_batches), 4)
        val_metrics = _evaluate_val_retrieval(model, processor, val_df, device, batch_size=16, max_length=cfg.max_text_length)
        print(f"[ColPali LoRA] Epoch {epoch}: train_loss={avg_loss:.4f} | {val_metrics}")
        history["epochs"].append({"epoch": epoch, "train_loss": avg_loss, **val_metrics})

        if val_metrics["val_mrr"] >= best_mrr:
            best_mrr = val_metrics["val_mrr"]
            model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)

    # Always ensure final checkpoint saved if val didn't beat baseline
    if not (output_dir / "adapter_config.json").exists():
        model.save_pretrained(output_dir)
        processor.save_pretrained(output_dir)

    history["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    history["best_val_mrr"] = best_mrr
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    del model, base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return history
