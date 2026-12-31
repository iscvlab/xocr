#!/usr/bin/env python3
"""Colab G4-96G O1 VLM Benchmark Runner (vLLM continuous batching + CU cap guard)."""

import difflib
import gc
import gzip
import hashlib
import json
import math
import os
import shutil
import tarfile
import time
from pathlib import Path

CONTENT_BENCH_DIR = Path("/content/xocr_bench")
DRIVE_RECEIPT_DIR = Path("/content/drive/MyDrive/Colab Notebooks/XOCR_v3_O1_Receipts")
DEFAULT_CU_PER_HR = 12.5
MAX_CU_CAP = 22.0
MODEL_LOAD_OVERHEAD_S = 180.0
MIN_PROBE_OVERHEAD_S = 120.0
FLOOR_LOAD_OVERHEAD_S = 60.0
FLOOR_PROBE_OVERHEAD_S = 30.0
MIN_STRATIFIED_PAGES = 200
MAX_STRATIFIED_PAGES = 400


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def gate_hardware_and_stage(tar_paths: list[str], checksums: dict[str, str]) -> dict:
    """Cell 1: Fail-closed G4-96G GPU gate, >=30GB /content check, safe tar extract."""
    import torch

    assert torch.cuda.is_available(), "CUDA GPU is required for Colab O1 benchmark"
    props = torch.cuda.get_device_properties(0)
    dev_name = torch.cuda.get_device_name(0)
    assert props.total_memory >= 20 * (1024 ** 3), f"Expected >=20 GB BF16 GPU (L4/A100/G4), got {props.total_memory}"
    assert torch.cuda.is_bf16_supported(), "GPU must support bfloat16"
    assert "T4" not in dev_name.upper(), f"Refusing T4 fallback GPU: {dev_name}"
    print(f"[Hardware Gate PASS] GPU={dev_name} | VRAM={props.total_memory / (1024 ** 3):.1f} GB")

    free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
    assert free_gb >= 30.0, f"Need >=30 GB free in /content/, got {free_gb:.1f} GB"

    CONTENT_BENCH_DIR.mkdir(parents=True, exist_ok=True)
    for raw_tar in tar_paths:
        t_path = Path(raw_tar)
        assert t_path.name in checksums, f"Missing SHA-256 entry for {t_path.name} in manifest"
        actual = _sha256_file(t_path)
        expected = checksums[t_path.name].lower()
        assert actual == expected, f"SHA-256 mismatch for {t_path.name}: {actual} != {expected}"
        with tarfile.open(t_path, "r:*") as tf:
            tf.extractall(path=CONTENT_BENCH_DIR, filter="data")

    staged_files = [str(p) for p in CONTENT_BENCH_DIR.rglob("*") if p.is_file()]
    assert staged_files, "No staged files found under /content/xocr_bench/"
    for fp in staged_files:
        assert fp.startswith("/content/") and not fp.startswith("/content/drive/"), f"Bad path: {fp}"
    return {"gpu": dev_name, "vram_gb": round(props.total_memory / (1024 ** 3), 2), "files": len(staged_files)}


def _release_vllm_vram(llm=None, opened_imgs=()) -> None:
    """Close opened PIL images and release vLLM/CUDA allocations between models."""
    for im in opened_imgs:
        try:
            im.close()
        except Exception:  # nosec B110
            pass
    if llm is not None:
        del llm
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel  # type: ignore

        destroy_model_parallel()
    except ImportError:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except ImportError:
        pass


def _format_qwen_vl_prompt(prompt_txt: str) -> str:
    """Wrap raw user text in official Qwen2-VL / Qwen2.5-VL chat template with image placeholder."""
    if "<|image_pad|>" in prompt_txt:
        return prompt_txt
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        f"{prompt_txt}<|im_end|>\n<|im_start|>assistant\n"
    )


def _trigram_f1(pred: str, gt: str) -> float:
    p = " ".join((pred or "").lower().split())
    g = " ".join((gt or "").lower().split())
    if not g:
        return 0.0
    if len(p) < 3 or len(g) < 3:
        return 1.0 if p == g else 0.0
    pset = {p[i:i + 3] for i in range(len(p) - 2)}
    gset = {g[i:i + 3] for i in range(len(g) - 2)}
    inter = len(pset & gset)
    prec = inter / max(len(pset), 1)
    rec = inter / max(len(gset), 1)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _compute_text_metrics(preds: list[str], prompts: list[dict]) -> dict:
    """Compute token F1, trigram F1, EditSim%, non-empty stats, and per-dataset breakdown."""
    non_empty = sum(1 for t in preds if (t or "").strip())
    tot_chars = sum(len((t or "").strip()) for t in preds)
    f1s, tri_f1s, edits = [], [], []
    by_ds: dict[str, dict[str, list[float]]] = {}
    for pred, item in zip(preds, prompts):
        gt = str(item.get("gt_text") or "").strip()
        if not gt:
            continue
        p_clean = (pred or "").strip()
        ptoks = set(p_clean.lower().split())
        gtoks = set(gt.lower().split())
        if not gtoks:
            continue
        inter = len(ptoks & gtoks)
        prec = inter / max(len(ptoks), 1)
        rec = inter / len(gtoks)
        tf1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        trif1 = _trigram_f1(p_clean, gt)
        ed = difflib.SequenceMatcher(None, p_clean[:1500].lower(), gt[:1500].lower(), autojunk=False).ratio()
        f1s.append(tf1)
        tri_f1s.append(trif1)
        edits.append(ed)
        ds = str(item.get("dataset") or "default")
        bucket = by_ds.setdefault(ds, {"tok": [], "tri": [], "ed": []})
        bucket["tok"].append(tf1)
        bucket["tri"].append(trif1)
        bucket["ed"].append(ed)
    ds_summary = {
        ds: {
            "count": len(vals["ed"]),
            "mean_edit_sim_pct": round(100.0 * sum(vals["ed"]) / len(vals["ed"]), 2),
            "mean_trigram_f1_pct": round(100.0 * sum(vals["tri"]) / len(vals["tri"]), 2),
            "mean_combined_pct": round(
                50.0 * (sum(vals["ed"]) + sum(vals["tri"])) / len(vals["ed"]), 2
            ),
            "mean_token_f1": round(sum(vals["tok"]) / len(vals["tok"]), 4),
        }
        for ds, vals in sorted(by_ds.items())
        if vals["ed"]
    }
    return {
        "non_empty": non_empty,
        "total_chars": tot_chars,
        "mean_token_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "mean_edit_sim_pct": round(100.0 * sum(edits) / len(edits), 2) if edits else None,
        "mean_trigram_f1_pct": round(100.0 * sum(tri_f1s) / len(tri_f1s), 2) if tri_f1s else None,
        "mean_combined_pct": (
            round(50.0 * (sum(edits) + sum(tri_f1s)) / len(edits), 2) if edits else None
        ),
        "gt_scored_count": len(f1s),
        "by_dataset": ds_summary,
    }


def save_predictions_gz(model_tag: str, prompts: list[dict], texts: list[str]) -> Path:
    """Save compact gzipped JSONL predictions to /content receipts for lossless offline scoring."""
    local_dir = CONTENT_BENCH_DIR / "receipts"
    local_dir.mkdir(parents=True, exist_ok=True)
    out_gz = local_dir / f"o1_preds_{model_tag}.jsonl.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as gz:
        for item, pred in zip(prompts, texts):
            rec = {
                "dataset": item.get("dataset", "unknown"),
                "task": item.get("task", "unknown"),
                "doc_id": item.get("doc_id", Path(str(item.get("image_path", ""))).name),
                "pred": pred or "",
            }
            gz.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_gz


def run_vllm_continuous_batch(
    model_id: str,
    prompts: list[dict],
    max_pixels: int = 1_284_505,
    chunk_size: int = 128,
) -> dict:
    """Run vLLM continuous batching with Qwen-VL chat template, chunked PIL load, FP8 KV cache & cleanup."""
    from PIL import Image
    from vllm import LLM, SamplingParams

    llm = None
    opened_imgs = []
    try:
        for item in prompts:
            img_p = str(item["image_path"])
            assert img_p.startswith("/content/") and not img_p.startswith("/content/drive/"), f"Bad path: {img_p}"

        import torch

        is_awq = "AWQ" in model_id.upper()
        cc_maj, cc_min = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (8, 0)
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if torch.cuda.is_available()
            else 80.0
        )
        # Default to native BF16/FP16 KV cache ("auto"): unscaled kv_cache_dtype="fp8"
        # corrupts Qwen2.5-VL multimodal attention without calibrated KV scales.
        req_kv = os.environ.get("XOCR_VLLM_KV_CACHE_DTYPE", "auto").strip().lower()
        can_fp8 = cc_maj > 8 or (cc_maj == 8 and cc_min >= 9)
        kv_dtype = "fp8" if (req_kv == "fp8" and can_fp8) else "auto"
        is_compact_vram = vram_gb < 30.0
        eff_max_px = min(int(max_pixels), 786_432) if is_compact_vram else int(max_pixels)
        llm_kw = {
            "model": model_id,
            "dtype": "float16" if is_awq else "bfloat16",
            "kv_cache_dtype": kv_dtype,
            "mm_processor_kwargs": {"max_pixels": eff_max_px},
            "max_model_len": 4096 if (is_compact_vram or is_awq) else 8192,
            "gpu_memory_utilization": 0.92 if is_compact_vram else 0.90,
        }
        if kv_dtype == "fp8":
            llm_kw["calculate_kv_scales"] = True
        if is_compact_vram or is_awq:
            llm_kw["max_num_seqs"] = 16
        if is_compact_vram:
            llm_kw["enforce_eager"] = True
        t0 = time.perf_counter()
        llm = LLM(**llm_kw)
        sampling = SamplingParams(temperature=0.0, max_tokens=2048, repetition_penalty=1.05)
        texts = []
        step = max(1, min(int(chunk_size), 64) if (is_compact_vram or is_awq) else int(chunk_size))
        for start in range(0, len(prompts), step):
            batch_items = prompts[start:start + step]
            vllm_inputs = []
            opened_imgs = []
            try:
                for item in batch_items:
                    pil_img = Image.open(str(item["image_path"])).convert("RGB")
                    opened_imgs.append(pil_img)
                    raw_p = str(item.get("prompt") or "Extract all document text and tables as Markdown.")
                    vllm_inputs.append(
                        {"prompt": _format_qwen_vl_prompt(raw_p), "multi_modal_data": {"image": pil_img}}
                    )
                outputs = llm.generate(vllm_inputs, sampling)
                texts.extend(out.outputs[0].text if out.outputs else "" for out in outputs)
            finally:
                for im in opened_imgs:
                    try:
                        im.close()
                    except Exception:  # nosec B110
                        pass
                opened_imgs = []

        elapsed_s = round(time.perf_counter() - t0, 3)
        metrics = _compute_text_metrics(texts, prompts)
        return {
            "model_id": model_id,
            "count": len(texts),
            "elapsed_s": elapsed_s,
            "pages_per_sec": round(len(texts) / max(elapsed_s, 1e-3), 3),
            **metrics,
            "texts": texts,
        }
    finally:
        _release_vllm_vram(llm=llm, opened_imgs=opened_imgs)
        llm = None


def calibrate_cu_and_run_72b(
    omnidoc_prompts: list[dict],
    aec_prompts: list[dict],
    spent_cu_so_far: float,
    cu_per_hr: float = DEFAULT_CU_PER_HR,
    load_overhead_s: float = MODEL_LOAD_OVERHEAD_S,
    probe_overhead_s: float = MIN_PROBE_OVERHEAD_S,
) -> dict:
    """Live n=10 CU-meter gate keeping 72B-AWQ strictly <=22 CU inside 15-25 CU cap."""
    spent, rate = float(spent_cu_so_far), float(cu_per_hr)
    raw_load_s, raw_probe_s = float(load_overhead_s), float(probe_overhead_s)
    if not all(math.isfinite(v) for v in (spent, rate, raw_load_s, raw_probe_s)):
        raise ValueError("CU budget parameters must be finite numbers.")
    if spent < 0.0 or rate <= 0.0 or raw_load_s < 0.0 or raw_probe_s < 0.0:
        raise ValueError("CU spent/overheads must be >= 0 and cu_per_hr must be > 0.")

    eff_load_s = max(raw_load_s, FLOOR_LOAD_OVERHEAD_S)
    eff_probe_s = max(raw_probe_s, FLOOR_PROBE_OVERHEAD_S)
    load_cu = (eff_load_s / 3600.0) * rate
    min_probe_cu = ((eff_load_s + eff_probe_s) / 3600.0) * rate
    pre_remaining_cu = MAX_CU_CAP - spent
    if not omnidoc_prompts or pre_remaining_cu <= 0.0 or pre_remaining_cu < min_probe_cu:
        return {
            "mode": "skipped_budget_exhausted",
            "probe_cu": 0.0,
            "load_reserve_cu": round(load_cu, 4),
            "remaining_cu_pre_probe": round(max(0.0, pre_remaining_cu), 4),
            "min_probe_cu_required": round(min_probe_cu, 4),
            "total_cu": round(spent, 3),
            "pages_evaluated": 0,
        }

    probe_n = min(10, len(omnidoc_prompts))
    probe_res = run_vllm_continuous_batch("Qwen/Qwen2.5-VL-72B-Instruct-AWQ", omnidoc_prompts[:probe_n])
    probe_elapsed_s = float(probe_res["elapsed_s"])
    sec_per_page = probe_elapsed_s / max(probe_n, 1)
    probe_cu = (probe_elapsed_s / 3600.0) * rate
    remaining_for_rest_cu = MAX_CU_CAP - spent - probe_cu - load_cu

    pool = omnidoc_prompts[probe_n:] + aec_prompts
    if not pool or remaining_for_rest_cu <= 0.0:
        selected = []
        mode = "probe_only_no_pool" if not pool else "probe_only_budget_capped"
    else:
        max_pages = int((remaining_for_rest_cu / rate) * 3600.0 / max(sec_per_page, 1e-3))
        if max_pages >= len(pool):
            selected = pool
            mode = "full"
        elif max_pages < MIN_STRATIFIED_PAGES:
            selected = []
            mode = "probe_only_below_min_stratified_200"
        else:
            target_n = min(max_pages, MAX_STRATIFIED_PAGES, len(pool))
            selected = [pool[int(i * len(pool) / target_n)] for i in range(target_n)]
            mode = f"stratified_{len(selected)}"

    rest_res = (
        run_vllm_continuous_batch("Qwen/Qwen2.5-VL-72B-Instruct-AWQ", selected)
        if selected
        else {"count": 0, "elapsed_s": 0.0, "texts": []}
    )
    total_cu = round(spent + probe_cu + (float(rest_res["elapsed_s"]) / 3600.0) * rate, 3)
    assert total_cu <= MAX_CU_CAP, f"Projected CU {total_cu} exceeded cap {MAX_CU_CAP}"
    all_prompts = omnidoc_prompts[:probe_n] + selected
    all_texts = list(probe_res.get("texts") or []) + list(rest_res.get("texts") or [])
    eval_metrics = _compute_text_metrics(all_texts, all_prompts) if all_texts else {}
    preds_gz = None
    if all_texts and any((t or "").strip() for t in all_texts):
        try:
            preds_gz = str(save_predictions_gz("qwen25_vl_72b_awq", all_prompts, all_texts))
        except Exception:  # nosec B110
            preds_gz = None
    return {
        "mode": mode,
        "probe_cu": round(probe_cu, 4),
        "load_reserve_cu": round(load_cu, 4),
        "total_cu": total_cu,
        "pages_evaluated": probe_res["count"] + rest_res["count"],
        **eval_metrics,
        **({"preds_gz": preds_gz} if preds_gz else {}),
    }


def _maybe_unassign_runtime() -> bool:
    """Unassign Colab hardware runtime whenever AUTO_UNASSIGN=1."""
    if os.environ.get("AUTO_UNASSIGN", "0") != "1":
        return False
    from google.colab import runtime  # type: ignore

    runtime.unassign()
    return True


def flush_receipt_checkpoint(receipt_payload: dict) -> Path:
    """Persist intermediate receipt JSON + SHA-256 to /content and Drive without unassigning."""
    local_dir = CONTENT_BENCH_DIR / "receipts"
    local_json = local_dir / "o1_benchmark_receipt.json"
    local_dir.mkdir(parents=True, exist_ok=True)
    local_json.write_text(json.dumps(receipt_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (local_dir / "o1_benchmark_receipt.sha256").write_text(
        f"{_sha256_file(local_json)}  {local_json.name}\n", encoding="utf-8"
    )
    if DRIVE_RECEIPT_DIR.parent.exists():
        DRIVE_RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
        for p in local_dir.iterdir():
            if p.is_file():
                shutil.copy2(p, DRIVE_RECEIPT_DIR / p.name)
    if hasattr(os, "sync"):
        os.sync()
    return local_json


def sync_receipts_and_teardown(receipt_payload: dict) -> Path:
    """Flush compact JSON/SHA-256 receipts to Drive and unconditionally honor AUTO_UNASSIGN=1."""
    try:
        return flush_receipt_checkpoint(receipt_payload)
    finally:
        _maybe_unassign_runtime()
