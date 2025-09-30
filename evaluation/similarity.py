import argparse
import glob
import os
import gc
import json
import random
from typing import List, Optional, Dict
from tqdm import tqdm
import traceback
import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM


def move_to_model_device(batch, model):
    dev = next(model.parameters()).device
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(dev, non_blocking=True)
        else:
            out[k] = torch.as_tensor(v).to(dev, non_blocking=True)
    return out

def cleanup():
    """Aggressive cleanup; a best-effort. The real isolation is the per-exp subprocess."""
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        torch.cuda.ipc_collect()
    except Exception:
        pass
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            torch.distributed.barrier()
        except Exception:
            pass


class AnchorDataset(Dataset):
    def __init__(self, filepath, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length

        with open(filepath, "r", encoding="utf-8") as f:
            all_lines = [json.loads(line) for line in f if line.strip()]

        self.data = all_lines

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        text = sample["question"]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

def make_anchor_dataloader(filepath, tokenizer, batch_size=1):
    def _collate_fn(batch):
        return tokenizer.pad(batch, padding=True, return_tensors="pt")
    dataset = AnchorDataset(filepath, tokenizer)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_fn)


def hsic(X, Y):
    n = X.shape[0]
    H = torch.eye(n, device=X.device, dtype=X.dtype) - (1.0 / n) * torch.ones((n, n), device=X.device, dtype=X.dtype)
    K = X @ X.T
    L = Y @ Y.T
    Kc = H @ K @ H
    Lc = H @ L @ H
    return torch.trace(((Kc @ Lc) / ((n - 1) ** 2)).to(torch.float32))

def linear_cka(X, Y, eps: float = 1e-12):
    X = X.to(torch.float64)
    Y = Y.to(torch.float64)
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    C_xy = Xc.T @ Yc
    C_xx = Xc.T @ Xc
    C_yy = Yc.T @ Yc
    num = (C_xy ** 2).sum()
    den = torch.sqrt((C_xx ** 2).sum().clamp_min(eps) * (C_yy ** 2).sum().clamp_min(eps))
    out = (num / den).to(torch.float32)
    return out

@torch.inference_mode()
def extract_layerwise_reps(model, dataloader, pool: str = "mean", include_embedding: bool = False) -> List[torch.Tensor]:
    model.eval()
    reps_per_layer: List[Optional[List[torch.Tensor]]] = []
    first_pass = True
    for batch in tqdm(dataloader, desc="Collecting layerwise reps"):
        device = next(model.parameters()).device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hiddens = outputs.hidden_states
        start_idx = 0 if include_embedding else 1
        if first_pass:
            L = len(hiddens) - start_idx
            reps_per_layer = [[] for _ in range(L)]
            first_pass = False

        for li, h in enumerate(hiddens[start_idx:]):
            h = h.to(torch.float32)
            if pool == "mean":
                if attention_mask is not None:
                    mask = attention_mask.to(torch.float32).unsqueeze(-1)
                    masked = h * mask
                    denom = mask.sum(dim=1).clamp_min(1.0)
                    pooled = (masked.sum(dim=1) / denom)
                else:
                    pooled = h.mean(dim=1)
            elif pool == "cls_last":
                if attention_mask is not None:
                    last_idx = attention_mask.sum(dim=1).clamp_min(1) - 1
                    batch_idx = torch.arange(h.size(0), device=h.device)
                    pooled = h[batch_idx, last_idx, :]
                else:
                    pooled = h[:, -1, :]
            else:
                raise ValueError(f"Unknown pool='{pool}'")

            reps_per_layer[li].append(pooled.to('cpu', non_blocking=True))

    reps_per_layer = [torch.cat(chunks, dim=0) for chunks in reps_per_layer]
    return reps_per_layer

def compute_cka_layerwise(reps1_layers, reps2_layers) -> Dict:
    L1, L2 = len(reps1_layers), len(reps2_layers)
    if L1 != L2:
        print(f"Warning: Different number of layers ({L1} vs {L2}). Use min(L1, L2).")
    L = min(L1, L2)
    per_layer = []
    per_layer_numel = []
    for i in range(L):
        per_layer.append(float(linear_cka(reps1_layers[i], reps2_layers[i]).item()))
        per_layer_numel.append(reps1_layers[i].numel())
    total = float(sum(per_layer))
    overall = {
        "mean": float(torch.tensor(per_layer).mean().item()) if per_layer else float("nan"),
        "weighted_mean": (total / sum(per_layer_numel)) if per_layer_numel else float("nan"),
        "median": float(torch.tensor(per_layer).median().item()) if per_layer else float("nan"),
        "min": float(min(per_layer)) if per_layer else float("nan"),
        "max": float(max(per_layer)) if per_layer else float("nan"),
        "sum": total,
    }
    return {"per_layer": per_layer, "per_layer_numel": per_layer_numel, "overall": overall}


@torch.inference_mode()
def compute_kl(baseline_model, edited_model, dataloader):
    baseline_model.eval()
    edited_model.eval()
    total_kl = 0.0
    total_tokens = 0.0
    for batch in tqdm(dataloader, desc="Computing KL"):
        batch_base = move_to_model_device(batch, baseline_model)
        batch_edit = move_to_model_device(batch, edited_model)
        logits_base = baseline_model(**batch_base).logits.float()
        logits_edit = edited_model(**batch_edit).logits.float()
        logits_base = logits_base[:, :-1, :]
        logits_edit = logits_edit[:, :-1, :]
        attn = batch_base.get("attention_mask")
        if attn is not None:
            mask = attn[:, 1:]
        else:
            mask = torch.ones(logits_base.shape[:2], device=logits_base.device)
        if logits_edit.device != logits_base.device:
            logits_edit = logits_edit.to(logits_base.device, non_blocking=True)
        mask = mask.to(logits_base.device, non_blocking=True).to(torch.float32)
        logP = F.log_softmax(logits_edit, dim=-1)
        logQ = F.log_softmax(logits_base, dim=-1)
        P = logP.exp()
        kl_tok = (P * (logP - logQ)).sum(dim=-1)
        kl_sum = (kl_tok * mask).sum()
        total_kl += kl_sum.item()
        total_tokens += mask.sum().item()
    return {
        'mean_kl': total_kl / total_tokens if total_tokens > 0 else float("nan"),
        'total_kl': total_kl,
        'total_tokens': total_tokens,
    }


def compute_l2_layerwise(baseline_model, edited_model):
    base_params = dict(baseline_model.named_parameters())
    edit_params = dict(edited_model.named_parameters())
    per_layer, per_layer_numel, names = [], [], []
    for name in base_params.keys():
        if name not in edit_params:
            continue
        b = base_params[name].detach().to("cpu", copy=True)
        e = edit_params[name].detach().to("cpu", copy=True)
        if b.shape != e.shape:
            continue
        diff = (b - e).float()
        per_layer.append(float((diff * diff).sum().item()))
        per_layer_numel.append(b.numel())
        names.append(name)
    overall = {
        "mean": float(torch.tensor(per_layer).mean().item()) if per_layer else float("nan"),
        "weighted_mean": (float(torch.tensor(per_layer).dot(torch.tensor(per_layer_numel).float()).item()) / sum(per_layer_numel)) if per_layer_numel else float("nan"),
        "median": float(torch.tensor(per_layer).median().item()) if per_layer else float("nan"),
        "min": float(min(per_layer)) if per_layer else float("nan"),
        "max": float(max(per_layer)) if per_layer else float("nan"),
        "sum": float(sum(per_layer)) if per_layer else float("nan"),
    }
    return {"per_layer": per_layer, "per_layer_numel": per_layer_numel, "names": names, "overall": overall}


def _make_labels_from_batch(input_ids: torch.Tensor,
                            attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
    labels = input_ids.clone()
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask == 0, -100)
    return labels

@torch.no_grad()
def _param_diff_cpu(baseline_model, edited_model):
    base_params = dict(baseline_model.named_parameters())
    edit_params = dict(edited_model.named_parameters())
    names, diffs, numels = [], [], []
    for name, bp in base_params.items():
        ep = edit_params.get(name, None)
        if ep is None or bp.shape != ep.shape:
            continue
        d = (ep.detach().to("cpu", copy=True) - bp.detach().to("cpu", copy=True)).float()
        names.append(name)
        diffs.append(d)
        numels.append(d.numel())
    return names, diffs, numels

def _amp_autocast_for_dtype(dtype: torch.dtype):
    if dtype in (torch.float16, torch.bfloat16):
        return torch.cuda.amp.autocast(dtype=dtype)
    class _noop:
        def __enter__(self): return None
        def __exit__(self, a, b, c): return False
    return _noop()

def _zero_grads_(model):
    for p in model.parameters():
        if p.grad is not None:
            p.grad = None

def _accumulate_empirical_fisher_diag(model, dataloader, max_batches: Optional[int] = None) -> Dict[str, torch.Tensor]:
    model.eval()
    fisher_sums: Dict[str, torch.Tensor] = {}
    denom = 0.0
    with torch.enable_grad():
        try:
            first_param = next(model.parameters())
            param_dtype = first_param.dtype
            param_device = first_param.device
        except StopIteration:
            raise RuntimeError("Model has no parameters.")
        batches_done = 0
        for batch in tqdm(dataloader, desc="Estimating empirical Fisher"):
            if max_batches is not None and batches_done >= max_batches:
                break
            batches_done += 1
            input_ids = batch["input_ids"].to(param_device, non_blocking=True)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(param_device, non_blocking=True)
            labels = _make_labels_from_batch(input_ids, attention_mask)
            _zero_grads_(model)
            with _amp_autocast_for_dtype(param_dtype):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss
            valid_mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
            valid_tokens = valid_mask.sum().item()
            loss.backward()
            for name, p in model.named_parameters():
                if p.grad is None:
                    continue
                g = p.grad.detach()
                g2 = (g * g).float().to("cpu")
                if name not in fisher_sums:
                    fisher_sums[name] = g2.clone()
                else:
                    fisher_sums[name].add_(g2)
            denom += float(valid_tokens)
    if denom > 0:
        for name in fisher_sums.keys():
            fisher_sums[name].div_(denom)
    return fisher_sums

def compute_fisher_layerwise(baseline_model, edited_model, dataloader, max_batches: Optional[int] = 10) -> Dict:
    fisher_diag = _accumulate_empirical_fisher_diag(baseline_model, dataloader, max_batches=max_batches)
    names, diffs, numels = _param_diff_cpu(baseline_model, edited_model)
    per_layer = []
    for name, d, n in zip(names, diffs, numels):
        Fd = fisher_diag.get(name, None)
        if Fd is None or Fd.shape != d.shape:
            per_layer.append(0.0)
            continue
        score = float((Fd * (d * d)).sum().item())
        per_layer.append(score)
    if per_layer:
        total = float(sum(per_layer))
        total_el = float(sum(numels))
        mean = float(torch.tensor(per_layer).mean().item())
        median = float(torch.tensor(per_layer).median().item())
        min_v = float(min(per_layer))
        max_v = float(max(per_layer))
        weighted_mean = total / max(total_el, 1.0)
    else:
        total = mean = median = min_v = max_v = weighted_mean = float("nan")
        total_el = 0.0
    return {
        "per_layer": per_layer,
        "per_layer_numel": numels,
        "names": names,
        "overall": {
            "mean": mean,
            "weighted_mean": weighted_mean,
            "median": median,
            "min": min_v,
            "max": max_v,
            "sum": total
        }
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Compute similarity between models (per-experiment subprocess)")
    parser.add_argument("--methods", nargs="+", default=["kl", "l2", "cka", "fisher"])
    parser.add_argument("--family_keys", nargs="+", required=True)
    parser.add_argument("--train_method", type=str, default="edit", choices=["edit", "unlearn"])
    parser.add_argument("--hugging_cache", type=str, default="")
    parser.add_argument("--edited_dir", type=str, default="")
    parser.add_argument("--save_root", type=str, default="")
    parser.add_argument("--anchor_path", type=str, default="")
    parser.add_argument("--max_fisher_batches", type=int, default=10)
    parser.add_argument("--timeout_per_exp", type=int, default=0, help="Seconds; 0 = no timeout")
    return parser.parse_args()

def run_one_experiment(exp_folder, matched_key, baseline_model_name, args):
    """
    This runs INSIDE a CHILD PROCESS. It creates/uses its own CUDA context and exits.
    """
    random.seed(1337)
    torch.manual_seed(1337)

    edited_dir = args.edited_dir
    hugging_cache = args.hugging_cache
    save_root = args.save_root
    anchor_path = args.anchor_path
    methods = set(args.methods)

    exp_path = os.path.join(edited_dir, exp_folder)
    exp_name = os.path.basename(exp_path)

    if args.train_method == "unlearn":
        full_match = glob.glob(os.path.join(exp_path, "checkpoint-*-full"))
        if full_match:
            exp_path = full_match[0]

    save_dir = os.path.join(save_root, matched_key, exp_name)
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"similarity_scores_{matched_key}.json")
    err_path = os.path.join(save_dir, "error.txt")

    try:
        print(f"[Child] Evaluating {exp_folder} | Baseline: {baseline_model_name}", flush=True)

        baseline_path = os.path.join(hugging_cache, baseline_model_name)

        # Local tokenizer (no globals crossing processes)
        tokenizer = AutoTokenizer.from_pretrained(baseline_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Load models in this process
        baseline_model = AutoModelForCausalLM.from_pretrained(
            baseline_path, device_map="auto", torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
        dataloader = make_anchor_dataloader(anchor_path, tokenizer, batch_size=1)
        edited_model = AutoModelForCausalLM.from_pretrained(
            exp_path, device_map="auto", torch_dtype=torch.float16, low_cpu_mem_usage=True
        )

        results = {}

        if "fisher" in methods:
            fisher_scores = compute_fisher_layerwise(
                baseline_model, edited_model, dataloader, max_batches=args.max_fisher_batches
            )
            results['fisher'] = fisher_scores
            print(f"[Child] {exp_folder} → Fisher={fisher_scores['overall']['mean']:.4f}")

        if ("cka" in methods) or ("kl" in methods):
            reps1_layers = extract_layerwise_reps(baseline_model, dataloader)
            reps2_layers = extract_layerwise_reps(edited_model, dataloader)

        if "cka" in methods:
            cka_scores = compute_cka_layerwise(reps1_layers, reps2_layers)
            results['cka'] = cka_scores
            print(f"[Child] {exp_folder} → CKA={cka_scores['overall']['mean']:.4f}")

        if "kl" in methods:
            kl_scores = compute_kl(baseline_model, edited_model, dataloader)
            results['kl'] = kl_scores
            print(f"[Child] {exp_folder} → KL(edit||base) mean={kl_scores['mean_kl']:.6f}")

        if "l2" in methods:
            l2_scores = compute_l2_layerwise(baseline_model, edited_model)
            results['l2'] = l2_scores
            print(f"[Child] {exp_folder} → L2={l2_scores['overall']['mean']:.4f}")

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[Child] Saved results for {matched_key} to {out_path}")

    except Exception as e:
        tb = traceback.format_exc()
        print(f"[Child] Skipping {exp_folder} due to error: {e}\n{tb}", flush=True)
        try:
            with open(err_path, "w") as ef:
                ef.write(f"Error: {e}\n\nTraceback:\n{tb}")
        except Exception:
            pass
    finally:
        # Best-effort cleanup (process exit will nuke CUDA context)
        try:
            del baseline_model
        except Exception:
            pass
        try:
            del edited_model
        except Exception:
            pass
        cleanup()

def main():
    args = parse_args()

    # Map family key -> HF model repo (baseline)
    all_family_map = {
        "llama3.2-1b": "llama-3.2-1b-instruct",
        "llama3_3b": "llama-3.2-3b-instruct",
        "llama3_8b": "llama-3-8b-instruct",
        "llama3_70b": "llama-3.3-70b-instruct",
        "qwq_32b": "QwQ-32B",
        "deepseek_8b": "deepseek_8b",
    }
    family_map = {k: v for k, v in all_family_map.items() if k in args.family_keys}

    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass

    edited_dir = args.edited_dir
    exp_folders = [f for f in sorted(os.listdir(edited_dir)) if os.path.isdir(os.path.join(edited_dir, f))]

    for exp_folder in exp_folders:
        exp_lower = exp_folder.lower()
        matched_key = None
        for key in family_map:
            if key in exp_lower:
                matched_key = key
                break
        if matched_key is None:
            continue

        baseline_model_name = family_map[matched_key]

        print(f"[Parent] Launching child for {exp_folder} (baseline: {baseline_model_name})", flush=True)
        p = mp.Process(target=run_one_experiment, args=(exp_folder, matched_key, baseline_model_name, args))
        p.start()

        if args.timeout_per_exp and args.timeout_per_exp > 0:
            start = time.time()
            while p.is_alive():
                time.sleep(1)
                if time.time() - start > args.timeout_per_exp:
                    print(f"[Parent] Timeout reached for {exp_folder}. Terminating child...", flush=True)
                    p.terminate()
                    p.join(timeout=10)
                    if p.is_alive():
                        print(f"[Parent] Killing child for {exp_folder}...", flush=True)
                        p.kill()
                        p.join()
                    break
            else:
                p.join()
        else:
            p.join()

        print(f"[Parent] Finished child for {exp_folder} with exit code {p.exitcode}", flush=True)

    print("[Parent] All experiments processed.")

if __name__ == "__main__":
    main()
