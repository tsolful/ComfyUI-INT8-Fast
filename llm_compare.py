"""Compare a quantized LLM / text encoder against its bf16 reference, end to end.

Both CLIPs encode the same texts (teacher-forced, the full sequence in one pass):
  * final hidden state: relL2 and cosine per token (what a text encoder hands on)
  * next-token logits through lm_head: perplexity of both, KL(ref || quant) per token,
    top-1 agreement, worst-position KL
Reference log-probs are kept on the CPU (fp16) so only one model needs to be resident at a time.
"""

import logging
import math
import os

import torch

import comfy.model_management


def _ids(tokens):
    rows = next(iter(tokens.values())) if isinstance(tokens, dict) else tokens
    out = []
    for row in rows:
        out.extend(int(t[0]) for t in row if isinstance(t[0], int))
    return out


def _head(clip):
    m = clip.cond_stage_model
    inner = getattr(m, m.clip) if hasattr(m, "clip") else m
    tr = getattr(inner, "transformer", inner)
    model = getattr(tr, "model", tr)
    head = getattr(model, "lm_head", None)
    if head is None:
        head = getattr(model, "embed_tokens", None)   # tied embeddings
    if head is None:
        raise RuntimeError("LLM compare: no lm_head / embed_tokens found on this CLIP.")
    return head


@torch.no_grad()
def _logprobs(head, h, device, rows=512):
    """h [S, H] -> log-softmax [S, V] fp32 (chunked over positions)."""
    out = []
    w = getattr(head, "weight", None)
    for i in range(0, h.shape[0], rows):
        x = h[i:i + rows].to(device)
        if isinstance(head, torch.nn.Embedding) or head.__class__.__name__.endswith("Embedding"):
            lg = x.float() @ w.to(device=device, dtype=torch.float32).T
        else:
            lg = head(x.to(torch.bfloat16 if device.type == "cuda" else torch.float32)).float()
        out.append(torch.log_softmax(lg, dim=-1))
        del x, lg
    return torch.cat(out, 0)


def _texts(text, corpus_file, chunks, chunk_chars=6000):
    items = [t.strip() for t in (text or "").split("\n---\n") if t.strip()]
    path = (corpus_file or "").strip().strip('"')
    if path:
        if not os.path.isfile(path):
            logging.warning(f"LLM compare: corpus_file not found: {path}")
        else:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                body = f.read()
            parts = [body[i:i + chunk_chars] for i in range(0, len(body), chunk_chars)]
            parts = [p for p in parts if p.strip()]
            if len(parts) > chunks:
                step = len(parts) / float(chunks)
                parts = [parts[int(i * step)] for i in range(chunks)]
            items += parts
    return items


class LLMQuantCompare:
    """End-to-end bf16 vs quantized comparison: PPL, KL, top-1 agreement, hidden-state drift."""

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "compare"
    OUTPUT_NODE = True
    CATEGORY = "loaders"
    DESCRIPTION = ("Encode the same texts with a bf16 reference CLIP/LLM and a quantized one and report "
                   "perplexity (both), KL divergence, top-1 next-token agreement and final hidden-state "
                   "relL2 / cosine. Texts are separated by a line with only '---'.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip_reference": ("CLIP", {"tooltip": "The bf16 model (reference)."}),
            "clip_quantized": ("CLIP", {"tooltip": "The quantized model to test (same architecture / tokenizer)."}),
            "texts": ("STRING", {"multiline": True, "default": "", "tooltip": "Evaluation texts, separated by a line containing only ---. Use text that was NOT in the calibration set for a fair test."}),
            "corpus_file": ("STRING", {"default": "", "tooltip": "Optional UTF-8 text file; split into ~1500-token chunks."}),
            "corpus_chunks": ("INT", {"default": 8, "min": 0, "max": 256}),
        }, "optional": {
            "chat_template": ("BOOLEAN", {"default": False, "tooltip": "False = raw text (standard perplexity). True = each text wrapped in the model's chat turn, as CLIP Text Encode does."}),
        }}

    @torch.no_grad()
    def compare(self, clip_reference, clip_quantized, texts, corpus_file="", corpus_chunks=8, chat_template=False):
        items = _texts(texts, corpus_file, int(corpus_chunks))
        if not items:
            raise RuntimeError("LLM compare: no texts (fill 'texts' or 'corpus_file').")
        device = comfy.model_management.get_torch_device()

        # pass 1: reference
        ref = []
        for i, t in enumerate(items):
            tok = clip_reference.tokenize(t) if chat_template else clip_reference.tokenize(t, skip_template=True)
            ids = _ids(tok)
            h = clip_reference.encode_from_tokens(tok)[0].float().cpu()      # [S, H]
            lp = _logprobs(_head(clip_reference), h, device).half().cpu()
            ref.append((tok, ids, h, lp))
            logging.info(f"LLM compare: reference {i + 1}/{len(items)} ({len(ids)} tokens)")
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()

        # pass 2: quantized
        nll_r = nll_q = kl_sum = 0.0
        agree = n_pred = 0
        rel_sum = cos_sum = 0.0
        n_tok = 0
        worst_kl = 0.0
        per_text = []
        for i, (tok, ids, h_r, lp_r) in enumerate(ref):
            h_q = clip_quantized.encode_from_tokens(tok)[0].float().cpu()
            s = min(h_q.shape[0], h_r.shape[0])
            d = (h_q[:s] - h_r[:s])
            rel = (d.norm(dim=-1) / h_r[:s].norm(dim=-1).clamp(min=1e-12))
            cos = torch.nn.functional.cosine_similarity(h_q[:s], h_r[:s], dim=-1)
            rel_sum += float(rel.sum())
            cos_sum += float(cos.sum())
            n_tok += s
            lp_q = _logprobs(_head(clip_quantized), h_q[:s], device)
            lr = lp_r[:s].to(device).float()
            kl = (lr.exp() * (lr - lp_q)).sum(-1)                              # [S]
            tgt = torch.tensor(ids[1:s], device=device)
            k = tgt.numel()
            t_nll_r = float(-lr[:k].gather(1, tgt[:, None]).sum())
            t_nll_q = float(-lp_q[:k].gather(1, tgt[:, None]).sum())
            t_agree = int((lr[:k].argmax(-1) == lp_q[:k].argmax(-1)).sum())
            nll_r += t_nll_r
            nll_q += t_nll_q
            kl_sum += float(kl[:k].sum())
            agree += t_agree
            n_pred += k
            worst_kl = max(worst_kl, float(kl.max()))
            per_text.append((len(ids), math.exp(t_nll_r / max(k, 1)), math.exp(t_nll_q / max(k, 1)),
                             float(kl[:k].mean()), 100.0 * t_agree / max(k, 1), float(rel.mean()), float(cos.mean())))
            logging.info(f"LLM compare: quantized {i + 1}/{len(ref)}")
            del lp_q, lr, kl

        ppl_r = math.exp(nll_r / max(n_pred, 1))
        ppl_q = math.exp(nll_q / max(n_pred, 1))
        lines = [
            f"Texts: {len(items)}, predicted tokens: {n_pred}, {'chat template' if chat_template else 'raw text'}",
            f"Perplexity  reference {ppl_r:.4f}   quantized {ppl_q:.4f}   delta {100 * (ppl_q / ppl_r - 1):+.2f}%",
            f"KL(ref||quant) mean {kl_sum / max(n_pred, 1):.5f} nats/token   worst position {worst_kl:.4f}",
            f"Top-1 next-token agreement {100.0 * agree / max(n_pred, 1):.2f}%",
            f"Final hidden state  relL2 {rel_sum / max(n_tok, 1):.4f}   cosine {cos_sum / max(n_tok, 1):.5f}",
            "",
            "per text: tokens | PPL ref | PPL quant | KL | top-1 % | relL2 | cos",
        ]
        for j, (n, pr, pq, klm, ag, rl, cs) in enumerate(per_text):
            lines.append(f"  {j + 1:3d}: {n:5d} | {pr:8.3f} | {pq:8.3f} | {klm:.5f} | {ag:6.2f} | {rl:.4f} | {cs:.5f}")
        report = "\n".join(lines)
        logging.info("LLM compare:\n" + report)
        return {"ui": {"text": [report]}, "result": (report,)}
