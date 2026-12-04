"""Per-expert GPTQ for fused MoE expert banks [E, N, K].

Generic forward hooks cannot see which tokens a fused bank's experts receive,
so banks used to stay RTN. ComfyUI runs every expert through
`MoEExperts.expert_linear(x, i)` (comfy.ops, used by moe_experts_forward), so
wrapping that method on the bank instance gives exactly expert i's inputs:

  1. Calibration pass(es): per expert, H_i = sum x_rot^T x_rot over the tokens
     routed to it (ConvRot basis, like dense GPTQ). A bank's [E, K, K] Hessian
     stack is allocated lazily under the VRAM budget; banks that do not fit wait
     for the next pass. Experts see only ~top_k/E of the tokens, so use a large
     calibration corpus (tens of thousands of tokens).
  2. The whole bank is RTN-quantized ONCE (static per-group scales and ONE
     shared codebook, as the format requires); then each expert's rows are
     re-coded by GPTQ against its own Hessian with those static scales/levels.
     Experts with too few tokens keep RTN; experts whose tokens are fewer than K
     get proportionally stronger dampening.
  3. The output-proxy check per expert keeps RTN where GPTQ does not help.

Not sequential: expert Hessians come from the unquantized model (standard
GPTQ); dense layers keep the sequential mode of gptq_quant.run_gptq.
"""

import logging
import math

import torch

from .grouped_quant import (
    FORMAT_INT8, rotate_rows, quantize_grouped, verify_grouped_decoder, weight_error,
    comfy_compiler_off,
)
from .gptq_quant import (
    prepare_hinv, gptq_quantize_layer, _free_vram, _bump_reserved_vram, _restore_reserved_vram,
)


def bank_hessian_bytes(spec):
    e = int(spec.get("num_experts") or spec["shape"][0])
    k = int(spec["k"])
    return e * k * k * 4


def estimate(specs, budget_gb):
    budget = max(1, int(float(budget_gb) * (1 << 30)))
    total, passes, used = 0, 1, 0
    for sp in specs.values():
        need = bank_hessian_bytes(sp)
        total += need
        if used and used + need > budget:
            passes += 1
            used = 0
        used += need
    return total, (passes if specs else 0)


class ExpertHessianCollector:
    """Per-expert full input Hessians for fused banks, via MoEExperts.expert_linear."""

    def __init__(self, specs, budget_bytes, max_tokens, device):
        self.specs = specs
        self.budget = int(budget_bytes)
        self.max_tokens = int(max_tokens) if max_tokens else 0
        self.device = device
        self.H, self.n = {}, {}
        self.skip, self.called = set(), set()
        self.used = 0
        self.mods = []
        self.closed = False

    def install(self, mapping):
        for base, (_name, mod) in mapping.items():
            if not hasattr(mod, "expert_linear"):
                continue
            orig = mod.expert_linear

            def wrapped(input, i, _b=base, _orig=orig):
                try:
                    self._record(_b, int(i), input)
                except Exception as ex:  # never break the forward pass
                    logging.warning(f"MoE GPTQ: Hessian update failed for {_b}[{int(i)}]: {ex}")
                    self.skip.add(_b)
                return _orig(input, i)
            mod.expert_linear = wrapped  # instance attribute shadows the method
            self.mods.append(mod)
        return len(self.mods)

    def remove(self):
        for mod in self.mods:
            if "expert_linear" in mod.__dict__:
                del mod.__dict__["expert_linear"]
        self.mods = []

    @torch.no_grad()
    def _record(self, base, i, x):
        if self.closed or base in self.skip:
            return
        self.called.add(base)
        sp = self.specs[base]
        k = int(sp["k"])
        if x.shape[-1] != k:
            return
        H = self.H.get(base)
        if H is None:
            need = bank_hessian_bytes(sp)
            if self.used and self.used + need > self.budget:
                self.skip.add(base)  # next pass
                return
            e = int(sp.get("num_experts") or sp["shape"][0])
            H = torch.zeros((e, k, k), device=self.device, dtype=torch.float32)
            self.H[base] = H
            self.n[base] = [0] * e
            self.used += need
        have = self.n[base][i]
        if self.max_tokens and have >= self.max_tokens:
            return
        xr = rotate_rows(x.reshape(-1, k).to(device=self.device, dtype=torch.float32), sp["cg"])
        if self.max_tokens and have + xr.shape[0] > self.max_tokens:
            xr = xr[: self.max_tokens - have]
        H[i].addmm_(xr.T, xr)
        self.n[base][i] += int(xr.shape[0])

    def free(self, base=None):
        if base is None:
            self.H.clear()
            self.used = 0
        else:
            H = self.H.pop(base, None)
            if H is not None:
                self.used -= bank_hessian_bytes(self.specs[base])
            del H


@torch.no_grad()
def _solve_bank(label, base, sp, H, counts, kitchen, opts, device, damp, act_order, min_tokens,
                block, verified, measure_weights):
    src = sp["reader"].get(sp["src_key"])
    e_cnt, n_rows, k = (int(d) for d in src.shape)
    bits, group = sp["bits"], sp["group"]
    rtn = quantize_grouped(src, bits, group, opts["scale_dtype"], opts.get("codebook", True),
                           opts.get("scale_search", True), kitchen, device)
    cb = rtn.get("weight_codebook")
    sp_e = {kk: v for kk, v in sp.items() if kk not in ("num_experts", "reader", "src_key")}
    sp_e.update(n=n_rows, k=k, shape=(n_rows, k))
    if bits not in verified:
        ok, rel = verify_grouped_decoder(src[0], sp_e, kitchen, opts["scale_dtype"], opts.get("codebook", True),
                                         opts.get("scale_search", True), device)
        if not ok:
            raise RuntimeError(f"MoE GPTQ: {bits}-bit decoder disagrees with comfy-kitchen (rel {rel:.2e}); "
                               "use method=rtn.")
        verified.add(bits)

    out_w = rtn["weight"].clone()
    n_gptq = n_low = n_kept = 0
    er, eg = [], []
    for e in range(e_cnt):
        cnt = int(counts[e])
        if cnt < min_tokens:
            n_low += 1
            continue
        He = H[e]
        h_eval = He / cnt
        # few tokens for K columns: H is low-rank -> stronger dampening against over-fitting
        damp_e = damp if cnt >= k else min(0.2, damp * k / max(cnt, 1))
        try:
            prep = prepare_hinv(He.clone(), damp_e, act_order)
        except Exception as ex:
            logging.info(f"  [moe-gptq] {base}[{e}]: GPTQ skipped ({ex}); RTN")
            n_kept += 1
            continue
        sub = {"weight": rtn["weight"][e], "weight_s_rel": rtn["weight_s_rel"][e],
               "weight_s_channel": rtn["weight_s_channel"][e]}
        if cb is not None:
            sub["weight_codebook"] = cb
        parts, g = gptq_quantize_layer(src[e], sp_e, prep, h_eval, kitchen, opts, device, block=block,
                                       check_pack=(e == 0), eval_name="calibration", rtn=sub)
        del prep, h_eval
        er.append(g["out_rel_rtn"])
        if g["method"] == "gptq":
            out_w[e] = parts["weight"].reshape(out_w[e].shape)
            eg.append(g["out_rel_gptq"])
            n_gptq += 1
        else:
            eg.append(g["out_rel_rtn"])
            n_kept += 1
        del parts
    bank = {"weight": out_w, "weight_s_rel": rtn["weight_s_rel"], "weight_s_channel": rtn["weight_s_channel"]}
    if cb is not None:
        bank["weight_codebook"] = cb
    toks = sorted(int(c) for c in counts)
    rec = {"method": "gptq_moe", "experts": e_cnt, "experts_gptq": n_gptq, "experts_kept_rtn": n_kept,
           "experts_low_tokens_rtn": n_low, "min_tokens": min_tokens, "damp": damp,
           "act_order": bool(act_order),
           "tokens_min": toks[0], "tokens_median": toks[len(toks) // 2], "tokens_max": toks[-1],
           "tokens_total": sum(toks),
           "out_rel_rtn": (sum(er) / len(er)) if er else None,
           "out_rel_gptq": (sum(eg) / len(eg)) if eg else None}
    if er:
        rec["improvement_pct"] = (1.0 - rec["out_rel_gptq"] / max(rec["out_rel_rtn"], 1e-30)) * 100.0
    out = {"gptq": rec}
    if measure_weights:
        try:
            out["weight"] = weight_error(src, bank, sp, device)
        except Exception as ex:
            logging.warning(f"{label}: weight error for {base} failed: {ex}")
    logging.info(f"  [moe-gptq] {base}: {n_gptq}/{e_cnt} experts GPTQ, {n_kept} kept RTN, {n_low} <{min_tokens} tokens "
                 f"(RTN); tokens/expert min {toks[0]} median {toks[len(toks) // 2]} max {toks[-1]}"
                 + (f"; out-err {rec['out_rel_rtn']:.4f} -> {rec['out_rel_gptq']:.4f} "
                    f"({-rec['improvement_pct']:+.1f}%)" if er else ""))
    del src, rtn
    return bank, out


def run_moe_gptq(label, specs, mapping, run_pass, writer, kitchen, opts, device, damp=0.01, act_order=True,
                 budget_gb=4.0, max_tokens=4096, min_tokens=64, measure_weights=True, block=128):
    """GPTQ every mapped fused expert bank, writing its parts to 'writer'.
    specs: {base: spec with shape (E, N, K), num_experts, bits, group, cg, reader, src_key}.
    Returns (done {base: {"records": {...}}}, summary)."""
    import comfy.utils
    budget = max(1 << 20, int(float(budget_gb) * (1 << 30)))
    remaining = [b for b in mapping if b in specs and specs[b]["format"] != FORMAT_INT8]
    total = len(remaining)
    if not remaining:
        return {}, None
    tot_bytes, est_passes = estimate({b: specs[b] for b in remaining}, budget_gb)
    logging.info(f"{label}: MoE GPTQ over {total} expert banks — {tot_bytes / 2**30:.1f} GiB of per-expert "
                 f"Hessians, budget {budget_gb} GiB -> ~{est_passes} calibration pass(es); "
                 f"<= {max_tokens} tokens/expert, experts with < {min_tokens} tokens stay RTN.")
    pbar = comfy.utils.ProgressBar(max(1, total))
    done, recs = {}, {}
    verified = set()
    passes = 0
    while remaining:
        passes += 1
        coll = ExpertHessianCollector({b: specs[b] for b in remaining}, budget, max_tokens, device)
        coll.install({b: mapping[b] for b in remaining})
        old_reserved = None
        if device.type == "cuda":
            _free_vram(device)
            old_reserved = _bump_reserved_vram(min(budget, tot_bytes) + (256 << 20))
        try:
            with comfy_compiler_off():
                run_pass()
        finally:
            _restore_reserved_vram(old_reserved)
            coll.remove()
            coll.closed = True
        got = [b for b in remaining if b in coll.H]
        if not got:
            coll.free()
            if passes == 1:
                raise RuntimeError("MoE GPTQ: no calibration tokens reached the expert banks — load the SAME "
                                   "model with a loader whose experts run through MoEExperts.expert_linear.")
            break
        _free_vram(device)
        for b in got:
            bank, rec = _solve_bank(label, b, specs[b], coll.H[b], coll.n[b], kitchen, opts, device, damp,
                                    act_order, int(min_tokens), block, verified, measure_weights)
            for suffix, t in bank.items():
                writer.add(f"{b}.{suffix}", t)
            done[b] = {"records": rec}
            recs[b] = rec["gptq"]
            coll.free(b)
            del bank
            pbar.update(1)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        never = [b for b in remaining if b not in coll.called]
        if never:
            logging.info(f"{label}: {len(never)} expert banks never ran during calibration -> RTN (e.g. {never[:3]})")
        remaining = [b for b in remaining if b not in got and b in coll.called]
        logging.info(f"{label}: MoE GPTQ pass {passes}: {len(got)} banks ({len(done)}/{total} done, "
                     f"{len(remaining)} left).")
        coll.free()
        del coll

    summary = {"banks_total": total, "banks_gptq": len(done), "passes": passes, "damp": damp,
               "act_order": bool(act_order), "max_tokens_per_expert": max_tokens, "min_tokens": min_tokens}
    if recs:
        r = [v for v in recs.values() if v.get("out_rel_rtn") is not None]
        if r:
            summary["mean_out_rel_rtn"] = sum(v["out_rel_rtn"] for v in r) / len(r)
            summary["mean_out_rel_final"] = sum(v["out_rel_gptq"] for v in r) / len(r)
            summary["mean_improvement_pct"] = (1.0 - summary["mean_out_rel_final"]
                                               / max(summary["mean_out_rel_rtn"], 1e-30)) * 100.0
        summary["experts_gptq"] = sum(v["experts_gptq"] for v in recs.values())
        summary["experts_total"] = sum(v["experts"] for v in recs.values())
        summary["experts_low_tokens_rtn"] = sum(v["experts_low_tokens_rtn"] for v in recs.values())
        logging.info(f"{label}: MoE GPTQ summary — {summary['experts_gptq']}/{summary['experts_total']} experts GPTQ, "
                     f"{summary['experts_low_tokens_rtn']} too few tokens (RTN)"
                     + (f"; mean out-err {summary['mean_out_rel_rtn']:.4f} -> {summary['mean_out_rel_final']:.4f} "
                        f"({-summary['mean_improvement_pct']:+.1f}%)" if "mean_out_rel_rtn" in summary else ""))
    return done, summary
