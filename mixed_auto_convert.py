"""EXPERIMENTAL: automatic mixed-precision converter (W3A8 .. W6A8).

Instead of a fixed layout ("last N blocks in W6A8"), this node measures how
much each block (or layer) actually hurts the model's output and spends a size
budget where it buys the most quality:

1. Sensitivity probe (one short sampling run with the calib_* inputs):
   at every model call the reference prediction is computed, then each unit
   (block or layer) is fake-quantized ON ITS OWN at the lowest allowed bit
   width and the end-to-end prediction error relL2^2 vs the reference is
   recorded (teacher-forced, same input). The same run collects each layer's
   diagonal input Hessian.
2. Per-bit-width proxy: every layer is quantized (row sample) at each allowed
   width; the Hessian-weighted error ratio scales the measured unit error to
   that width:  E_u(b)^2 = E_u(b_min)^2 * err_u(b) / err_u(b_min).
3. Allocation: start every unit at the lowest width and repeatedly upgrade the
   unit with the largest error reduction per extra byte until the budget
   (average bits/weight, or total file size) is used. Errors of different
   units are treated as adding in power (the usual first-order assumption).
   beat_w4w6 traces that greedy path from the smallest to the largest layout
   and picks a point that is BOTH smaller AND better (predicted) than the
   classic W4A8 + W6A8-on-the-last-N-blocks file, then trims it further.
   Min-size modes invert this: upgrade until a quality target is met, then a
   trim/swap pass removes every byte that is not needed to stay under it:
     min_size_match_w4w6 - target = predicted error of the classic layout
                           (W4A8 + W6A8 on the last N blocks) x quality_ratio;
     min_size_max_error  - target = predicted relL2 given in target_value.
   Error model: the probe runs at W4 (stable ranking) and every width's error
   is scaled by measured GPTQ/RTN ratios (method=gptq), so the estimate
   reflects the GPTQ file, not plain rounding.
   Verification (beat_w4w6): the best candidates and the reference layout are
   fake-quantized IN FULL and measured over the probe steps; a candidate is
   only written if it MEASURES smaller and better, else the reference layout.
4. The chosen layout is then quantized by the normal pipeline (RTN or GPTQ),
   all groups g16 for the lowest error. Formats: w3a8_int8 / asym_w4a8_int8 /
   w5a8_int8 / w6a8_int8 (one file, per-layer formats in the metadata).

Cost: the probe runs (1 + units) model calls per sampling step, so keep
sensitivity_steps small (4) and use block granularity for large models.
"""

import logging
import math

import torch

import comfy.model_management

from .w4a8_codebook_convert import (
    _DiffusionGroupedBase, _BLOCK_RE, _sample, _resolve_conds, _split_prompts, _flat,
)
from .grouped_quant import (
    BITS_FORMAT, GROUPED_CONVROT, grouped_spec, quantize_grouped, decode_spec,
    rotate_rows, FakeQuantSession, map_modules, comfy_compiler_off, kitchen_support,
    entry_bytes, weight_error,
)

_GROUP = 16          # every grouped format at g16: lowest error per format
_SAMPLE_ROWS = 512   # rows per layer used for the per-bit-width proxy
_MODES = ("beat_w4w6", "bits_per_weight", "size_gib", "min_size_match_w4w6", "min_size_max_error")
_REF_MODES = ("beat_w4w6", "min_size_match_w4w6")
_MIN_SIZE_MODES = ("min_size_match_w4w6", "min_size_max_error")
_WIDTH_SETS = {"min..max": None, "w4+w6": (4, 6), "w3+w4+w6": (3, 4, 6), "w4+w5+w6": (4, 5, 6)}
_BEAT_MARGIN = 0.005  # beat_w4w6: at least 0.5% smaller AND 0.5% lower predicted relL2
_SWAP_ITERS = 200    # cap for the min-size swap refinement
_VERIFY_ROUNDS = 2   # beat_w4w6: measured verification rounds
_VERIFY_PER_ROUND = 3
_GPTQ_CANDIDATES = 5    # beat_w4w6 + gptq: candidate layouts GPTQ-solved and measured for real
_STEP_TOL = 1.05        # ... and no sampling step may be more than 5% worse than the reference
# Median GPTQ / RTN output-error ratio per width, measured on Krea 2 Turbo
# (224 layers, g16, damp 0.01, act_order): GPTQ helps W4/W5 most, W3/W6 less.
_GPTQ_GAIN = {3: 0.50, 4: 0.385, 5: 0.367, 6: 0.47}


class _LayoutParts:
    """Part source for FakeQuantSession that holds several bit widths per layer
    and serves the ones of the active layout (set_layout also updates the
    shared specs so the session decodes with the right width)."""
    _NAMES = ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook")

    def __init__(self, specs):
        self.specs = specs
        self.store = {}
        self.layout = {}
        self.names = {f"{b}.{n}" for b in specs for n in self._NAMES}

    def ensure(self, layout, kitchen, s_dtype, device):
        for base, bits in layout.items():
            if (base, bits) not in self.store:
                sp = self.specs[base]
                src = sp["reader"].get(sp["src_key"])
                self.store[(base, bits)] = quantize_grouped(src, bits, _GROUP, s_dtype, True, True,
                                                            kitchen, device)
                del src

    def keep(self, layouts):
        need = {(b, L[b]) for L in layouts for b in L}
        for key in list(self.store):
            if key not in need:
                del self.store[key]

    def clear(self):
        self.store.clear()

    def set_layout(self, layout):
        self.layout = layout
        for base, bits in layout.items():
            self.specs[base].update(bits=bits, format=BITS_FORMAT[bits], format_name=BITS_FORMAT[bits])

    def get(self, key):
        base, name = key.rsplit(".", 1)
        return self.store[(base, self.layout[base])].get(name)


def _unit_of(base, granularity):
    if granularity == "layer":
        return base
    m = _BLOCK_RE.match(base + ".")
    return f"{m.group(1)}.{m.group(2)}" if m else base


def _layer_bytes(n, k, bits, sdb):
    return n * k * bits // 8 + n * (k // _GROUP) * sdb + n * 4 + (64 if bits in (3, 4) else 0)


class AutoMixedPrecisionSave(_DiffusionGroupedBase):
    """EXPERIMENTAL: sensitivity-driven W3..W6 mixed-precision conversion under a size budget."""
    DESCRIPTION = ("EXPERIMENTAL auto mixed precision (W3A8..W6A8, no INT8): a short calibration probe "
                   "measures each block's real output sensitivity, then the size budget is spent where "
                   "it reduces error most. Then RTN or GPTQ quantizes the chosen layout. W3/W5 files "
                   "need a ComfyUI that registers w3a8_int8 / w5a8_int8.")

    @classmethod
    def INPUT_TYPES(cls):
        base = cls._inputs(["16"], "16", {}, "auto", "int4_models/AutoMixed")
        req = base["required"]
        for k in ("prune_donor", "group_size", "convrot_groupsize", "format_name"):
            req.pop(k, None)
        if "method" in req:
            req["method"] = (["gptq", "rtn"], {"default": "gptq", "tooltip": "gptq strongly recommended (required for usable W3A8 layers)."})
        types = list(req["model_type"][0])
        req["model_type"] = (types, {"default": "krea2" if "krea2" in types else types[0],
                                     "tooltip": "Sensitive layers kept at source precision."})
        req.update({
            "target_mode": (list(_MODES), {"default": "beat_w4w6", "tooltip": (
                "beat_w4w6: a file SMALLER and BETTER (predicted) than W4A8 + W6A8 on the last ref_w6_last_blocks blocks; pick the trade-off with beat_balance (target_value unused). "
                "bits_per_weight: best quality at this average bits/weight (incl. group scales; W4 g16 = 4.5, W6 g16 = 6.5). "
                "size_gib: best quality at this total file size. "
                "min_size_match_w4w6: SMALLEST file whose predicted error is <= the W4A8 + W6A8-last-N-blocks layout x quality_ratio (target_value unused). "
                "min_size_max_error: SMALLEST file whose predicted relL2 is <= target_value (e.g. 0.03).")}),
            "target_value": ("FLOAT", {"default": 5.0, "min": 0.0001, "max": 1000.0, "step": 0.001, "tooltip": "bits_per_weight: e.g. 5.0 | size_gib: e.g. 12.5 | min_size_max_error: predicted relL2, e.g. 0.03 | min_size_match_w4w6: unused."}),
            "min_bits": (["3", "4", "5"], {"default": "3", "tooltip": "Lowest width any unit may get (also the width used to probe sensitivity). Used when allowed_widths = min..max."}),
            "max_bits": (["6", "5", "4"], {"default": "6", "tooltip": "Highest width any unit may get. Used when allowed_widths = min..max."}),
            "allowed_widths": (list(_WIDTH_SETS), {"default": "min..max", "tooltip": "Which formats the allocator may use. 'w4+w6' = only W4A8 and W6A8 (classic mix, best loader support: no W3/W5 patch needed). Overrides min_bits/max_bits when not min..max."}),
            "ref_w6_last_blocks": ("INT", {"default": 4, "min": 0, "max": 200, "tooltip": "min_size_match_w4w6: the reference layout = W4A8 everywhere + W6A8 on this many LAST blocks (same rule as the Mixed W4/W6 converter). Set it to the layout you would otherwise ship."}),
            "beat_balance": (["balanced", "favor_size", "favor_quality"], {"default": "balanced", "tooltip": "beat_w4w6: balanced = largest equal gain in size AND error; favor_size = smallest file still better than the reference; favor_quality = lowest error still smaller than the reference."}),
            "quality_ratio": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.01, "tooltip": "min_size_match_w4w6: allowed predicted relL2 relative to the reference. 1.0 = same quality, 1.05 = 5% more error for a smaller file, 0.9 = 10% better."}),
            "granularity": (["block", "layer"], {"default": "block", "tooltip": "block: one width per transformer block (fast probe). layer: per linear layer (more precise, ~4-5x longer probe)."}),
            "sensitivity_steps": ("INT", {"default": 4, "min": 1, "max": 30, "tooltip": "Sampling steps of the probe run (first prompt, calib_seed). Each step runs 1 + units model calls."}),
        })
        return base

    def convert(self, unet_name, model_type, scale_dtype, measure_error, dry_run, filename_prefix,
                calib_steps, calib_cfg, calib_seed, target_mode, target_value, min_bits, max_bits,
                granularity, sensitivity_steps, allowed_widths="min..max", ref_w6_last_blocks=4,
                quality_ratio=1.0, beat_balance="balanced", calib_model=None, calib_latent=None,
                calib_positive=None, calib_negative=None, calib_clip=None, calib_prompts="", **gptq):
        fixed = _WIDTH_SETS.get(allowed_widths)
        if fixed is None:
            mn, mx = int(min_bits), int(max_bits)
            if mn > mx:
                raise RuntimeError(f"Auto Mixed: min_bits ({mn}) > max_bits ({mx}).")
            choices = list(range(mn, mx + 1))
        else:
            choices = list(fixed)
        mn = choices[0]
        cfg = {"choices": choices, "granularity": granularity,
               "ref_w6": int(ref_w6_last_blocks), "quality_ratio": float(quality_ratio),
               "beat_balance": beat_balance,
               "target_mode": target_mode, "target_value": float(target_value),
               "steps": int(sensitivity_steps), "cfg": float(calib_cfg), "seed": int(calib_seed),
               "model": calib_model, "latent": calib_latent, "positive": calib_positive,
               "negative": calib_negative, "clip": calib_clip,
               "prompts": _split_prompts(calib_prompts),
               "gptq": gptq.get("method", "gptq") == "gptq"}

        def hook(plan, s_dtype, device, label):
            self._allocate(plan, s_dtype, device, label, cfg)

        return self._run(unet_name, model_type, "None", "16", scale_dtype, True, True,
                         BITS_FORMAT[mn], measure_error, dry_run, filename_prefix,
                         calib_steps, calib_cfg, calib_seed, calib_model, calib_positive,
                         calib_negative, calib_latent, bits=mn, label="Auto Mixed",
                         calib_clip=calib_clip, calib_prompts=calib_prompts, plan_hook=hook, **gptq)

    # ------------------------------------------------------------------ probe
    @torch.no_grad()
    def _allocate(self, plan, s_dtype, device, label, cfg):
        grouped = [e for e in plan if e["action"] == "grouped"]
        if not grouped:
            logging.warning(f"{label}: no grouped layers — nothing to allocate.")
            return
        if cfg["model"] is None or cfg["latent"] is None:
            raise RuntimeError(f"{label}: the sensitivity probe needs calib_model and calib_latent "
                               "(plus calib_positive, or calib_prompts + calib_clip).")
        choices = list(cfg["choices"])
        b0 = choices[0]
        mode = cfg["target_mode"]
        widths = sorted(set(choices) | ({4, 6} if mode in _REF_MODES else set()))
        pb = 4 if 4 in widths else b0  # probe width: W4 gives a stable ranking (W3 errors are too large)
        kitchen = kitchen_support(widths)
        sdb = 1 if s_dtype != torch.float32 else 4
        gain = {b: (_GPTQ_GAIN.get(b, 1.0) if cfg["gptq"] else 1.0) for b in widths}
        if cfg["gptq"]:
            logging.info(f"{label}: GPTQ emulation — weight error scaled per width "
                         + ", ".join(f"W{b} x{gain[b]:.3f}" for b in widths)
                         + " (measured GPTQ/RTN output-error ratios).")

        specs, info = {}, {}
        for e in grouped:
            n, k = int(e["shape"][0]), int(e["shape"][1])
            base = e["out_base"]
            specs[base] = dict(grouped_spec(BITS_FORMAT[pb], BITS_FORMAT[pb], k, n, _GROUP),
                               src_key=e["src_key"], reader=e["reader"], shape=tuple(e["shape"]))
            info[base] = (n, k)
        units = {}
        for base in specs:
            units.setdefault(_unit_of(base, cfg["granularity"]), []).append(base)

        positives, negative = _resolve_conds(label, cfg["clip"], cfg["prompts"], cfg["positive"],
                                             cfg["negative"], cfg["cfg"])
        if not positives:
            raise RuntimeError(f"{label}: the sensitivity probe needs a prompt (calib_positive, or "
                               "calib_prompts + calib_clip).")
        if cfg["clip"] is not None and cfg["prompts"]:
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()

        logging.info(f"{label}: probe — quantizing {len(specs)} layers at W{pb}A8 for "
                     f"{len(units)} {cfg['granularity']} units ...")
        store = _LayoutParts(specs)
        probe_layout = {b: pb for b in specs}
        store.ensure(probe_layout, kitchen, s_dtype, device)
        store.set_layout(probe_layout)

        session = self._session(specs, store)
        session.err_scale = {b: gain[pb] for b in specs}
        mapping = map_modules(cfg["model"].model.diffusion_model, specs, want="linear")
        session.install_linear(mapping)
        probed = [u for u, bases in units.items() if any(b in mapping for b in bases)]
        if not probed:
            session.remove()
            raise RuntimeError(f"{label}: no calib_model layers matched — connect the SAME model.")
        logging.info(f"{label}: probe — {len(mapping)}/{len(specs)} layers matched, {len(probed)} units; "
                     f"{cfg['steps']} steps x {1 + len(probed)} model calls.")
        err = {u: [] for u in probed}

        def wrapper(apply_model, args):
            x, t, c = args["input"], args["timestep"], args["c"]
            session.quant, session.enabled = False, None
            ref = apply_model(x, t, **c)
            r = _flat(ref)
            rp = r.pow(2).mean().clamp(min=1e-30)
            for u in probed:
                session.enabled, session.quant = set(units[u]), True
                try:
                    q = apply_model(x, t, **c)
                finally:
                    session.quant, session.enabled = False, None
                err[u].append(float((_flat(q) - r).pow(2).mean() / rp))
                del q
            return ref

        self._sample_with(cfg, positives[0], negative, wrapper, session)

        # ---- per-layer, per-width Hessian-weighted error (row sample) ----
        hdiag = {b: session.hsum[b] / max(1, session.hcount.get(b, 1)) for b in session.hsum}
        del session
        num = {}  # base -> {bits: weighted squared error}
        for base, sp in specs.items():
            h = hdiag.get(base)
            src2 = sp["reader"].get(sp["src_key"]).reshape(-1, sp["k"])
            n = src2.shape[0]
            rows = torch.linspace(0, n - 1, steps=min(n, _SAMPLE_ROWS)).round().long().unique()
            sub = src2.index_select(0, rows)
            w_rot = rotate_rows(sub.to(device=device, dtype=torch.float32), GROUPED_CONVROT)
            hh = (h.to(device=device, dtype=torch.float32) if h is not None
                  else torch.ones(sp["k"], device=device))
            out = {}
            for b in widths:
                sp_b = dict(sp, bits=b, format=BITS_FORMAT[b], format_name=BITS_FORMAT[b])
                parts = quantize_grouped(sub, b, _GROUP, s_dtype, True, True, kitchen, device)
                q = decode_spec(parts, sp_b, device, rotated=True)
                out[b] = float(((q - w_rot).pow(2).sum(0) * hh).sum()) * (n / rows.numel())
                del parts, q
            num[base] = out
            del src2, sub, w_rot
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ---- unit error model (GPTQ-emulated at every width) ----
        e2 = {}
        ratio = []
        for u, bases in units.items():
            tot = {b: sum(num[x][b] for x in bases) for b in widths}
            if u in err and err[u]:
                meas = sum(err[u]) / len(err[u])
                e2[u] = {b: meas * tot[b] / max(tot[pb], 1e-30) * (gain[b] / gain[pb]) ** 2 for b in widths}
                if tot[pb] > 0:
                    ratio.append(meas / tot[pb])
            else:
                e2[u] = None
        fallback = sorted(ratio)[len(ratio) // 2] if ratio else 0.0
        for u, bases in units.items():
            if e2[u] is None:  # not reached by the probe: median sensitivity per unit of proxy error
                tot = {b: sum(num[x][b] for x in bases) for b in widths}
                e2[u] = {b: fallback * tot[b] * (gain[b] / gain[pb]) ** 2 for b in widths}

        ubytes = {u: {b: sum(_layer_bytes(*info[x], b, sdb) for x in bases) for b in widths}
                  for u, bases in units.items()}
        q_numel = sum(n * k for n, k in info.values())
        other = sum(entry_bytes(e, e["itemsize"], sdb) for e in plan if e["action"] != "grouped")
        floor_b = sum(ub[b0] for ub in ubytes.values())
        ceil_b = sum(ub[choices[-1]] for ub in ubytes.values())
        min_e2 = sum(e2[u][b0] for u in units)
        max_e2 = sum(e2[u][choices[-1]] for u in units)

        # ---- reference layout (classic W4A8 + W6A8 on the last N blocks) ----
        ref = None
        if mode in _REF_MODES:
            ref = self._reference(units, cfg["ref_w6"])
            ref_e2 = sum(e2[u][ref[u]] for u in units)
            ref_b = sum(ubytes[u][ref[u]] for u in units)
            n6 = sum(1 for u in units if ref[u] == 6)
            logging.info(f"{label}: reference W4A8 + W6A8 on last {cfg['ref_w6']} blocks ({n6} units W6) — "
                         f"predicted relL2 {math.sqrt(ref_e2):.4f}, quantized layers {ref_b / 2**30:.2f} GiB "
                         f"({8.0 * ref_b / max(q_numel, 1):.2f} bits/weight).")
            target_e2 = ref_e2 * cfg["quality_ratio"] ** 2 if mode == "min_size_match_w4w6" else None
        elif mode == "min_size_max_error":
            target_e2 = cfg["target_value"] ** 2
        else:
            target_e2 = None
        if mode == "size_gib":
            budget = cfg["target_value"] * (1 << 30) - other
        elif mode == "bits_per_weight":
            budget = q_numel * cfg["target_value"] / 8.0
        else:
            budget = float("inf")
        if budget < floor_b:
            logging.warning(f"{label}: budget below the all-W{b0}A8 size — every unit stays W{b0}A8.")
        if target_e2 is not None and target_e2 < max_e2:
            logging.warning(f"{label}: quality target relL2 {math.sqrt(target_e2):.4f} is below what all "
                            f"W{choices[-1]}A8 reaches ({math.sqrt(max_e2):.4f}) — result = closest possible.")

        # ---- greedy: best error reduction per extra byte (may jump widths, e.g. W4 -> W6) ----
        assign = {u: b0 for u in units}
        used, cur = floor_b, min_e2
        moves, path = [], [(used, cur)]
        while target_e2 is None or cur > target_e2:
            best, best_score = None, 0.0
            for u, b in assign.items():
                for c in choices:
                    if c <= b:
                        continue
                    db = ubytes[u][c] - ubytes[u][b]
                    if used + db > budget:
                        continue
                    gn = e2[u][b] - e2[u][c]
                    if gn <= 0:
                        continue
                    score = gn / max(db, 1)
                    if score > best_score:
                        best, best_score = (u, c), score
            if best is None:
                break
            u, c = best
            used += ubytes[u][c] - ubytes[u][assign[u]]
            cur += e2[u][c] - e2[u][assign[u]]
            assign[u] = c
            moves.append((u, c))
            path.append((used, cur))

        if target_e2 is not None and cur <= target_e2:
            used, cur = self._trim(assign, choices, ubytes, e2, used, cur, target_e2)
            if ref is not None and all(b in choices for b in set(ref.values())):
                if sum(ubytes[u][ref[u]] for u in units) < used:  # never worse than the reference
                    assign = dict(ref)
                    used = sum(ubytes[u][ref[u]] for u in units)
                    cur = sum(e2[u][ref[u]] for u in units)

        # ---- measured verification: whole layouts fake-quantized together ----
        def measure(unit_layouts):
            layouts = [{b: L[_unit_of(b, cfg["granularity"])] for b in specs} for L in unit_layouts]
            return self._measure(cfg, specs, store, mapping, layouts, gain, kitchen, s_dtype, device,
                                 positives[0], negative, label)

        verification = None
        if mode == "beat_w4w6" and cfg["gptq"]:
            cands = self._beat_candidates(units, b0, choices, moves, path, ubytes, e2, ref_b, ref_e2,
                                          cfg["beat_balance"], _GPTQ_CANDIDATES)
            if cands:
                assign, used, cur = cands[0]
            else:
                logging.warning(f"{label}: no layout with these widths is smaller than the reference — "
                                "using the reference layout.")
                assign = dict(ref)
                used = sum(ubytes[u][assign[u]] for u in units)
                cur = sum(e2[u][assign[u]] for u in units)
            unit_of = {b: _unit_of(b, cfg["granularity"]) for b in specs}
            self._gptq_alt = _GptqAlt(self, cfg, unit_of, info, ref, [c[0] for c in cands], assign,
                                      {u: ubytes[u] for u in units}, choices, positives[0], negative, label)
            verification = {"result": "pending: chosen after GPTQ from the real weights",
                            "candidates_predicted": [{"bytes": c[1], "predicted": math.sqrt(c[2])} for c in cands]}
            logging.info(f"{label}: {len(cands)} candidate layout(s) + reference will be GPTQ-solved "
                         f"(extra widths per layer: up to {max((len(v) for v in self._gptq_alt.bits.values()), default=0)}) "
                         "and MEASURED with the real GPTQ weights before the file is written.")
            for j, c in enumerate(cands):
                cnt = {b: sum(1 for u in units if c[0][u] == b) for b in choices}
                logging.info(f"   candidate {j + 1}: " + "/".join(f"W{b}:{cnt[b]}" for b in choices)
                             + f", {100.0 * (1 - c[1] / ref_b):+.1f}% smaller, predicted relL2 {math.sqrt(c[2]):.4f}")
        elif mode == "beat_w4w6":
            assign, used, cur, verification = self._beat_verified(
                units, b0, choices, moves, path, ubytes, e2, ref, ref_b, ref_e2,
                cfg["beat_balance"], measure, label)
        else:
            lays = [assign] + ([ref] if ref is not None else [])
            res = measure(lays)
            verification = {"chosen": res[0], "reference": res[1] if ref is not None else None}
            if ref is not None:
                logging.info(f"{label}: measured relL2 (GPTQ-emulated) — chosen {res[0]:.4f}, reference {res[1]:.4f}.")
                if mode == "min_size_match_w4w6" and res[0] > res[1] * cfg["quality_ratio"]:
                    logging.warning(f"{label}: the chosen layout MEASURES worse than the target "
                                    f"({res[0]:.4f} > {res[1] * cfg['quality_ratio']:.4f}).")
            else:
                logging.info(f"{label}: measured relL2 (GPTQ-emulated) of the chosen layout {res[0]:.4f}.")
        store.clear()

        # ---- write the layout into the plan ----
        for e in grouped:
            base = e["out_base"]
            b = assign[_unit_of(base, cfg["granularity"])]
            n, k = info[base]
            e["spec"] = grouped_spec(BITS_FORMAT[b], BITS_FORMAT[b], k, n, _GROUP)

        tot_e2 = cur
        counts = {b: sum(1 for u in units if assign[u] == b) for b in choices}
        avg_bits = 8.0 * used / max(q_numel, 1)
        file_gib = (used + other) / 2**30
        logging.info(f"{label}: allocation — " + ", ".join(f"W{b}A8: {counts[b]}" for b in choices)
                     + f" {cfg['granularity']}s; {avg_bits:.2f} bits/weight "
                     f"(quantized layers {used / 2**30:.2f} GiB of {floor_b / 2**30:.2f}-{ceil_b / 2**30:.2f}; "
                     f"file ~{file_gib:.2f} GiB).")
        logging.info(f"{label}: predicted relL2 (single step, first-order, GPTQ-emulated) — all W{b0}A8 "
                     f"{math.sqrt(min_e2):.4f}, this mix {math.sqrt(tot_e2):.4f}, all "
                     f"W{choices[-1]}A8 {math.sqrt(max_e2):.4f}")
        ref_rep = None
        if ref is not None:
            saved = ref_b - used
            logging.info(f"{label}: vs reference W4/W6 — size {used / 2**30:.2f} vs {ref_b / 2**30:.2f} GiB "
                         f"({100.0 * saved / max(ref_b, 1):+.1f}% smaller), predicted relL2 "
                         f"{math.sqrt(tot_e2):.4f} vs {math.sqrt(ref_e2):.4f}.")
            ref_rep = {"w6_last_blocks": cfg["ref_w6"], "quality_ratio": cfg["quality_ratio"],
                       "predicted_relL2": math.sqrt(ref_e2), "quantized_bytes": ref_b,
                       "bytes_saved": saved}
        ranked = sorted(units, key=lambda u: e2[u][pb], reverse=True)
        logging.info(f"{label}: most sensitive units (relL2^2 at W{pb}A8 -> assigned width):")
        for u in ranked[:15]:
            logging.info(f"   {e2[u][pb]:.3e}  W{assign[u]}A8  {u}")

        self._extra_report = {"auto_mixed": {
            "granularity": cfg["granularity"], "target_mode": mode,
            "target_value": cfg["target_value"], "allowed_bits": choices, "probe_bits": pb,
            "gptq_gain": gain if cfg["gptq"] else None,
            "group_size": _GROUP, "sensitivity_steps": cfg["steps"],
            "avg_bits_per_weight": avg_bits, "estimated_file_gib": file_gib,
            "counts": {f"w{b}a8": counts[b] for b in choices},
            "predicted_relL2": {"all_min": math.sqrt(min_e2), "mix": math.sqrt(tot_e2),
                                "all_max": math.sqrt(max_e2),
                                "target": math.sqrt(target_e2) if target_e2 is not None else None},
            "reference": ref_rep, "beat_balance": cfg["beat_balance"] if mode == "beat_w4w6" else None,
            "verification": verification,
            "units": {u: {"bits": assign[u], "probe_relL2_sq": (sum(err[u]) / len(err[u]) if err.get(u) else None),
                          "predicted_relL2_sq": {str(b): e2[u][b] for b in widths}}
                      for u in units},
        }}

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _session(specs, store):
        s = FakeQuantSession(None, specs, True, part_source=store)
        s._PART_CACHE_BYTES = 0   # layouts switch underneath: never cache parts
        s.collect_local = False
        return s

    @staticmethod
    def _sample_with(cfg, positive, negative, wrapper, session):
        m = cfg["model"].clone()
        m.set_model_unet_function_wrapper(wrapper)
        try:
            with comfy_compiler_off():
                _sample(m, positive, negative, cfg["latent"], cfg["steps"], cfg["cfg"], cfg["seed"])
        finally:
            session.remove()

    def _measure(self, cfg, specs, store, mapping, layouts, gain, kitchen, s_dtype, device,
                 positive, negative, label):
        """Mean per-step relL2 of each full layout (all layers fake-quantized at once,
        teacher-forced on the reference trajectory, GPTQ-emulated error)."""
        store.keep(layouts)
        for L in layouts:
            store.ensure(L, kitchen, s_dtype, device)
        session = self._session(specs, store)
        session.install_linear(mapping)
        errs = [[] for _ in layouts]
        logging.info(f"{label}: verification — measuring {len(layouts)} full layout(s), "
                     f"{cfg['steps']} steps x {1 + len(layouts)} model calls.")

        def wrapper(apply_model, args):
            x, t, c = args["input"], args["timestep"], args["c"]
            session.quant, session.err_scale = False, None
            ref = apply_model(x, t, **c)
            r = _flat(ref)
            rp = r.pow(2).mean().clamp(min=1e-30)
            for i, L in enumerate(layouts):
                store.set_layout(L)
                session.err_scale = {b: gain[L[b]] for b in L}
                session.quant = True
                try:
                    q = apply_model(x, t, **c)
                finally:
                    session.quant = False
                errs[i].append(math.sqrt(float((_flat(q) - r).pow(2).mean() / rp)))
                del q
            return ref

        self._sample_with(cfg, positive, negative, wrapper, session)
        return [sum(e) / max(1, len(e)) for e in errs]

    def _beat_verified(self, units, b0, choices, moves, path, ubytes, e2, ref, ref_b, ref_e2,
                       balance, measure, label):
        """Candidates from the greedy path (all smaller than the reference), ordered by
        prediction, are MEASURED together with the reference; the first round that has
        a candidate measuring smaller AND better wins (picked by beat_balance on the
        measured numbers). Otherwise the reference layout itself is used."""
        cands = self._beat_candidates(units, b0, choices, moves, path, ubytes, e2, ref_b, ref_e2,
                                      balance, _VERIFY_ROUNDS * _VERIFY_PER_ROUND)
        if not cands:
            logging.warning(f"{label}: no layout with these widths is smaller than the reference — "
                            "using the reference layout.")
            a = dict(ref)
            return (a, sum(ubytes[u][a[u]] for u in units), sum(e2[u][a[u]] for u in units),
                    {"result": "reference (nothing smaller)"})
        return self._beat_measure(units, choices, cands, ubytes, e2, ref, ref_b, balance, measure, label)

    def _beat_candidates(self, units, b0, choices, moves, path, ubytes, e2, ref_b, ref_e2, balance, n_max):
        """Up to n_max layouts from the greedy path that are smaller than the reference,
        ordered by beat_balance on the predicted numbers (lowest predicted error first)."""
        def at(i):
            a = {u: b0 for u in units}
            for u, c in moves[:i]:
                a[u] = c
            return a

        lim = ref_b * (1.0 - _BEAT_MARGIN)
        idx = [i for i, (b, _) in enumerate(path) if b <= lim]
        if not idx:
            return []

        def pg(i):  # predicted gains vs reference
            return 1.0 - path[i][0] / ref_b, 1.0 - math.sqrt(path[i][1] / max(ref_e2, 1e-30))

        best_q = min(idx, key=lambda i: path[i][1])  # lowest predicted error under the size cap
        if balance == "favor_size":
            order = sorted(idx, key=lambda i: (pg(i)[1] < _BEAT_MARGIN, path[i][0]))
        elif balance == "favor_quality":
            order = sorted(idx, key=lambda i: path[i][1])
        else:
            order = sorted(idx, key=lambda i: -min(pg(i)))
        # thin out near-duplicates (consecutive path points) and keep the safest one first
        seq = [best_q] + [i for i in order if i != best_q]
        picked = []
        for i in seq:
            if all(abs(i - j) >= 2 for j in picked):
                picked.append(i)
        cands = []
        for i in picked[:n_max]:
            a = at(i)
            used, cur = self._trim(a, choices, ubytes, e2, path[i][0], path[i][1], path[i][1])
            cands.append((a, used, cur))
        return cands

    def _beat_measure(self, units, choices, cands, ubytes, e2, ref, ref_b, balance, measure, label):
        ref_layout = dict(ref)
        ref_m, tried = None, []
        chosen = None
        for r in range(_VERIFY_ROUNDS):
            batch = cands[r * _VERIFY_PER_ROUND:(r + 1) * _VERIFY_PER_ROUND]
            if not batch:
                break
            lays = ([ref_layout] if ref_m is None else []) + [c[0] for c in batch]
            res = measure(lays)
            if ref_m is None:
                ref_m = res.pop(0)
                logging.info(f"{label}: verification — reference measures relL2 {ref_m:.4f}.")
            for c, m in zip(batch, res):
                tried.append((c, m))
                cnt = {b: sum(1 for u in units if c[0][u] == b) for b in choices}
                logging.info(f"{label}: verification — candidate "
                             + "/".join(f"W{b}:{cnt[b]}" for b in choices)
                             + f": size {100.0 * (1 - c[1] / ref_b):+.1f}% smaller, measured relL2 {m:.4f} "
                             f"({100.0 * (1 - m / ref_m):+.1f}% better), predicted {math.sqrt(c[2]):.4f}.")
            ok = [(c, m) for c, m in tried
                  if 1 - c[1] / ref_b >= _BEAT_MARGIN and 1 - m / ref_m >= _BEAT_MARGIN]
            if ok:
                if balance == "favor_size":
                    chosen = min(ok, key=lambda x: x[0][1])
                elif balance == "favor_quality":
                    chosen = min(ok, key=lambda x: x[1])
                else:
                    chosen = max(ok, key=lambda x: min(1 - x[0][1] / ref_b, 1 - x[1] / ref_m))
                break
        rep = {"reference_measured": ref_m,
               "candidates": [{"bytes": c[1], "measured": m, "predicted": math.sqrt(c[2]),
                               "counts": {f"w{b}a8": sum(1 for u in units if c[0][u] == b) for b in choices}}
                              for c, m in tried]}
        if chosen is None:
            logging.warning(f"{label}: beat_w4w6 — no candidate MEASURED smaller and better than the "
                            "reference; writing the reference layout (W4A8 + W6A8 tail) instead.")
            a = dict(ref_layout)
            rep["result"] = "reference (no measured win)"
            return a, sum(ubytes[u][a[u]] for u in units), sum(e2[u][a[u]] for u in units), rep
        (a, used, cur), m = chosen
        logging.info(f"{label}: beat_w4w6 — MEASURED smaller and better: {100.0 * (1 - used / ref_b):.1f}% "
                     f"smaller, relL2 {m:.4f} vs {ref_m:.4f} ({100.0 * (1 - m / ref_m):.1f}% better).")
        rep["result"] = "candidate"
        rep["chosen_measured"] = m
        return a, used, cur, rep

    @staticmethod
    def _reference(units, n_last):
        """Classic layout per unit: W6 for the last n_last blocks of the main stack, else W4."""
        stacks = {}
        for u in units:
            m = _BLOCK_RE.match(u + ".")
            if m:
                stacks.setdefault(m.group(1), set()).add(int(m.group(2)))
        tail, prefix = set(), None
        if stacks and n_last > 0:
            prefix = max(stacks, key=lambda p: len(stacks[p]))
            tail = set(sorted(stacks[prefix])[-n_last:])
        ref = {}
        for u in units:
            m = _BLOCK_RE.match(u + ".")
            ref[u] = 6 if (m and m.group(1) == prefix and int(m.group(2)) in tail) else 4
        return ref

    @staticmethod
    def _trim(assign, choices, ubytes, e2, used, cur, target_e2):
        """Remove the greedy overshoot: (1) downgrade units while the target still
        holds (largest saving first); (2) swaps - downgrade one unit and upgrade
        another when that saves bytes and the target still holds."""
        units = list(assign)
        for _ in range(_SWAP_ITERS):
            # (1) pure downgrades
            best, best_save = None, 0
            for u in units:
                b = assign[u]
                for c in choices:
                    if c >= b:
                        continue
                    de = e2[u][c] - e2[u][b]
                    save = ubytes[u][b] - ubytes[u][c]
                    if cur + de <= target_e2 and save > best_save:
                        best, best_save = (u, c), save
            if best is not None:
                u, c = best
                used -= best_save
                cur += e2[u][c] - e2[u][assign[u]]
                assign[u] = c
                continue
            # (2) one downgrade + one upgrade, net byte saving
            best, best_save = None, 0
            downs = [(u, c, ubytes[u][assign[u]] - ubytes[u][c], e2[u][c] - e2[u][assign[u]])
                     for u in units for c in choices if c < assign[u]]
            ups = [(v, d, ubytes[v][d] - ubytes[v][assign[v]], e2[v][d] - e2[v][assign[v]])
                   for v in units for d in choices if d > assign[v]]
            for u, c, s_dn, de_dn in downs:
                for v, d, s_up, de_up in ups:
                    if v == u:
                        continue
                    net = s_dn - s_up
                    if net > best_save and cur + de_dn + de_up <= target_e2:
                        best, best_save = (u, c, v, d, de_dn + de_up), net
            if best is None:
                break
            u, c, v, d, de = best
            used -= best_save
            cur += de
            assign[u], assign[v] = c, d
        return used, cur


class _DictParts:
    """In-RAM part source (names + get) for FakeQuantSession."""

    def __init__(self, d):
        self.d = d
        self.names = set(d)

    def get(self, key):
        return self.d[key]


class _GptqAlt:
    """beat_w4w6 + GPTQ: every layer is GPTQ-solved at each width any candidate (or the
    reference) needs, with the same Hessian; afterwards each full layout is measured with
    the REAL GPTQ weights (teacher-forced, per sampling step) and only a layout that is
    smaller, better on average and not worse at any step than the reference is written."""
    _NAMES = ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook")

    def __init__(self, owner, cfg, unit_of, info, ref, cands, primary, ubytes, choices,
                 positive, negative, label):
        self.owner, self.cfg, self.unit_of, self.info = owner, cfg, unit_of, info
        self.ref, self.cands, self.ubytes, self.choices = ref, cands, ubytes, choices
        self.positive, self.negative, self.label = positive, negative, label
        self.primary = {b: primary[u] for b, u in unit_of.items()}
        layouts = [ref] + list(cands)
        self.bits = {b: sorted({L[u] for L in layouts} - {self.primary[b]}) for b, u in unit_of.items()}
        self.recs = {}

    # ---- GPTQ hand-off ----
    def sink(self, gw, base, bits, parts, rec):
        for suffix, t in parts.items():
            gw.add(f"{base}@{bits}.{suffix}", t)
        self.recs[(base, bits)] = rec

    def _name(self, base, bits, suffix):
        return f"{base}.{suffix}" if bits == self.primary[base] else f"{base}@{bits}.{suffix}"

    def _parts(self, gw, base, bits):
        out = {}
        for suf in self._NAMES:
            nm = self._name(base, bits, suf)
            if nm in gw.names:
                out[suf] = gw.get(nm)
        return out

    def _bytes(self, L):
        return sum(self.ubytes[u][L[u]] for u in self.ubytes)

    # ---- measurement with the real GPTQ weights ----
    def _measure(self, layouts, specs, gw, mapping, label):
        cfg = self.cfg
        ref_cache, results = [], []
        for j, L in enumerate(layouts):
            lay = {b: L[u] for b, u in self.unit_of.items()}
            store, sp = {}, {}
            for b, bits in lay.items():
                parts = self._parts(gw, b, bits)
                if "weight" not in parts:
                    continue  # never reached by calibration: runs at reference precision here
                for suf, t in parts.items():
                    store[f"{b}.{suf}"] = t
                sp[b] = dict(specs[b], bits=bits, format=BITS_FORMAT[bits], format_name=BITS_FORMAT[bits])
            session = FakeQuantSession(None, sp, True, part_source=_DictParts(store))
            session._PART_CACHE_BYTES = 0
            session.collect_local = False
            session.install_linear({b: v for b, v in mapping.items() if b in sp})
            errs, idx = [], [0]

            def wrapper(apply_model, args, _s=session, _e=errs, _i=idx):
                x, t, c = args["input"], args["timestep"], args["c"]
                i = _i[0]
                _i[0] += 1
                if i < len(ref_cache):
                    ref = ref_cache[i]  # same trajectory every run: the reference is returned
                else:
                    _s.quant = False
                    ref = apply_model(x, t, **c)
                    ref_cache.append(ref)
                _s.quant = True
                try:
                    q = apply_model(x, t, **c)
                finally:
                    _s.quant = False
                r = _flat(ref)
                _e.append(math.sqrt(float((_flat(q) - r).pow(2).mean() / r.pow(2).mean().clamp(min=1e-30))))
                del q
                return ref

            logging.info(f"{label}: real-GPTQ verification — layout {j + 1}/{len(layouts)} "
                         f"({cfg['steps']} steps).")
            AutoMixedPrecisionSave._sample_with(cfg, self.positive, self.negative, wrapper, session)
            results.append(errs)
            del store, session
        return results

    def finish(self, plan, gptq_specs, gw, writer, prequant, mapping, device, measure_weights):
        label = self.label
        layouts = [self.ref] + list(self.cands)
        res = self._measure(layouts, gptq_specs, gw, mapping, label)
        ref_steps = res[0]
        ref_mean = sum(ref_steps) / max(1, len(ref_steps))
        ref_b = self._bytes(self.ref)
        fmt = lambda xs: " ".join(f"{x:.3f}" for x in xs)
        logging.info(f"{label}: real GPTQ — reference mean relL2 {ref_mean:.4f}  steps [{fmt(ref_steps)}]")
        tried, ok = [], []
        for L, steps in zip(self.cands, res[1:]):
            m = sum(steps) / max(1, len(steps))
            b = self._bytes(L)
            worst = max((s / max(r, 1e-12) for s, r in zip(steps, ref_steps)), default=1.0)
            size_gain, err_gain = 1 - b / ref_b, 1 - m / ref_mean
            good = size_gain >= _BEAT_MARGIN and err_gain >= _BEAT_MARGIN and worst <= _STEP_TOL
            cnt = {k: sum(1 for u in L if L[u] == k) for k in self.choices}
            logging.info(f"{label}: real GPTQ — candidate " + "/".join(f"W{k}:{cnt[k]}" for k in self.choices)
                         + f": {100 * size_gain:+.1f}% smaller, mean relL2 {m:.4f} ({100 * err_gain:+.1f}% better), "
                         f"worst step x{worst:.2f} of reference -> {'PASS' if good else 'fail'}  steps [{fmt(steps)}]")
            tried.append({"bytes": b, "mean": m, "steps": steps, "worst_step_ratio": worst, "pass": good,
                          "counts": {f"w{k}a8": cnt[k] for k in self.choices}})
            if good:
                ok.append((L, b, m))
        bal = self.cfg["beat_balance"]
        if ok:
            if bal == "favor_size":
                L, b, m = min(ok, key=lambda x: x[1])
            elif bal == "favor_quality":
                L, b, m = min(ok, key=lambda x: x[2])
            else:
                L, b, m = max(ok, key=lambda x: min(1 - x[1] / ref_b, 1 - x[2] / ref_mean))
            logging.info(f"{label}: beat_w4w6 — REAL GPTQ smaller and better: {100 * (1 - b / ref_b):.1f}% "
                         f"smaller, mean relL2 {m:.4f} vs {ref_mean:.4f} ({100 * (1 - m / ref_mean):.1f}% better).")
            result = "candidate"
        else:
            L, b, m = self.ref, ref_b, ref_mean
            logging.warning(f"{label}: beat_w4w6 — no candidate is smaller AND better (mean and every step) "
                            "with the real GPTQ weights; writing the reference layout (W4A8 + W6A8 tail).")
            result = "reference (no real-GPTQ win)"

        # ---- copy the chosen parts into the output, fix the plan specs ----
        chosen = {base: L[u] for base, u in self.unit_of.items()}
        new_pre = {}
        for e in plan:
            if e["action"] != "grouped":
                continue
            base = e["out_base"]
            bits = chosen.get(base)
            if bits is None:
                continue
            n, k = self.info[base]
            e["spec"] = grouped_spec(BITS_FORMAT[bits], BITS_FORMAT[bits], k, n, _GROUP)
            if base not in prequant:
                continue  # never reached by calibration: RTN by execute_plan at the chosen width
            parts = self._parts(gw, base, bits)
            for suf, t in parts.items():
                writer.add(f"{base}.{suf}", t)
            if bits == self.primary[base]:
                new_pre[base] = prequant[base]
            else:
                rec = {"gptq": self.recs.get((base, bits))}
                if measure_weights:
                    try:
                        sp = dict(gptq_specs[base], bits=bits, format=BITS_FORMAT[bits],
                                  format_name=BITS_FORMAT[bits])
                        src = e["reader"].get(e["src_key"])
                        rec["weight"] = weight_error(src, parts, sp, device)
                        del src
                    except Exception as ex:
                        logging.warning(f"{label}: weight error for {base} failed: {ex}")
                new_pre[base] = {"records": rec}
            del parts

        rep = self.owner._extra_report.get("auto_mixed")
        if rep is not None:
            counts = {k: sum(1 for u in L if L[u] == k) for k in self.choices}
            n_el = sum(n * k for n, k in self.info.values())
            rep["verification"] = {"method": "real GPTQ weights, teacher-forced, per step",
                                   "reference_mean": ref_mean, "reference_steps": ref_steps,
                                   "candidates": tried, "result": result, "chosen_mean": m,
                                   "step_tolerance": _STEP_TOL}
            rep["counts"] = {f"w{k}a8": counts[k] for k in self.choices}
            rep["avg_bits_per_weight"] = 8.0 * b / max(n_el, 1)
            for u in rep.get("units", {}):
                if u in L:
                    rep["units"][u]["bits"] = L[u]
        return new_pre
