#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an abliterated model dir from an EXL3 pack and a refusal-cone overlay, without copying the pack.

Every file of the pack is hardlinked into the new dir except config.json. The overlay is copied in as
ablit_overlay.safetensors, and config.json gets quantization_config.exl3_moe.ablit_file naming it, so the dir serves
the abliterated model with no other setting (dense.py, _ablit). Checks before writing: the pack is a deepseek_v41_exl3
checkpoint with EXL3 dense wo_b and shared-expert w2, and every overlay linear is one of them, with a col_scale and a
cone of the shapes the pack's suh and the hidden size give. Same filesystem for the hardlinks; no GPU.

  python3 tools/make_ablit_model_dir.py /models/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw ablit_1214_overlay.safetensors \
      /models/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw-ablit
"""

import argparse
import json
import os
import re
import shutil
import sys

from safetensors import safe_open

OVERLAY_NAME = "ablit_overlay.safetensors"
LINEAR = re.compile(r"^(layers\.\d+\.(?:attn\.wo_b|ffn\.shared_experts\.w2))\.(ablit_col_scale|ablit_cone)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("overlay")
    ap.add_argument("out")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    cfg = json.load(open(os.path.join(a.pack, "config.json")))
    q = cfg.get("quantization_config") or {}
    if q.get("quant_method") != "deepseek_v41_exl3":
        sys.exit(f"{a.pack}: quant_method {q.get('quant_method')!r}, want deepseek_v41_exl3")
    dense_k = ((q.get("exl3_moe") or {}).get("dense") or {}).get("k") or {}
    missing = [m for m in ("attn.wo_b", "ffn.shared_experts.w2") if not dense_k.get(m)]
    if missing:
        sys.exit(f"{a.pack}: no EXL3 dense K for {missing}; the overlay applies to EXL3 dense linears only")
    hidden = int((cfg.get("text_config") or cfg)["hidden_size"])   # 1214's config nests the language model
    wmap = json.load(open(os.path.join(a.pack, "model.safetensors.index.json")))["weight_map"]

    with safe_open(a.overlay, framework="np") as ov:
        keys = list(ov.keys())
        linears = {}
        for k in keys:
            m = LINEAR.match(k)
            if not m:
                sys.exit(f"overlay tensor {k!r} is not a wo_b / shared_experts.w2 col_scale or cone")
            linears.setdefault(m.group(1), {})[m.group(2)] = ov.get_slice(k).get_shape()
    for name, parts in sorted(linears.items()):
        if set(parts) != {"ablit_col_scale", "ablit_cone"}:
            sys.exit(f"{name}: overlay has {sorted(parts)}, want col_scale and cone")
        if name + ".suh" not in wmap:
            sys.exit(f"{name}: the pack has no EXL3 tensors for it")
        with safe_open(os.path.join(a.pack, wmap[name + ".suh"]), framework="np") as f:
            d_in = f.get_slice(name + ".suh").get_shape()[0]
        if parts["ablit_col_scale"] != [d_in]:
            sys.exit(f"{name}: col_scale {parts['ablit_col_scale']}, the pack's suh is [{d_in}]")
        if len(parts["ablit_cone"]) != 2 or parts["ablit_cone"][1] != hidden:
            sys.exit(f"{name}: cone {parts['ablit_cone']}, want [k, {hidden}]")

    os.makedirs(a.out)
    for entry in sorted(os.listdir(a.pack)):
        src = os.path.join(a.pack, entry)
        if entry == "config.json":
            continue
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(a.out, entry), copy_function=os.link)
        else:
            os.link(src, os.path.join(a.out, entry))
    shutil.copyfile(a.overlay, os.path.join(a.out, OVERLAY_NAME))
    q["exl3_moe"]["ablit_file"] = OVERLAY_NAME
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print(f"{a.out}: {len(linears)} abliterated linears from {a.overlay}; pack files hardlinked from {a.pack}")


if __name__ == "__main__":
    main()
