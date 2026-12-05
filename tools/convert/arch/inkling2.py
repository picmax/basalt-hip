"""Inkling 2 (Thinking Machines) — the GGUF path. The checkpoint path is checkpoint_inkling2.py.

The engine reads the token embedding and the output head in BF16 (`model.cpp`: "token_embd.weight is not
BF16 [n_embd][n_vocab]"), and everything else in the form the GGUF stores: the routed experts are copied
into the `experts` blob (NVFP4 keeps its E2M1 codes and UE4M3 scales, Q8_0 its blocks), the attention
projections are served from `gguf` as Q8_0, and the norms and clips as F32. So the only two tensors that
need a form are the embedding and the head; a Q8_0 copy of either is widened to BF16 with --compat-bf16.
"""
from __future__ import annotations

from . import Arch, register

# The two tensors are re-encoded inside the `gguf` section (the Inkling loader reads meta.tensors there and asks for
# BF16); the rest of the pack keeps the source's types. A Q8_0 copy of either needs --compat-bf16.
FORM = {
    "token_embd.weight": "BF16",
    "output.weight": "BF16",
    "attn_sink_proj.weight": "Q8_0",      # the engine's attn_sink: a Q8_0 projection block of 24 columns
    "attn_k_conv_proj.weight": "Q8_0",    # the loop layers' extra conv projections: Q8_0 in the engine's layout
    "attn_v_conv_proj.weight": "Q8_0",
    "loop_q_ctrl_down.weight": "BF16",
    "loop_q_ctrl_forget.weight": "BF16",
    "loop_q_ctrl_gain.weight": "BF16",
    "loop_k_ctrl_down.weight": "BF16",
    "loop_k_ctrl_forget.weight": "BF16",
    "loop_k_ctrl_gain.weight": "BF16",
    "loop_v_ctrl_down.weight": "BF16",
    "loop_v_ctrl_forget.weight": "BF16",
    "loop_v_ctrl_gain.weight": "BF16",
    "loop_ffn_ctrl_down.weight": "BF16",
    "loop_ffn_ctrl_forget.weight": "BF16",
    "loop_ffn_ctrl_gain.weight": "BF16",
    "attn_rel_bias.weight": "F32",
}
GGUF_REGRADE = {
    "attn_rel_bias.weight": "F32T",        # [states, extent] -> [extent, states]: the engine reads it transposed
    "token_embd.weight": "BF16",
    "output.weight": "BF16",
    # the engine reads the attention sink as a Q8_0 projection row block of 24 columns; this revision stores it
    # BF16 under attn_sink_proj, so it is requantized once and also published under the engine's name
    "attn_sink_proj.weight": "Q8_0",
    "attn_k_conv_proj.weight": "Q8_0",
    "attn_v_conv_proj.weight": "Q8_0",
    "loop_q_ctrl_down.weight": "BF16",
    "loop_q_ctrl_forget.weight": "BF16",
    "loop_q_ctrl_gain.weight": "BF16",
    "loop_k_ctrl_down.weight": "BF16",
    "loop_k_ctrl_forget.weight": "BF16",
    "loop_k_ctrl_gain.weight": "BF16",
    "loop_v_ctrl_down.weight": "BF16",
    "loop_v_ctrl_forget.weight": "BF16",
    "loop_v_ctrl_gain.weight": "BF16",
    "loop_ffn_ctrl_down.weight": "BF16",
    "loop_ffn_ctrl_forget.weight": "BF16",
    "loop_ffn_ctrl_gain.weight": "BF16",
}
ALIAS = {"attn_sink_proj.weight": "attn_sink.weight"}


class Inkling2(Arch):
    name = "inkling2"
    form_table = FORM
    gguf_regrade = GGUF_REGRADE
    not_in_dense = frozenset(GGUF_REGRADE)
    sampling_kv = {"general.sampling.temp": 1.0}

    all_in_gguf = True      # the engine's own packs keep every tensor in `gguf`; a dense pool is not written

    def gguf_alias(self, name: str):
        """The name the engine asks for, when the revision renamed a tensor."""
        import re
        return ALIAS.get(re.sub(r"^blk\.\d+\.", "", name))

    def gguf_regrade_rows(self, name, kv: dict):
        """The GGUF pads the embedding and the head to `vocab_size`; the engine's check is against the real tokens."""
        unpadded = kv.get("inkling2.vocab_size_unpadded")
        return int(unpadded) if unpadded else None

    def license(self, kv: dict) -> dict:
        return {"name": kv.get("general.license.name") or "Inkling Community License",
                "url": kv.get("general.license.link") or ""}

    def default_name(self, first_gguf, kv: dict, sections_from: bool = False) -> str:
        return kv.get("general.name") or "Inkling-2-Mini"


# llama.cpp calls the current revision `inkling2_loop`; the pack format and the server's dialect table call it
# `inkling2`, so both names resolve to these rules.
register(Inkling2(), "inkling2", "inkling2_loop")
