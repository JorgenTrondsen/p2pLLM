"""A model's MTP drafter as Transformers builds it, without the rest of the model, and the chains of guesses it learns from:
each guess starts from the drafter's own state after the one before, as llama.cpp drafts them"""
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
from transformers.modeling_layers import MtpModel

# models whose next guess starts from the state before the final norm, not after it (t_h_nextn in llama.cpp's graph_mtp)
BEFORE_NORM = ("qwen4", "deepseek_v4", "mimo_v2", "step3")


def checkpoint(path):
    """{name: file} of a model's weights"""
    index = Path(path, "model.safetensors.index.json")
    if index.exists():
        return {name: Path(path, file) for name, file in json.loads(index.read_text())["weight_map"].items()}
    return {name: file for file in Path(path).glob("*.safetensors") for name in safe_open(file, "pt").keys()}


class Drafter(nn.Module):
    def __init__(self, path):
        super().__init__()
        config = AutoConfig.from_pretrained(path).get_text_config()
        config.name_or_path, config.dtype = path, torch.bfloat16
        if getattr(config, "num_mtp_layers", None) is None:     # Qwen3.5 and 3.6 have it under another name
            config.num_mtp_layers, config.mtp_layer_types = config.mtp_num_hidden_layers, ["full_attention"]
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
        self.mtp = MtpModel.from_pretrained(model)
        assert len(self.mtp.layers) == 1, "llama.cpp drafts every guess with one MTP layer"

        # the drafter's weights: {name in the checkpoint: name here}
        files, rules, here = checkpoint(path), self.mtp.get_weight_conversions(model), self.mtp.state_dict()
        rules = [[x for x in rules if isinstance(x, kind)] for kind in (WeightRenaming, WeightConverter)]
        of_mtp = MtpModel.get_mtp_weights_regex(model)
        self.names = {name: rename_source_key(name, *rules)[0] for name in files if of_mtp.search(name)}
        self.names = {name: ours for name, ours in self.names.items() if ours in here}

        # what it shares with the model stays as it is
        head = "embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight"
        for part, end in ("embed", "embed_tokens.weight"), ("head", head):
            name = next(x for x in files if x.endswith(end) and not of_mtp.search(x))
            self.register_buffer(part, safe_open(files[name], "pt").get_tensor(name).bfloat16(), persistent=False)
        self.rotary = type(self.mtp.rotary_emb)(config)
        self.mtp.embed_tokens = self.mtp.shared_head = self.mtp.rotary_emb = None

        layer = self.mtp.layers[0]
        norm = getattr(layer, "hyper_connection_mixer", None) or layer.post_norm or self.mtp.shared_post_norm
        norm.register_forward_pre_hook(lambda _, inputs: setattr(self, "before_norm", inputs[0]))
        self.from_before_norm = config.model_type.startswith(BEFORE_NORM)
        if hasattr(layer.mtp_block.self_attn, "indexer"):       # Qwen4
            indexer = layer.mtp_block.self_attn.indexer         # its sparse attention sees all of texts under 2,048 tokens
            indexer.forward = lambda attention_mask, **_: torch.where(
                attention_mask[:, 0], torch.arange(attention_mask.shape[-1], device=attention_mask.device), -1)
            indexer.requires_grad_(False)
            layer.hnorm.group_size = None                       # llama.cpp norms its streams together, not each

    def rows(self, tokens, states, positions, mask, cache):
        """rows [B, N] of tokens, each with the state before it, that see the keys mask [B, N, K] says: what the output layer
        reads after each, and the state its next guess starts from"""
        x = nn.functional.embedding(tokens, self.embed)
        out = self.mtp.layers[0](x, states, position_embeddings=self.rotary(x, positions), position_ids=positions,
                                 attention_mask=mask[:, None], cache=cache)
        return out, self.before_norm if self.from_before_norm else out

    def logits(self, out):
        return nn.functional.linear(out, self.head).float()

    def forward(self, tokens, states, at, n):
        """texts [B, T] with the model's state after each token: chains of n guesses, each given that those before it held,
        from the tokens at [B, A] on. Yields what the output layer reads for every chain's first guess, second, .."""
        (B, T), A = tokens.shape, at.shape[1]
        cache, places = DynamicCache(), torch.arange(T, device=at.device).expand(B, T)
        before = torch.cat([torch.zeros_like(states[:, :1]), states[:, :-1]], 1)
        rows = self.rows(tokens, before, places, places[:, None] <= places[..., None], cache)
        out, state = (x.gather(1, at[..., None].expand(-1, -1, x.shape[-1])) for x in rows)
        yield out
        mask, own = places[:, None] <= at[..., None], torch.eye(A, dtype=torch.bool, device=at.device).expand(B, A, A)
        for i in range(1, n):
            mask = torch.cat([mask, own], -1)       # a chain sees its text so far and its own rows
            out, state = self.rows(tokens.gather(1, (at + i).clamp(max=T - 1)), state, at + i, mask, cache)
            yield out

    def weights(self):
        """the drafter's weights, named as in the model's checkpoint"""
        here, weights = self.mtp.state_dict(), {}
        for name, ours in self.names.items():
            x = here[ours]
            if expert := re.search(r"experts\.(\d+)\.(gate|up|down)_proj", name):    # here one tensor for all experts
                x = x[int(expert[1])]
                x = x if expert[2] == "down" else x.chunk(2)[expert[2] == "up"]
            weights[name] = x.detach().cpu().contiguous()
        return weights
