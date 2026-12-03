import math
import types

import timm
import torch
import torch.nn as nn

from experiment import MODEL_NAME
from checkpoint import read_checkpoint


def build_model(pretrained=True):
    return timm.create_model(
        MODEL_NAME,
        pretrained=pretrained,
        num_classes=6,
        drop_rate=0.0,
        drop_path_rate=0.1,
    )


def load_stage1(path):
    checkpoint = read_checkpoint(path, "ferplus")
    model = build_model(pretrained=False)
    state = checkpoint["model"]
    backbone = {name: value for name, value in state.items()
                if name not in ("head.weight", "head.bias")}
    missing, unexpected = model.load_state_dict(backbone, strict=False)
    if set(missing) != {"head.weight", "head.bias"} or unexpected:
        raise ValueError("checkpoint does not contain the expected Stage-1 ViT")
    # Transfer the encoder and initialise a new classification head.
    nn.init.trunc_normal_(model.head.weight, std=0.02)
    nn.init.zeros_(model.head.bias)
    return model


def _freeze(model):
    for parameter in model.parameters():
        parameter.requires_grad = False


def _unfreeze_head(model):
    for parameter in model.head.parameters():
        parameter.requires_grad = True


def _encoder_eval(model):
    for name, module in model.named_children():
        if name != "head":
            module.eval()


def _linear_probe_train(model, mode=True):
    nn.Module.train(model, mode)
    # Keep dropout and stochastic depth off in the frozen encoder.
    _encoder_eval(model)
    return model


def linear_probe(model):
    _freeze(model)
    _unfreeze_head(model)
    model.train = _linear_probe_train.__get__(model, type(model))
    model.eval()
    return model


class LoRAQKV(nn.Module):
    def __init__(self, qkv, rank, alpha):
        super().__init__()
        self.qkv = qkv
        width = qkv.in_features
        self.scale = alpha / rank
        self.q_a = nn.Linear(width, rank, bias=False)
        self.q_b = nn.Linear(rank, width, bias=False)
        self.v_a = nn.Linear(width, rank, bias=False)
        self.v_b = nn.Linear(rank, width, bias=False)
        nn.init.kaiming_uniform_(self.q_a.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q_b.weight)
        nn.init.zeros_(self.v_b.weight)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # Adapt queries and values; keys use the transferred weights.
        q = q + self.scale * self.q_b(self.q_a(x))
        v = v + self.scale * self.v_b(self.v_a(x))
        return torch.cat((q, k, v), dim=-1)


def apply_lora(model, rank):
    _freeze(model)
    for block in model.blocks:
        block.attn.qkv = LoRAQKV(block.attn.qkv, rank, 2 * rank)
    _unfreeze_head(model)
    return model


class Adapter(nn.Module):
    def __init__(self, width, bottleneck, scale, dropout):
        super().__init__()
        self.down = nn.Linear(width, bottleneck)
        self.up = nn.Linear(bottleneck, width)
        self.dropout = nn.Dropout(dropout)
        self.scale = scale
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.scale * self.up(self.dropout(torch.relu(self.down(x))))


def _adapter_forward(block, x, attn_mask=None, is_causal=False):
    x = x + block.drop_path1(block.ls1(
        block.attn(block.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
    # The adapter runs beside the MLP and receives the unnormalised residual.
    return (x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
            + block.adapter(x))


def apply_adaptformer(model, reduction, scale=0.1, dropout=0.1):
    _freeze(model)
    width = model.embed_dim
    if width % reduction:
        raise ValueError(f"reduction factor {reduction} does not divide {width}")
    for block in model.blocks:
        block.adapter = Adapter(width, width // reduction, scale, dropout)
        block.forward = types.MethodType(_adapter_forward, block)
    _unfreeze_head(model)
    return model


def configure(model, method, rank=4, reduction=12):
    if method == "full_ft":
        for parameter in model.parameters():
            parameter.requires_grad = True
        return model
    if method == "linear_probe":
        return linear_probe(model)
    if method == "lora":
        return apply_lora(model, rank)
    if method == "adaptformer":
        return apply_adaptformer(model, reduction)
    raise ValueError(f"unknown method {method}")


def parameter_counts(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters()
                    if parameter.requires_grad)
    return {"trainable": trainable, "total": total,
            "percentage": 100.0 * trainable / total}
