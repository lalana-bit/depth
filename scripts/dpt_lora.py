"""Low-rank updates for the convolution weights in the PriorDA DPT decoder."""
import torch
from torch import nn
from torch.nn import functional as F


class LoRAConv(nn.Module):
    def __init__(self, base, rank_limit):
        super().__init__()
        if base.groups != 1 or base.padding_mode != 'zeros':
            raise ValueError('DPT LoRA requires standard zero-padded, ungrouped convolutions')
        self.base = base.requires_grad_(False)
        rows, columns = base.weight.shape[0], base.weight[0].numel()
        self.rank = min(rank_limit, rows, columns)
        self.down = nn.Parameter(base.weight.new_empty(self.rank, columns))
        self.up = nn.Parameter(base.weight.new_zeros(rows, self.rank))
        nn.init.kaiming_uniform_(self.down, a=5**.5)
        self.enabled = True

    def forward(self, features):
        base = self.base
        if not self.enabled:
            return base(features)
        # alpha = rank gives unit scaling for every layer, including rank-capped layers.
        weight = base.weight + (self.up @ self.down).reshape_as(base.weight)
        if isinstance(base, nn.ConvTranspose2d):
            return F.conv_transpose2d(features, weight, base.bias, base.stride, base.padding,
                                     base.output_padding, base.groups, base.dilation)
        return F.conv2d(features, weight, base.bias, base.stride, base.padding,
                        base.dilation, base.groups)


def add_dpt_lora(head, rank_limit):
    if rank_limit < 1:
        raise ValueError('LoRA rank limit must be positive')
    targets = [(name, module) for name, module in head.named_modules()
               if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d))]
    if len(targets) != 32:
        raise ValueError(f'Expected 32 PriorDA ViT-S DPT convolutions, found {len(targets)}')
    adapters = {}
    for name, module in targets:
        parent, attribute = name.rsplit('.', 1)
        adapter = LoRAConv(module, rank_limit)
        setattr(head.get_submodule(parent), attribute, adapter)
        adapters[name] = adapter
    return adapters
