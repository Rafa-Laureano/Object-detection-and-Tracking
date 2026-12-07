import torch
from ultralytics.nn.modules.block import AAttn
from ultralytics.nn.modules.conv import Conv


@torch.no_grad()
def adapt_legacy_attention(model):
    """Convert separate QK and V projections to the current QKV layout in memory."""
    converted = 0
    for layer in list(model.modules()):
        if not isinstance(layer, AAttn) or hasattr(layer, "qkv"):
            continue

        qk, value = layer.qk, layer.v
        dim = layer.all_head_dim
        device, dtype = qk.conv.weight.device, qk.conv.weight.dtype
        projection = Conv(qk.conv.in_channels, 3 * dim, 1, act=False).to(device=device, dtype=dtype)

        def combine(qk_tensor, value_tensor):
            q, k = qk_tensor.chunk(2, dim=0)
            shape = (layer.num_heads, layer.head_dim, *q.shape[1:])
            return torch.cat((q.reshape(shape), k.reshape(shape), value_tensor.reshape(shape)), dim=1).flatten(0, 1)

        projection.conv.weight.copy_(combine(qk.conv.weight, value.conv.weight))
        for field in ("weight", "bias", "running_mean", "running_var"):
            getattr(projection.bn, field).copy_(
                combine(getattr(qk.bn, field), getattr(value.bn, field))
            )
        projection.bn.eps = qk.bn.eps
        layer.qkv = projection.train(layer.training)
        del layer.qk, layer.v
        converted += 1
    return converted
