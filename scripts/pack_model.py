"""Pack the model's inference tensors for the static browser worker."""

import sys
from array import array
from math import sqrt


def write_browser_model(model, path):
    packed = array("d")

    def affine(layer, norm=None):
        rows = layer.weight.rows
        packed.extend((len(rows[0]), len(rows)))
        bias = [0.0] * len(rows) if layer.bias is None else layer.bias.rows[0]
        if norm is None:
            for row in rows:
                packed.extend(row)
            packed.extend(bias)
        else:
            scale = [weight / sqrt(variance + 1e-5) for weight, variance in zip(norm.weight.rows[0], norm.var)]
            for row, factor in zip(rows, scale):
                packed.extend(value * factor for value in row)
            packed.extend(
                offset + (value - mean) * factor
                for offset, value, mean, factor in zip(norm.bias.rows[0], bias, norm.mean, scale)
            )

    def residual(block):
        affine(block.expand, block.expand_norm)
        affine(block.depth)
        norm = block.depth_norm
        scale = [weight / sqrt(variance + 1e-5) for weight, variance in zip(norm.weight.rows[0], norm.var)]
        packed.extend(scale)
        packed.extend(offset - mean * factor for offset, mean, factor in zip(norm.bias.rows[0], norm.mean, scale))
        affine(block.squeeze)
        affine(block.excite)
        affine(block.project, block.project_norm)

    affine(model.first, model.first_norm)
    for block in (model.trunk, model.pi_block, model.v_block):
        residual(block)
    for layer in (model.pi_dense, model.v_dense, model.v_out, model.pi_out, model.targets):
        affine(layer)
    for layers in model.variants:
        for layer in layers:
            affine(layer)
    if sys.byteorder != "little":
        packed.byteswap()
    with path.open("wb") as stream:
        packed.tofile(stream)
