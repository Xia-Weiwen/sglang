from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import (
    CompressedTensorsW4A16Mxfp4MoE,
)

__all__ = ["XPUCompressedTensorsMxfp4MoE", "XPUCompressedTensorsMxfp8MoE"]

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )


def _prepack_for_deepklox(layer: torch.nn.Module, weight_names: tuple) -> None:
    from sgl_kernel import prepack_moe_weight_scales_xe3, prepack_moe_weights_xe3
    from sgl_kernel.deepklox_flag import use_deepklox_api

    assert use_deepklox_api(), "MXFP MoE on XPU requires USE_DEEPKLOX=1 (Xe3)"
    for name, weight_name in zip(("w13", "w2"), weight_names):
        weight = getattr(layer, weight_name)
        delattr(layer, weight_name)
        layer.register_parameter(
            f"{name}_weight",
            torch.nn.Parameter(
                prepack_moe_weights_xe3(weight.data), requires_grad=False
            ),
        )
        scale = getattr(layer, f"{name}_weight_scale")
        scale.data = prepack_moe_weight_scales_xe3(scale.data)


class XPUCompressedTensorsMxfp4MoE(CompressedTensorsW4A16Mxfp4MoE):
    """Split-expert compressed-tensors MXFP4 MoE on the Xe3 DeepKLOX grouped GEMM.

    Weights keep the checkpoint's [w1; w3] layout and are only prepacked.
    Activations are quantized to MXFP4 on the fly inside fused_experts.
    """

    def __init__(self):
        super().__init__(has_input_global_scale=False)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _prepack_for_deepklox(layer, ("w13_weight_packed", "w2_weight_packed"))

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        return _apply_fused_experts(
            self.moe_runner_config, layer, dispatch_output, use_mxfp4_w4a16=True
        )


def _apply_fused_experts(config, layer, dispatch_output, **quant_kwargs):
    from sgl_kernel import fused_experts

    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

    topk_weights, topk_ids, _ = dispatch_output.topk_output
    output = fused_experts(
        dispatch_output.hidden_states,
        layer.w13_weight,
        layer.w2_weight,
        topk_weights,
        topk_ids,
        w1_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        activation=config.activation,
        routed_scaling_factor=config.routed_scaling_factor,
        **quant_kwargs,
    )
    return StandardCombineInput(hidden_states=output)


class XPUCompressedTensorsMxfp8MoE(CompressedTensorsMoEScheme):
    """Split-expert compressed-tensors MXFP8 MoE on the Xe3 DeepKLOX grouped GEMM.

    fp8 e4m3 experts with E8M0 group-32 scales; activations are quantized to
    MXFP8 on the fly inside fused_experts.
    """

    group_size = 32

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported
        from sglang.srt.utils import set_weight_attrs

        layer.params_dtype = params_dtype
        w13_n = 2 * intermediate_size_per_partition
        shapes = {
            "w13_weight": (w13_n, hidden_size),
            "w2_weight": (hidden_size, intermediate_size_per_partition),
        }
        scale_attrs = dict(
            extra_weight_attrs,
            quant_method=FusedMoeWeightScaleSupported.GROUP.value,
        )
        for name, (n, k) in shapes.items():
            weight = torch.nn.Parameter(
                torch.empty(num_experts, n, k, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            layer.register_parameter(name, weight)
            set_weight_attrs(weight, extra_weight_attrs)
            scale = torch.nn.Parameter(
                torch.empty(num_experts, n, k // self.group_size, dtype=torch.uint8),
                requires_grad=False,
            )
            layer.register_parameter(f"{name}_scale", scale)
            set_weight_attrs(scale, scale_attrs)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _prepack_for_deepklox(layer, ("w13_weight", "w2_weight"))

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        return _apply_fused_experts(
            self.moe_runner_config, layer, dispatch_output, use_fp8_w8a8=True
        )
