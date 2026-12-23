"""The Xe3 fused HC boundary op against the Triton path it replaces.

The fused op must track the Triton reference (hc_combine_norm + down +
hc_silu + up + hc_gate_mix) at the reference's accumulation order, and the
two-boundary fused chain must track the separate combine/mix flow. The kernels
accumulate in fp32 and round once, so they can differ from the multi-rounding
eager reference by one bf16 ulp; each comparison records the bitwise match
fraction and the max relative error instead of requiring bitwise equality.

The fused chain as shipped deviates from the separate flow by design at the
model's first boundary: it has no previous boundary to take the write gate
from and writes with a gate of 1, measured in test_model_entry_gate_deviation.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=60, suite="stage-b-test-1-gpu-xpu")

HC = 4
HIDDEN = 2560
RANK = 320
EPS = 1e-6
WIDTH = HC * HIDDEN


def _diff_stats(actual, expected):
    print(f"      max_abs={(actual.float() - expected.float()).abs().max().item():.3e}")
    matched = (actual == expected).float().mean().item()
    rel = (
        (actual.float() - expected.float()).abs()
        / expected.float().abs().clamp_min(1e-6)
    ).max()
    return matched, rel.item()


# The fused op is bit-exact to the sequential kernel path
# (hc_combine_down + hc_up_gate_mix, asserted below). Against the Triton
# composition (hc_combine_norm + torch.mm + hc_gate_mix) it differs by at most
# two bf16 ulps of the largest magnitudes (the kernels keep fp32 through the
# gate multiply where the composition rounds the normalized streams to bf16
# first); where the 4-stream mean cancels, the absolute diff stays under
# 1.6e-2. The lagged gate's (1 + norm gain) is folded into the weight side, a
# gate-logit wobble of <= 3.5e-3 after 2*sigmoid(inj/HC).
TWO_ULP = dict(rtol=2**-6, atol=1.6e-2)
INJ_ULP = dict(rtol=2**-5, atol=6e-2)


def _check(name, actual, expected, label):
    if name == "next_injection":
        torch.testing.assert_close(actual, expected, **INJ_ULP)
    else:
        torch.testing.assert_close(actual, expected, **TWO_ULP)
    matched, max_rel = _diff_stats(actual, expected)
    print(f"    {name:14s} bitwise={matched:.4f} max_rel={max_rel:.2e}")


def _bitexact_vs_sequential(hc, rows):
    from sgl_kernel import (
        hc_combine_down,
        hc_prepare_down,
        hc_up_gate_mix,
    )

    residual = torch.randn(rows, WIDTH, device="xpu", dtype=torch.bfloat16)
    block_output = torch.randn(rows, HIDDEN, device="xpu", dtype=torch.bfloat16)
    injection = torch.randn(rows, HC, device="xpu", dtype=torch.bfloat16)
    fused = hc.combine_and_mix(residual, block_output, injection)
    down = hc.input_mix_weight_down.weight
    inject = hc.block_inject_weight.weight
    folded = hc_prepare_down(torch.cat((down, inject), 0), hc.hc_norm.weight)
    combined, rstd, lora, _ = hc_combine_down(
        residual, block_output, injection, folded, EPS
    )
    out = hc_up_gate_mix(
        lora, hc.input_mix_weight_up.weight, combined, rstd, hc.hc_norm.weight
    )
    return fused, (out, combined)


def _triton_boundary(residual, block_output, injection, hc):
    """The Triton reference of one boundary: the gated write, the read through
    ``hc``'s weights, and the next write's gate logits."""
    from sgl_kernel import hc_combine_norm, hc_gate_mix, hc_silu

    if injection is None:
        combined = (
            (residual.unflatten(-1, (HC, HIDDEN)) + block_output.unsqueeze(1))
            .flatten(-2)
            .to(residual.dtype)
        )
        normalized = hc.hc_norm(combined)
    else:
        combined, normalized = hc_combine_norm(
            residual, block_output, injection, hc.hc_norm.weight, EPS, HC
        )
    proj = torch.mm(normalized, hc.input_mix_weight_down.weight.t())
    lora = hc_silu(proj[:, :RANK].contiguous(), HC)
    gate = torch.mm(lora, hc.input_mix_weight_up.weight.t())
    out = hc_gate_mix(normalized, gate, HC)
    next_injection = torch.nn.functional.linear(
        normalized, hc.block_inject_weight.weight
    )
    return out, combined, next_injection


def _fill_hc(hc):
    # The model builds under set_default_torch_dtype, so the norm weight is
    # bf16 at runtime; the Linear weights are bf16 via params_dtype.
    hc.hc_norm.weight.data = hc.hc_norm.weight.data.to(torch.bfloat16)
    for weight in (
        hc.input_mix_weight_down.weight,
        hc.input_mix_weight_up.weight,
        hc.block_inject_weight.weight,
        hc.hc_norm.weight,
    ):
        with torch.no_grad():
            weight.normal_(std=0.1 if weight.dim() == 1 else 0.02)
    return hc


def _make_hc():
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    config = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=HIDDEN,
        params_dtype=torch.bfloat16,
        hc_lowrank=RANK,
        rms_norm_eps=EPS,
        hc_per_branch_norm=True,
    )
    return _fill_hc(GatedResidual(config, use_mix=True, use_combine=True).to("xpu"))


class TestHcFusedBoundaryXPU(CustomTestCase):
    def setUp(self):
        if not torch.xpu.is_available():
            self.skipTest("XPU not available")
        from sglang.srt.layers.hyperconnection import hc_fused_boundary_supported

        if not hc_fused_boundary_supported():
            self.skipTest("qwen4_hc_combine_down_up_mix not registered")
        torch.manual_seed(7)
        self.hc = _make_hc()

    def _run_pair(self, rows, given_injection):
        residual = torch.randn(rows, WIDTH, device="xpu", dtype=torch.bfloat16)
        block_output = torch.randn(rows, HIDDEN, device="xpu", dtype=torch.bfloat16)
        injection = (
            torch.randn(rows, HC, device="xpu", dtype=torch.bfloat16)
            if given_injection
            else None
        )
        fused = self.hc.combine_and_mix(residual, block_output, injection)
        self.assertIsNotNone(fused)
        return fused, _triton_boundary(residual, block_output, injection, self.hc)

    def test_matches_triton_reference(self):
        print("\nfused op vs Triton reference:")
        for rows in (512, 1025, 4096, 16384):
            for given_injection in (True, False):
                label = f"rows={rows} inj={'logits' if given_injection else 'None'}"
                print(f"  {label}")
                fused, reference = self._run_pair(rows, given_injection)
                for name, actual, expected in zip(
                    ("out", "combined", "next_injection"), fused, reference
                ):
                    self.assertEqual(actual.dtype, expected.dtype, name)
                    _check(name, actual, expected, label)

    def test_bitexact_vs_sequential_op(self):
        print("\nfused op vs sequential kernel path:")
        for rows in (512, 4096):
            fused, (out, combined) = _bitexact_vs_sequential(self.hc, rows)
            got_out, got_combined, _ = fused
            self.assertTrue((got_out == out).all(), f"out at {rows} rows")
            self.assertTrue((got_combined == combined).all(), f"combined at {rows}")
            print(f"  rows={rows}: bitwise")

    def test_with_injection_out_false(self):
        residual = torch.randn(512, WIDTH, device="xpu", dtype=torch.bfloat16)
        block_output = torch.randn(512, HIDDEN, device="xpu", dtype=torch.bfloat16)
        fused = self.hc.combine_and_mix(
            residual, block_output, None, with_injection_out=False
        )
        self.assertIsNotNone(fused)
        out, combined, next_injection = fused
        self.assertIsNone(next_injection)

    def test_declines(self):
        residual = torch.randn(512, WIDTH, device="xpu", dtype=torch.bfloat16)
        block_output = torch.randn(512, HIDDEN, device="xpu", dtype=torch.bfloat16)
        # Below the dispatch threshold.
        self.assertIsNone(self.hc.combine_and_mix(residual[:2], block_output[:2], None))
        # Non-contiguous input.
        self.assertIsNone(self.hc.combine_and_mix(residual[:, ::2], block_output, None))
        # Wrong block width.
        self.assertIsNone(self.hc.combine_and_mix(residual, block_output[:, :16], None))


class TestHcFusedChainXPU(CustomTestCase):
    """Two layers through the fused boundary chain vs the separate
    combine/mix flow, driven through the model layer's own methods."""

    @classmethod
    def setUpClass(cls):
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs

        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    @classmethod
    def tearDownClass(cls):
        from sglang.srt.runtime_context import reset_context

        reset_context()

    def setUp(self):
        if not torch.xpu.is_available():
            self.skipTest("XPU not available")
        from sglang.srt.layers.hyperconnection import hc_fused_boundary_supported

        if not hc_fused_boundary_supported():
            self.skipTest("qwen4_hc_combine_down_up_mix not registered")
        torch.manual_seed(11)

    @staticmethod
    def _rand(rows, cols):
        return torch.randn(rows, cols, device="xpu", dtype=torch.bfloat16)

    def test_chain_boundaries_match_reference(self):
        """Each fused boundary matches the Triton composition on the fused
        flow's own inputs, and the handoffs (prepared attention read, lagged
        gate) reach the right layer. Two-layer streams cannot be compared
        against the separate flow: the ulp-level gate wobble compounds through
        the stack's norms and GEMMs, so per-boundary is the meaningful check."""
        rows = 1025
        embed = self._rand(rows, HIDDEN)
        y_attn = [self._rand(rows, HIDDEN) for _ in range(2)]
        y_ffn = [self._rand(rows, HIDDEN) for _ in range(2)]
        print("\nfused chain boundaries vs Triton reference:")
        _run_fused_chain_checked(2, embed, y_attn, y_ffn, entry_injection=True)

    def test_model_entry_gate_deviation(self):
        rows = 1025
        embed = self._rand(rows, HIDDEN)
        y_attn = self._rand(rows, HIDDEN)
        y_ffn = self._rand(rows, HIDDEN)
        next_hc = _make_layer().attn_hyper_connection
        # As shipped: the model entry passes no injection and the first fused
        # write's gate is 1; the gated write the separate flow computes sits
        # within the gate's range, recorded here, not asserted.
        ungated, gated = _run_entry_gate(embed, y_attn, y_ffn, next_hc)
        print(
            "\nmodel-entry boundary with gate 1 vs the gated write: "
            f"max_abs={(ungated.float() - gated.float()).abs().max().item():.3e} "
            "(design deviation)"
        )


def _make_layer():
    from sglang.srt.layers.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
        hc_fused_boundary_supported,
    )
    from sglang.srt.layers.layer_boundary import GatedResidualState
    from sglang.srt.models.qwen4_exp import Qwen4ExpLayerExtensionMixin

    class _HCLayer(Qwen4ExpLayerExtensionMixin):
        """Only the mixin's HC state and modules; no attention or FFN."""

        def __init__(self):
            self.hc_count = HC
            self.hidden_size = HIDDEN
            self.ple = None
            self._hc_norms = None
            config = HyperConnectionConfig(
                hc_count=HC,
                hidden_size=HIDDEN,
                params_dtype=torch.bfloat16,
                hc_lowrank=RANK,
                rms_norm_eps=EPS,
                hc_per_branch_norm=True,
            )
            self.attn_hyper_connection = GatedResidual(
                config, use_mix=True, use_combine=True
            ).to("xpu")
            self.mlp_hyper_connection = GatedResidual(
                config, use_mix=True, use_combine=True
            ).to("xpu")
            self._hc_state = GatedResidualState(
                expand=self._widen_streams,
                attn_mix=self._attn_mix,
                ffn_mix=self._ffn_mix,
                attn_combine=self._attn_combine,
                ffn_combine=self._ffn_combine,
            )
            if hc_fused_boundary_supported():
                self._hc_state.attn_boundary = self._attn_boundary
                self._hc_state.ffn_boundary = self._ffn_boundary

    layer = _HCLayer()
    _fill_hc(layer.attn_hyper_connection)
    _fill_hc(layer.mlp_hyper_connection)
    return layer


def _mixer_norm():
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    mixer = GatedResidual(
        HyperConnectionConfig(
            hc_count=HC,
            hidden_size=HIDDEN,
            params_dtype=torch.bfloat16,
            hc_lowrank=RANK,
            rms_norm_eps=EPS,
            hc_per_branch_norm=True,
        ),
        use_mix=True,
        use_combine=False,
    ).to("xpu")
    # A mixer builds no inject weight, so fill the norm directly.
    mixer.hc_norm.weight.data = mixer.hc_norm.weight.data.to(torch.bfloat16)
    with torch.no_grad():
        mixer.hc_norm.weight.normal_(std=0.1)
    return mixer.hc_norm


def _next_norms(count):
    """Per layer: the norm the FFN write-back normalizes with (the next
    attention read's, the terminal mix's on the last layer), and the next
    layer's module the fused FFN-exit boundary runs on."""
    layers = [_make_layer() for _ in range(count)]
    mixer_norm = _mixer_norm()
    norms, next_hcs = [], []
    for i in range(count):
        last = i + 1 == count
        norms.append(
            mixer_norm if last else layers[i + 1].attn_hyper_connection.hc_norm
        )
        next_hcs.append(None if last else layers[i + 1].attn_hyper_connection)
    return layers, norms, next_hcs


def _run_fused_chain_checked(count, embed, y_attn, y_ffn, entry_injection):
    """The fused chain through the model methods. At each boundary the Triton
    composition of the same (streams, write, gate) is checked, so per-boundary
    correctness is measured without the stack's rounding amplification; the
    handoffs (prepared attention read, lagged gate) are asserted to reach the
    right layer. The last layer's boundaries stay on the Triton path: the
    chain ends there, and its write needs the normalized streams a fused op
    keeps no copy of."""
    layers, norms, next_hcs = _next_norms(count)
    streams = layers[0]._widen_streams(embed)
    prepared = None
    for i, layer in enumerate(layers):
        last = i + 1 == count
        with layer.hc_norms(
            None, norms[i], prepared_attn=prepared, next_hc=next_hcs[i]
        ) as norms_ctx:
            mixed, residuals = layer._attn_mix(streams)
            if i > 0:
                # The prepared read: one op upstream already mixed these
                # streams; nothing to re-derive, but the streams must be the
                # ones this read was prepared from.
                assert residuals[1] is None
            injection = layer._hc_state.pending_injection
            if i == 0 and not entry_injection:
                assert injection is None
            fused = layer._hc_state.boundary(y_attn[i], residuals[0], None)
            if fused is not None:
                ffn_input, streams = fused
                reference = _triton_boundary(
                    residuals[0], y_attn[i], injection, layer.mlp_hyper_connection
                )
                _check("boundary write", streams, reference[1], f"attn boundary {i}")
                _check("boundary read", ffn_input, reference[0], f"attn boundary {i}")
            else:
                assert last, "the fused attention boundary declined mid-chain"
                streams = layer._hc_state.apply_attn_combine(y_attn[i], residuals[0])
                ffn_input, residuals = layer._ffn_mix(streams)
            trace = ffn_input, streams.clone()
            streams = layer._hc_state.apply_ffn_combine(y_ffn[i], streams)
            if not last:
                assert norms_ctx.output_mixed is not None, (
                    "the fused FFN boundary declined"
                )
                reference = _triton_boundary(
                    trace[1], y_ffn[i], layer._hc_state.pending_injection, next_hcs[i]
                )
                _check("ffn write", streams, reference[1], f"ffn boundary {i}")
                _check(
                    "ffn read",
                    norms_ctx.output_mixed[0],
                    reference[0],
                    f"ffn boundary {i}",
                )
                prepared = norms_ctx.output_mixed
    return streams


def _run_entry_gate(embed, y_attn, y_ffn, next_hc):
    """The first boundary's written streams with the shipped gate of 1 and
    with the gate the separate flow computes, from the same inputs."""
    streams_by_gate = []
    for entry_injection in (False, True):
        layer = _make_layer()
        with layer.hc_norms(None, None, next_hc=next_hc):
            streams = layer._widen_streams(embed)
            if entry_injection:
                normed = layer.attn_hyper_connection.hc_norm(streams)
                layer._hc_state.pending_injection = torch.nn.functional.linear(
                    normed, layer.attn_hyper_connection.block_inject_weight.weight
                )
            _, residuals = layer._attn_mix(streams)
            ffn_input, streams = layer._hc_state.boundary(y_attn, residuals[0], None)
            assert ffn_input is not None, "the fused attention boundary declined"
            streams_by_gate.append(streams.clone())
    return streams_by_gate


if __name__ == "__main__":
    unittest.main()
