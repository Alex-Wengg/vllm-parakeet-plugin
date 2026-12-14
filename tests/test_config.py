# SPDX-License-Identifier: Apache-2.0
"""Graph tuning must be validated before loading a checkpoint."""

from types import SimpleNamespace

import pytest

from vllm_parakeet_plugin.config import ParakeetForTDTConfig


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"parakeet_encoder_frame_step": 128, "parakeet_decode_iterations_per_graph": 2},
    ],
)
def test_graph_options_reach_model_config(options):
    hf_config = SimpleNamespace(**options)
    config = SimpleNamespace(
        use_v2_model_runner=True,
        model_config=SimpleNamespace(
            hf_config=hf_config,
            enforce_eager=False,
            quantization=None,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1
        ),
        speculative_config=None,
    )
    ParakeetForTDTConfig.verify_and_update_config(config)
    assert hf_config.parakeet_encoder_frame_step == options.get(
        "parakeet_encoder_frame_step", 512
    )
    assert hf_config.parakeet_decode_iterations_per_graph == options.get(
        "parakeet_decode_iterations_per_graph", 4
    )


@pytest.mark.parametrize(
    "name", ["parakeet_encoder_frame_step", "parakeet_decode_iterations_per_graph"]
)
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_graph_options_fail_before_model_loading(name, value):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(**{name: value}))
    )
    with pytest.raises(ValueError, match="positive integer"):
        ParakeetForTDTConfig.verify_and_update_config(config)
