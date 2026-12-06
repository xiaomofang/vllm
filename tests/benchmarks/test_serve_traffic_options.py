# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.benchmarks import serve
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.mark.parametrize("trace_args", [[], ["--self-timed"]])
def test_timed_trace_rejects_ramp_up(trace_args: list[str]) -> None:
    parser = FlexibleArgumentParser()
    serve.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--dataset-name",
            "timed_trace",
            "--model",
            "test-model",
            "--skip-tokenizer-init",
            "--ramp-up-strategy",
            "linear",
            "--ramp-up-start-rps",
            "10",
            "--ramp-up-end-rps",
            "20",
            *trace_args,
        ]
    )

    with pytest.raises(ValueError, match="--ramp-up-strategy.*--no-self-timed"):
        serve.main(args)
