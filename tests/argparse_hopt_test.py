import importlib.util
import sys
import types

import numpy as np
import pytest


def _stub_missing_tensorboard_deps():
    if (
        importlib.util.find_spec('tensorboard') is None
        and 'tensorboard' not in sys.modules
    ):
        tb_mod = types.ModuleType('tensorboard')
        tb_compat = types.ModuleType('tensorboard.compat')
        tb_proto = types.ModuleType('tensorboard.compat.proto')
        tb_event = types.ModuleType('tensorboard.compat.proto.event_pb2')
        tb_event.Event = object
        tb_event.SessionLog = object
        sys.modules.update({
            'tensorboard': tb_mod,
            'tensorboard.compat': tb_compat,
            'tensorboard.compat.proto': tb_proto,
            'tensorboard.compat.proto.event_pb2': tb_event,
        })
    if importlib.util.find_spec('torch') is None and 'torch' not in sys.modules:
        torch_mod = types.ModuleType('torch')
        torch_utils = types.ModuleType('torch.utils')
        torch_tb = types.ModuleType('torch.utils.tensorboard')
        torch_tb.SummaryWriter = object
        torch_tb.FileWriter = object
        sys.modules.update({
            'torch': torch_mod,
            'torch.utils': torch_utils,
            'torch.utils.tensorboard': torch_tb,
        })


_stub_missing_tensorboard_deps()

from test_tube.argparse_hopt import HyperOptArgumentParser  # noqa: E402


def test_hello():
    assert 4 == 4


def test_opt_range_int_with_log_base():
    np.random.seed(0)
    parser = HyperOptArgumentParser(strategy='random_search')
    parser.opt_range(
        '--batch-size',
        type=int,
        default=1500,
        tunable=True,
        low=16,
        high=8192,
        nb_samples=10,
        log_base=10,
    )

    hparams = parser.parse_args([])
    trials = list(hparams.trials(10))
    values = [t.batch_size for t in trials]

    assert len(values) == 10
    assert len(set(values)) == 10
    assert all(type(v) is int for v in values)
    assert all(16 <= v < 8192 for v in values)


def test_opt_range_int_log_base_edge_and_float_unchanged():
    np.random.seed(1)
    parser = HyperOptArgumentParser()
    parser.opt_range(
        '--lr',
        type=float,
        default=0.01,
        tunable=True,
        low=1e-4,
        high=1e-1,
        nb_samples=5,
        log_base=10,
    )
    parser.opt_range(
        '--fixed',
        type=int,
        default=16,
        tunable=True,
        low=16,
        high=16,
        nb_samples=1,
        log_base=2,
    )

    hparams = parser.parse_args([])
    trials = list(hparams.trials(5))
    assert all(isinstance(t.lr, float) and 1e-4 <= t.lr <= 1e-1 for t in trials)
    assert all(type(t.fixed) is int and t.fixed == 16 for t in trials)

    parser_large = HyperOptArgumentParser()
    parser_large.opt_range(
        '--large',
        type=int,
        default=1,
        tunable=True,
        low=1,
        high=2_000_000,
        nb_samples=5,
        log_base=10,
    )
    large_vals = [t.large for t in parser_large.parse_args([]).trials(5)]
    assert len(set(large_vals)) == 5
    assert all(type(v) is int and 1 <= v < 2_000_000 for v in large_vals)

    with pytest.raises(ValueError):
        parser_large.opt_range(
            '--too-many',
            type=int,
            default=1,
            tunable=True,
            low=1,
            high=4,
            nb_samples=5,
            log_base=10,
        )


if __name__ == '__main__':
    pytest.main([__file__])
