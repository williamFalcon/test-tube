import importlib.util
import inspect
import sys
import types
from unittest.mock import MagicMock, patch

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


def test_grid_search_nb_trials_defaults_to_none():
    parser = HyperOptArgumentParser(strategy='grid_search')
    parser.opt_list('--lr', default=0.1, type=float, tunable=True, options=[0.1, 0.01])
    parser.opt_list('--bs', default=16, type=int, tunable=True, options=[16, 32])
    hparams = parser.parse_args([])

    trials_from_gen = list(hparams.trials())
    trials_list = hparams.generate_trials()
    assert len(trials_from_gen) == 4
    assert len(trials_list) == 4
    assert {(t.lr, t.bs) for t in trials_list} == {
        (0.1, 16),
        (0.1, 32),
        (0.01, 16),
        (0.01, 32),
    }


def test_random_search_without_nb_trials_raises_type_error():
    parser = HyperOptArgumentParser(strategy='random_search')
    parser.opt_list('--lr', default=0.1, type=float, tunable=True, options=[0.1, 0.01])
    hparams = parser.parse_args([])

    with pytest.raises(TypeError, match='random_search'):
        hparams.generate_trials()
    with pytest.raises(TypeError, match='random_search'):
        list(hparams.trials())


def test_optimize_parallel_methods_nb_trials_default_none():
    parser = HyperOptArgumentParser(strategy='grid_search')
    parser.opt_list('--lr', default=0.1, type=float, tunable=True, options=[0.1, 0.01])
    hparams = parser.parse_args([])

    cpu_sig = inspect.signature(parser.optimize_parallel_cpu)
    par_sig = inspect.signature(parser.optimize_parallel)
    assert cpu_sig.parameters['nb_trials'].default is None
    assert par_sig.parameters['nb_trials'].default is None

    mock_pool = MagicMock()
    mock_pool.map.return_value = []
    with patch('test_tube.argparse_hopt.Pool', return_value=mock_pool):
        hparams.optimize_parallel_cpu(lambda x: x)

    assert len(mock_pool.map.call_args[0][1]) == 2


if __name__ == '__main__':
    pytest.main([__file__])
