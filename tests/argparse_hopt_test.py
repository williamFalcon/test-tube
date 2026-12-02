import importlib.util
import sys
import types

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


def test_parse_args_with_list_nargs_and_defaults():
    parser = HyperOptArgumentParser(strategy='random_search')
    parser.add_argument('--input_idx', nargs='+', type=int, default=[0, 1])
    parser.add_argument('--output_idx', nargs='+', type=int, default=[2])

    args = parser.parse_args([])
    assert args.input_idx == [0, 1]
    assert args.output_idx == [2]

    args_cli = parser.parse_args(['--input_idx', '3', '4', '--hpc_exp_number', '7'])
    assert args_cli.input_idx == [3, 4]
    assert args_cli.output_idx == [2]
    assert args_cli.hpc_exp_number == 7


def test_parse_args_with_unhashable_defaults_and_unknown_args():
    parser = HyperOptArgumentParser(strategy='grid_search')
    parser.add_argument('--cfg', default={'a': [1, 2]})

    args = parser.parse_args([])
    assert args.cfg == {'a': [1, 2]}

    with pytest.raises(SystemExit):
        parser.parse_args(['--unknown_arg', '1'])


if __name__ == '__main__':
    pytest.main([__file__])
