"""Run a matching RES90 baseline followed by the per-sample strategy agent."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from agent.factor_config import FACTOR_METHODS, FACTOR_LEARNED, add_factor_arguments


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--init_source_model', required=True, type=Path)
    parser.add_argument('--data_root', type=Path, default=root / 'data')
    parser.add_argument('--output_dir', type=Path, default=root / 'outputs' / 'three_strategy_legacy')
    parser.add_argument('--methods', nargs='+', default=['baseline', 'strategy_agent'],
                        choices=['baseline', 'model_b', 'b3_full', 'recent_crop',
                                 'random_strategy', 'strategy_agent'] + sorted(FACTOR_METHODS))
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--random_seed', type=int, default=1997)
    parser.add_argument('--reward_eval_samples', type=int, default=1024)
    parser.add_argument('--high_hpr_pool_ratio', type=float, default=.2)
    parser.add_argument('--high_hpr_threshold', type=float, default=None)
    parser.add_argument('--recent_crop_count', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--batch_protocol', choices=['legacy', 'complete'], default='legacy')
    parser.add_argument('--agent_entropy_coef', type=float, default=0.)
    parser.add_argument('--reward_reference', type=Path, default=None,
                        help='Reuse a matching legacy baseline JSON from another output directory')
    parser.add_argument('--agent_lr', type=float, default=.0001)
    add_factor_arguments(parser)
    args = parser.parse_args()
    source = args.init_source_model.resolve()
    if not source.is_file():
        parser.error('Source checkpoint does not exist: ' + str(source))
    data_root, output = args.data_root.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    common = [sys.executable, str(root / 'src' / 'main.py'), '--skip_source_pretrain',
              '--init_source_model', str(source), '--data_root', str(data_root),
              '--output_dir', str(output), '--log_file', str(output / 'logs') + '/',
              '--device', args.device, '--batch_protocol', args.batch_protocol]
    for name in ('random_seed', 'reward_eval_samples', 'high_hpr_pool_ratio',
                 'recent_crop_count', 'epochs', 'batch_size', 'agent_entropy_coef', 'agent_lr'):
        common += ['--' + name, str(getattr(args, name))]
    if args.high_hpr_threshold is not None:
        common += ['--high_hpr_threshold', str(args.high_hpr_threshold)]
    # A baseline always runs first if included, even if listed after the agent.
    methods = list(dict.fromkeys(args.methods))
    if 'baseline' in methods:
        methods.remove('baseline')
        methods.insert(0, 'baseline')
    reference = (args.reward_reference.resolve() if args.reward_reference is not None
                 else output / 'V3_NoAgent_RES90_target_reward_reference.json')
    for method in methods:
        command = common + ['--method', method]
        if method in FACTOR_METHODS:
            command += ['--candidate_temperature', str(args.candidate_temperature)]
        if method == 'strategy_agent' or method in FACTOR_LEARNED:
            if not reference.is_file():
                parser.error('Run baseline first to create: ' + str(reference))
            command += ['--reward_reference', str(reference)]
        print('Running:', shlex.join(command), flush=True)
        subprocess.run(command, cwd=root / 'src', check=True)


if __name__ == '__main__':
    main()
