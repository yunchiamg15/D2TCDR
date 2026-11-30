"""Compare reconstructed initial policy with saved best policy on frozen inputs."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from agent.high_hpr_b3 import build_b3_candidates
from agent.strategy import ACTION_NAMES, StrategyAgent, StrategyController
from rng_utils import isolated_rng
from trainer import build_item_popularity_groups


def parameter_stats(initial, saved):
    if set(initial) != set(saved):
        raise ValueError('Policy parameter keys differ; check the architecture.')
    rows = []
    groups = {'ALL': [], 'history_encoder': [], 'strategy_head': []}
    for name in initial:
        if initial[name].shape != saved[name].shape:
            raise ValueError('Policy parameter shape differs: ' + name)
        old = initial[name].double().flatten()
        new = saved[name].double().flatten()
        difference = new - old
        values = (float(old.square().sum()), float(difference.square().sum()),
                  float(difference.abs().max()), int(torch.count_nonzero(difference)))
        row = dict(name=name, initial_l2=math.sqrt(values[0]), delta_l2=math.sqrt(values[1]),
                   relative_l2_percent=100 * math.sqrt(values[1] / values[0]) if values[0] else None,
                   max_absolute_change=values[2], changed_elements=values[3])
        rows.append(row)
        groups['ALL'].append(values)
        groups[name.split('.')[0]].append(values)
    summaries = []
    for name, values in groups.items():
        old_squared = sum(v[0] for v in values)
        delta_squared = sum(v[1] for v in values)
        summaries.append(dict(module=name, initial_l2=math.sqrt(old_squared),
                              delta_l2=math.sqrt(delta_squared),
                              relative_l2_percent=100 * math.sqrt(delta_squared / old_squared)
                                  if old_squared else None))
    return rows, summaries


@torch.no_grad()
def probability_stats(initial, saved, inputs):
    initial.eval()
    saved.eval()
    before = initial(*inputs).softmax(-1)
    after = saved(*inputs).softmax(-1)
    delta = after - before
    kl = (before * (before.clamp_min(1e-12).log() - after.clamp_min(1e-12).log())).sum(-1)
    entropy = lambda p: -(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(3)
    summary = dict(
        mean_absolute_probability_change_pp=float(delta.abs().mean()) * 100,
        max_absolute_probability_change_pp=float(delta.abs().max()) * 100,
        mean_kl_initial_to_saved=float(kl.mean()),
        initial_mean_normalized_entropy=float(entropy(before).mean()),
        saved_mean_normalized_entropy=float(entropy(after).mean()),
        argmax_changed_fraction=float((before.argmax(-1) != after.argmax(-1)).float().mean()),
        action_means={name: dict(initial=float(before[:, i].mean()), saved=float(after[:, i].mean()),
                                 delta_pp=float(delta[:, i].mean()) * 100)
                      for i, name in enumerate(ACTION_NAMES)})
    return before, after, summary


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_dir', type=Path, required=True)
    parser.add_argument('--data_root', type=Path, default=root / 'data')
    parser.add_argument('--prefix', default='HighHPR_ThreeStrategy_target')
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--sample_seed', type=int, default=1997)
    parser.add_argument('--proposal_epoch', type=int, default=0,
                        help='Zero-based epoch used only to create identical fixed proposals')
    parser.add_argument('--preserve_recent', type=int, default=2)
    parser.add_argument('--replacement_topk', type=int, default=10)
    parser.add_argument('--min_cooccurrence', type=int, default=2)
    parser.add_argument('--initial_policy', type=Path, default=None,
                        help='Optional true initial state_dict; otherwise reconstruct using the original seed')
    parser.add_argument('--output_dir', type=Path, default=None)
    args = parser.parse_args()
    if args.samples < 1 or args.proposal_epoch < 0:
        parser.error('samples must be positive and proposal_epoch nonnegative')
    run_dir = args.run_dir
    record = json.loads((run_dir / (args.prefix + '_run_config.json')).read_text())
    config = record['config']
    metadata = None
    with (run_dir / (args.prefix + '_augmentation.jsonl')).open() as handle:
        for line in handle:
            candidate = json.loads(line)
            if candidate.get('event') == 'start':
                metadata = candidate
                break
    if metadata is None or metadata.get('method') != 'strategy_agent':
        raise ValueError('Select a strategy_agent run with a start record.')
    if metadata.get('fingerprint') != record['fingerprint']:
        raise ValueError('Run config and augmentation log fingerprints differ.')

    policy_file = run_dir / (args.prefix + '_policy.pth')
    saved_weights = torch.load(policy_file, map_location='cpu', weights_only=True)
    hidden = saved_weights['history_encoder.weight_hh_l0'].shape[1]
    embedding_dim = saved_weights['history_encoder.weight_ih_l0'].shape[1] - 2
    policy_seed = int(config['random_seed']) + 8001
    with isolated_rng(policy_seed):
        initial = StrategyAgent(embedding_dim, hidden)
    if args.initial_policy is not None:
        initial.load_state_dict(torch.load(args.initial_policy, map_location='cpu', weights_only=True))
    saved = copy.deepcopy(initial)
    saved.load_state_dict(saved_weights)
    parameters, modules = parameter_stats(initial.state_dict(), saved.state_dict())

    # Both policies use the SAME saved recommendation embedding. Only the
    # policy parameters differ; this does not replay historical training states.
    target_file = run_dir / (args.prefix + '.pth')
    target = torch.load(target_file, map_location='cpu', weights_only=True)
    embedding_weight = target['target_embeddings.weight'].detach()
    if embedding_weight.shape[1] != embedding_dim:
        raise ValueError('Recommendation and policy embedding dimensions differ.')
    embedding = nn.Embedding.from_pretrained(embedding_weight, freeze=True)
    del target
    train = pd.read_pickle(args.data_root / config['t_dataset'] / 'train.df')
    holdout = train.sample(frac=config['reward_holdout_ratio'], random_state=config['random_seed']).index
    train = train.drop(index=holdout).reset_index(drop=True)
    train['_row_id'] = range(len(train))
    train['is_augmented'] = 0
    if len(train) != record['target_train_samples']:
        raise ValueError('Training sample count differs from the saved run.')
    popular, tail, _, _ = build_item_popularity_groups(train, config['popular_ratio'])
    pool = metadata['pool']
    state_args = SimpleNamespace(method='random_strategy', device='cpu',
        random_seed=int(config['random_seed']), target_seed=int(config['random_seed']) + 1,
        augmentation_seed=int(config['random_seed']) + 2000,
        high_hpr_pool_ratio=pool.get('pool_ratio') or .2,
        high_hpr_threshold=pool.get('hpr_threshold'), preserve_recent=args.preserve_recent,
        replacement_topk=args.replacement_topk, recent_crop_count=metadata.get('recent_crop_count') or 1)
    controller = StrategyController(train, popular, tail,
        build_b3_candidates(train, args.min_cooccurrence), state_args,
        similarities=build_b3_candidates(train, 1))
    if controller.eligible_ids != set(pool['eligible_ids']):
        raise ValueError('Reconstructed eligible sample IDs differ from the saved run.')
    selected = train[train['_row_id'].isin(controller.eligible_ids)].sample(
        n=min(args.samples, len(controller.eligible_ids)), random_state=args.sample_seed)
    selected = selected.sort_values('_row_id')
    histories, relations, output_rows = [], [], []
    for _, row in selected.iterrows():
        history = [int(v) for v in row['seq'] if int(v) != 0]
        proposal, reason = controller.prepare_replacement(row, args.proposal_epoch)
        relation = controller.relation_features(history, proposal)
        histories.append(history)
        relations.append(relation)
        output_rows.append(dict(row_id=int(row['_row_id']), ReplaceRel=relation[0],
                                EarlyRecentRel=relation[1], proposal_unavailable_reason=reason))
    inputs = controller.policy_inputs(histories, relations, embedding)
    before, after, probabilities = probability_stats(initial, saved, inputs)
    for row, p0, p1 in zip(output_rows, before.tolist(), after.tolist()):
        for i, name in enumerate(ACTION_NAMES):
            row['initial_' + name] = p0[i]
            row['saved_' + name] = p1[i]
            row['delta_pp_' + name] = (p1[i] - p0[i]) * 100

    output = args.output_dir or run_dir / (args.prefix + '_diagnostics')
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(parameters).to_csv(output / 'parameter_changes.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(modules).to_csv(output / 'parameter_modules.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(output_rows).to_csv(output / 'fixed_state_probabilities.csv', index=False, encoding='utf-8-sig')
    report = dict(policy_checkpoint=str(policy_file), embedding_checkpoint=str(target_file),
        fingerprint=record['fingerprint'], initial_policy_seed=policy_seed,
        initialization='loaded' if args.initial_policy else 'reconstructed_from_seed',
        initial_policy_file=str(args.initial_policy) if args.initial_policy else None,
        frozen_state_samples=len(output_rows), proposal_epoch=args.proposal_epoch,
        state_settings=dict(preserve_recent=args.preserve_recent, replacement_topk=args.replacement_topk,
                            min_cooccurrence=args.min_cooccurrence),
        parameter_modules=modules, probabilities=probabilities,
        notes=['Compares initial policy with the SAVED BEST policy, not the last training update.',
               'Initial reconstruction assumes unchanged initialization code and the training PyTorch environment.',
               'Both policies see identical tensors built with the saved target embeddings and fixed proposals.',
               'Relative parameter change is a percent; probability change is in percentage points.',
               'A large argmax change fraction can result from tiny changes near equal probabilities.'])
    (output / 'diagnostic_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Initial seed:', policy_seed, '| initial policy:', report['initialization'])
    print('Comparing initialization -> SAVED BEST policy')
    print('\nParameter changes (relative L2 change is percent):')
    print(pd.DataFrame(modules).to_string(index=False, float_format=lambda v: '%.6g' % v))
    print('\nAction probability means on %d IDENTICAL frozen states:' % len(output_rows))
    print(pd.DataFrame(probabilities['action_means']).T.to_string(float_format=lambda v: '%.6f' % v))
    for name, value in probabilities.items():
        if name != 'action_means':
            print('%s: %.8f' % (name, value))
    print('\nSaved:', output.resolve())


if __name__ == '__main__':
    main()
