import contextlib
import copy
import io
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from agent.high_hpr_b3 import build_b3_candidates
from agent.high_hpr_policy import build_high_hpr_pool
from agent.strategy import ACTION_NAMES, StrategyController
from model import Att_Diffuse_model, create_model_diffu
from trainer import augment_training_batch, build_item_popularity_groups, model_train


def settings(**overrides):
    values = dict(method='strategy_agent', device='cpu', random_seed=1997,
        target_seed=1998, augmentation_seed=3997, high_hpr_pool_ratio=1.,
        high_hpr_threshold=None, preserve_recent=2, replacement_topk=10,
        min_cooccurrence=2, recent_crop_count=1, hidden_size=8, agent_hidden=8,
        agent_lr=.001, agent_entropy_coef=0., reward_baseline_window=10,
        agent_budget_ratio=0., p=.3, w=1., batch_size=3, source_item_num=128,
        target_item_num=128, item_num=128, max_len=8, emb_dropout=0., dropout=0.,
        num_blocks=1, hidden_act='gelu', schedule_sampler_name='uniform',
        diffusion_steps=4, noise_schedule='trunc_lin', rescale_timesteps=True,
        lambda_uncertainty=.001, epochs=1, num_gpu=1, metric_ks=[5, 10, 20],
        optimizer='Adam', lr=.001, weight_decay=0., decay_step=100, gamma=.1,
        agent_enabled=1, popular_ratio=.2, reward_eval_samples=0,
        reward_ref_overall=0., reward_ref_popular=0., reward_lambda_overall=1.,
        reward_lambda_popular=1., reward_epsilon_overall=.002,
        reward_epsilon_popular=.002, loss_lambda=1., eval_interval=1, patience=5,
        s_dataset='movie', t_dataset='video', batch_protocol='complete')
    values.update(overrides)
    return SimpleNamespace(**values)


def sample_frame():
    histories = [[0, 0, 1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 1, 2, 5, 6],
                 [0, 0, 0, 0, 0, 0, 5, 6], [0, 0, 20, 21, 22, 23, 5, 6],
                 [0, 0, 1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 1, 5, 6]]
    return pd.DataFrame(dict(seq=histories, next=[20, 21, 20, 21, 1, 22],
        len_seq=[sum(v != 0 for v in s) for s in histories],
        _row_id=list(range(len(histories))), is_augmented=0))


class StrategyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.train = sample_frame()
        self.popular = {1, 2, 3, 4, 5, 6}
        self.tail = {20, 21, 22, 23, 30, 31}
        self.candidates = {v: [(5, .99), (20, .9), (30, .8), (31, .7)]
                           for v in range(1, 5)}
        self.embedding = nn.Embedding(129, 8)

    def controller(self, **overrides):
        return StrategyController(self.train, self.popular, self.tail,
                                  self.candidates, settings(**overrides))

    @staticmethod
    def force_action(controller, action):
        with torch.no_grad():
            last = controller.policy.strategy_head[-1]
            last.weight.zero_()
            last.bias.fill_(-1000.)
            last.bias[action] = 1000.

    def test_pool_ranking_and_threshold_are_different(self):
        ranked, meta = build_high_hpr_pool(self.train, self.popular, self.tail, .2, 1997)
        thresholded, threshold_meta = build_high_hpr_pool(
            self.train, self.popular, self.tail, .2, 1997, threshold=.875)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(thresholded, {0, 1, 2, 5})
        self.assertEqual(meta['tail_next'], 5)
        self.assertEqual(threshold_meta['definition'], 'hpr_threshold')
        self.assertNotIn(4, thresholded)  # Popular-next never enters the pool.

    def test_all_eligible_get_a_decision_even_with_zero_legacy_budget(self):
        controller = self.controller()
        self.force_action(controller, 0)
        original = copy.deepcopy(self.train)
        result, log_prob, entropy, stats = controller.augment(self.train, 0, self.embedding)
        self.assertEqual(stats['decisions'], 5)
        self.assertEqual(stats['copies'], 5)
        self.assertEqual(set(stats['selected_ids']), controller.eligible_ids)
        self.assertEqual(len(result), len(self.train) + 5)
        self.assertEqual(stats['action_counts']['A1_copy'], 5)
        self.assertIsNotNone(log_prob)
        self.assertIsNotNone(entropy)
        pd.testing.assert_frame_equal(self.train, original)
        for _, duplicate in result[result.is_augmented == 1].iterrows():
            row = self.train.iloc[int(duplicate['_row_id'])]
            self.assertEqual(duplicate['next'], row['next'])
            self.assertEqual(duplicate['seq'], row['seq'])
            self.assertIsNot(duplicate['seq'], row['seq'])

    def test_threshold_excludes_the_exact_boundary(self):
        frame = pd.DataFrame(dict(seq=[[1] * 7 + [20], [1] * 8], next=[21, 21],
                                  _row_id=[0, 1]))
        ids, _ = build_high_hpr_pool(frame, {1}, {20, 21}, .2, 1997, threshold=.875)
        self.assertEqual(ids, {1})

    def test_only_pool_members_receive_strategies(self):
        controller = self.controller(high_hpr_threshold=.875)
        result, _, _, stats = controller.augment(self.train, 0, self.embedding)
        self.assertEqual(set(result[result.is_augmented == 1]._row_id), {0, 1, 2, 5})
        self.assertEqual(stats['decisions'], 4)

    def test_a2_uses_the_exact_proposal_in_the_state(self):
        controller = self.controller()
        self.force_action(controller, 1)
        result, _, _, stats = controller.augment(self.train, 3, self.embedding)
        duplicates = result[result.is_augmented == 1].set_index('_row_id')
        for decision in stats['sample_decisions']:
            row_id = decision['row_id']
            original = self.train.iloc[row_id]
            duplicate = duplicates.loc[row_id]
            before = [v for v in original['seq'] if v]
            after = [v for v in duplicate['seq'] if v]
            proposal = decision['proposal']
            self.assertEqual(duplicate['next'], original['next'])
            self.assertEqual(duplicate['len_seq'], original['len_seq'])
            self.assertEqual(before[-2:], after[-2:])
            if proposal is None:
                self.assertEqual(before, after)
                self.assertIsNotNone(decision['fallback'])
            else:
                self.assertEqual(after[proposal['position']], proposal['new_item'])
                self.assertEqual(sum(a != b for a, b in zip(before, after)), 1)
                self.assertEqual(decision['ReplaceRel'], proposal['similarity'])
                self.assertNotIn(proposal['new_item'], before + [0, original['next']])
        self.assertEqual(stats['replaced'] + stats['replacement_fallbacks'], stats['copies'])

    def test_a3_deletes_oldest_rebuilds_padding_and_keeps_recent(self):
        controller = self.controller()
        self.force_action(controller, 2)
        result, _, _, stats = controller.augment(self.train, 0, self.embedding)
        for _, duplicate in result[result.is_augmented == 1].iterrows():
            before = [v for v in self.train.iloc[int(duplicate['_row_id'])]['seq'] if v]
            after = [v for v in duplicate['seq'] if v]
            self.assertEqual(after, before[1:] if len(before) > 2 else before)
            self.assertEqual(len(duplicate['seq']), 8)
            self.assertEqual(duplicate['len_seq'], len(after))
            self.assertEqual(duplicate['seq'], [0] * (8 - len(after)) + after)
        self.assertEqual(stats['cropped'], 4)
        self.assertEqual(stats['crop_fallbacks'], 1)

    def test_short_histories_and_no_candidates_still_get_copies(self):
        controller = StrategyController(self.train, self.popular, self.tail, {}, settings())
        self.force_action(controller, 1)
        _, _, _, stats = controller.augment(self.train, 0, self.embedding)
        self.assertEqual(stats['copies'], 5)
        self.assertEqual(stats['replacement_fallbacks'], 5)
        self.assertEqual(stats['too_short'], 1)
        self.assertGreater(stats['no_candidate'], 0)

    def test_state_is_per_sample_order_sensitive_and_padding_independent(self):
        controller = self.controller()
        first = controller.policy_inputs([[1, 2, 5, 6], [2, 1, 5, 6]],
                                         [[.8, .2], [.8, .2]], self.embedding)
        logits = controller.policy(*first)
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertFalse(torch.allclose(logits[0], logits[1]))
        # Encoding the same history alone or alongside a longer sequence agrees.
        mixed = controller.policy_inputs([[1, 2, 5, 6], [1, 2, 3, 4, 5, 6]],
                                         [[.8, .2], [.8, .2]], self.embedding)
        self.assertTrue(torch.allclose(logits[0], controller.policy(*mixed)[0], atol=1e-6))

    def test_policy_update_after_recommender_step_has_separate_gradients(self):
        controller = self.controller()
        controller.baseline.update(0.)
        _, log_prob, entropy, _ = controller.augment(self.train, 0, self.embedding)
        # Simulate the intervening recommendation update before REINFORCE.
        with torch.no_grad():
            self.embedding.weight.add_(.1)
        previous = {k: v.clone() for k, v in controller.policy.state_dict().items()}
        update = controller.update(.3, log_prob, entropy)
        self.assertIsNone(self.embedding.weight.grad)
        self.assertGreater(update['head_grad_norms']['history_encoder'], 0.)
        self.assertGreater(update['head_grad_norms']['strategy_head'], 0.)
        self.assertTrue(any(not torch.equal(previous[k], v)
                            for k, v in controller.policy.state_dict().items()))

    def test_proposals_and_actions_are_reproducible(self):
        a, b = self.controller(), self.controller()
        torch.rand(50)  # Policy and proposal RNGs are independent of global draws.
        _, _, _, sa = a.augment(self.train, 4, self.embedding)
        _, _, _, sb = b.augment(self.train, 4, self.embedding)
        self.assertEqual(sa['sample_decisions'], sb['sample_decisions'])
        for row in self.train.to_dict('records'):
            self.assertEqual(a.prepare_replacement(row, 4), b.prepare_replacement(row, 4))

    def test_empty_batch_pool_needs_no_policy_or_reward_update(self):
        controller = self.controller()
        batch = self.train.iloc[[4]].copy()
        result, log_prob, entropy, stats = controller.augment(batch, 0)
        self.assertEqual(len(result), 1)
        self.assertEqual(stats['decisions'], 0)
        self.assertIsNone(log_prob)
        self.assertIsNone(entropy)

    def test_random_and_fixed_crop_do_not_create_learned_policies(self):
        for method in ('random_strategy', 'recent_crop'):
            controller = self.controller(method=method)
            _, log_prob, entropy, stats = controller.augment(self.train, 0)
            self.assertIsNone(controller.policy)
            self.assertIsNone(log_prob)
            self.assertIsNone(entropy)
            self.assertEqual(stats['copies'], 5)

    def test_full_similarity_counts_and_repeat_item_similarity(self):
        controller = self.controller()
        controller.similarities = {1: {5: .2, 6: .4}}
        self.assertAlmostEqual(controller.relation_features([1, 2, 5, 6], None)[1], .3)
        self.assertEqual(controller.similarity(5, 5), 1.)
        one_pair = pd.DataFrame(dict(seq=[[1, 5]], next=[20]))
        self.assertFalse(build_b3_candidates(one_pair, 2))
        self.assertEqual(build_b3_candidates(one_pair, 1)[1], [(5, 1.)])

    def test_legacy_remainder_adds_copies_without_adding_originals(self):
        controller = self.controller()
        self.force_action(controller, 0)
        batch = self.train.iloc[[0, 1, 4]].copy().reset_index(drop=True)
        trailing = self.train.iloc[[2, 3, 5]]
        result, _, _, stats = augment_training_batch(
            controller, batch, 0, self.embedding, trailing_rows=trailing)
        self.assertEqual(result[result.is_augmented == 0]._row_id.tolist(), [0, 1, 4])
        self.assertEqual(set(result[result.is_augmented == 1]._row_id), {0, 1, 2, 3, 5})
        self.assertEqual(stats['copies'], 5)
        self.assertEqual(stats['copies_from_legacy_remainder'], 3)
        self.assertEqual(len(result), 3 + 5)

    def test_real_d2tcdr_epoch_covers_partial_batch_and_saves_policy(self):
        self.run_real_epoch('complete')

    def test_real_legacy_epoch_keeps_original_batches_and_covers_whole_pool(self):
        self.run_real_epoch('legacy')

    def run_real_epoch(self, batch_protocol):
        train = self.train.drop(columns=['_row_id', 'is_augmented'])
        # Seven rows with batch_size=3 forces a final one-sample Target batch.
        train = pd.concat([train, train.iloc[[5]]], ignore_index=True)
        evaluation = pd.DataFrame(dict(
            seq=[[0, 0, 1, 2, 3, 4, 5, 6]] * 5,
            len_seq=[6] * 5, next=[5, 20, 6, 21, 22]))
        evaluation['negative_samples'] = [
            [int(y)] + [v for v in range(1, 129) if v != int(y)][:100]
            for y in evaluation['next']]
        with tempfile.TemporaryDirectory() as directory:
            args = settings(target_model_path=str(Path(directory) / 'smoke_target.pth'),
                            source_model_path=str(Path(directory) / 'smoke_source.pth'),
                            batch_protocol=batch_protocol)
            model = Att_Diffuse_model(create_model_diffu(args), args)
            with contextlib.redirect_stdout(io.StringIO()):
                best, results = model_train(train, evaluation, evaluation, None, model,
                    args, logging.getLogger('strategy_test'), False, reward_data=evaluation)
            self.assertIsInstance(best, Att_Diffuse_model)
            self.assertIn('HR@10', results)
            records = [json.loads(line) for line in
                       (Path(directory) / 'smoke_target_augmentation.jsonl').read_text().splitlines()]
            summary = records[-1]
            self.assertEqual(summary['event'], 'epoch_summary')
            self.assertEqual(summary['decisions'], summary['pool_size'])
            self.assertEqual(summary['copies'], summary['pool_size'])
            self.assertEqual(sum(summary['action_counts'].values()), summary['pool_size'])
            self.assertEqual(summary['pool_size'], 7)
            self.assertEqual([r['batch'] for r in records if 'batch' in r],
                             [0, 1] if batch_protocol == 'legacy' else [0, 1, 2])
            self.assertEqual(summary['original_samples_trained'],
                             6 if batch_protocol == 'legacy' else 7)
            self.assertEqual(summary['validation_samples_evaluated'],
                             3 if batch_protocol == 'legacy' else 5)
            self.assertEqual(summary['copies_from_legacy_remainder'],
                             1 if batch_protocol == 'legacy' else 0)
            policy = Path(directory) / 'smoke_target_policy.pth'
            self.assertTrue(policy.is_file())
            self.assertTrue(any(k.startswith('history_encoder')
                                for k in torch.load(policy, weights_only=True)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
