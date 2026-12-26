"""One replacement per eligible copy, with learned per-sample factor weights."""
import math

import pandas as pd
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.utils.rnn import pack_padded_sequence

from rng_utils import isolated_rng
from .factor_config import FACTOR_LEARNED, FACTOR_METHODS, FACTOR_NAMES
from .high_hpr_policy import empty_stats
from .reward import RewardBaseline
from .strategy import StrategyController


class FactorAgent(nn.Module):
    def __init__(self, embedding_dim, hidden=32, use_source=True):
        super().__init__()
        # Token extras: Popular bit, relative position, replacement-position bit.
        self.history_encoder = nn.GRU(embedding_dim + 3, hidden, batch_first=True)
        self.factor_head = nn.Sequential(nn.Linear(hidden + (2 if use_source else 1), hidden),
                                         nn.ReLU(), nn.Linear(hidden, 3 if use_source else 2))

    def forward(self, embeddings, token_features, lengths, relations):
        tokens = torch.cat((embeddings.detach(), token_features), dim=-1)
        packed = pack_padded_sequence(tokens, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.history_encoder(packed)
        return self.factor_head(torch.cat((hidden[-1], relations), -1)).softmax(-1)


class FactorController(StrategyController):
    action_names = ('replace', 'fallback_copy')  # fallback is an outcome, never a policy action.

    def __init__(self, train, popular, tail, candidates, args, similarities=None, pretrained_relations=None):
        if args.method not in FACTOR_METHODS:
            raise ValueError('Unknown replacement-factor method')
        super().__init__(train, popular, tail, candidates, args, similarities=similarities)
        self.use_source = args.method != 'factor_agent_no_source'
        if self.use_source and pretrained_relations is None:
            raise ValueError('This factor method requires frozen Source-pretrained item relations')
        self.pretrained_relations = pretrained_relations if self.use_source else None
        self.factor_names = FACTOR_NAMES if self.use_source else FACTOR_NAMES[:2]
        self.state_names = ['marked_history_GRU', 'OldRecentRel']
        if self.use_source:
            self.state_names.append('PretrainedOldRecentRel')
        if args.method in FACTOR_LEARNED:
            with isolated_rng(self.policy_seed):
                self.policy = FactorAgent(args.hidden_size, args.agent_hidden, self.use_source).to(self.device)
            self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=args.agent_lr)
            self.baseline = RewardBaseline(args.reward_baseline_window)

    def prepare_replacement(self, row, epoch):
        history = [int(v) for v in row['seq'] if int(v) != 0]
        if len(history) <= self.args.preserve_recent:
            return None, 'too_short'
        positions = [p for p in range(len(history) - self.args.preserve_recent)
                     if history[p] in self.popular]
        if not positions:
            return None, 'no_older_popular'
        position = self.edit_rng(epoch, int(row['_row_id'])).choice(positions)
        old_item = history[position]
        # Preserve the existing TRAIN-only exclusion rule. The label is never
        # an input to the GRU, factor weights, S2/S3 or candidate factor scores.
        blocked = set(history) | {0, int(row['next'])}
        legal = [(int(item), float(sim)) for item, sim in self.candidates.get(old_item, [])
                 if int(item) not in blocked][:self.args.replacement_topk]
        if not legal:
            return None, 'no_candidate'
        return dict(position=position, old_item=old_item,
                    candidates=[v for v, _ in legal], replace_rel=[s for _, s in legal]), None

    def candidate_features(self, row, epoch):
        history = [int(v) for v in row['seq'] if int(v) != 0]
        plan, reason = self.prepare_replacement(row, epoch)
        item = dict(history=history, plan=plan, reason=reason, pretrained_old_recent=None,
                    old_recent=None, factors=None, relations=None)
        if plan is None:
            return item
        recent = history[-2:]
        old_recent = sum(self.similarity(plan['old_item'], v) for v in recent) / 2.
        pretrained_old_recent = (self.pretrained_relations.recent_scores([plan['old_item']], recent)[0]
                                 if self.use_source else None)
        source_scores = (self.pretrained_relations.recent_scores(plan['candidates'], recent)
                         if self.use_source else None)
        factors = []
        for j, candidate in enumerate(plan['candidates']):
            scores = [plan['replace_rel'][j],
                      sum(self.similarity(candidate, v) for v in recent) / 2.]
            if self.use_source:
                scores.append(source_scores[j])
            factors.append(scores)
        item.update(old_recent=old_recent, pretrained_old_recent=pretrained_old_recent,
                    factors=torch.tensor(factors, dtype=torch.float32),
                    relations=[old_recent] + ([pretrained_old_recent] if self.use_source else []))
        if not torch.isfinite(item['factors']).all():
            raise ValueError('Non-finite replacement factor scores')
        return item

    def policy_inputs(self, entries, target_embeddings):
        histories = [item['history'] for item in entries]
        relations = [item['relations'] for item in entries]
        embeddings, features, lengths, relations = super().policy_inputs(
            histories, relations, target_embeddings)
        marker = torch.zeros((*features.shape[:2], 1), device=self.device)
        for i, entry in enumerate(entries):
            marker[i, entry['plan']['position'], 0] = 1.
        return embeddings, torch.cat((features, marker), -1), lengths, relations

    def augment(self, batch, epoch, target_embeddings=None):
        if batch['is_augmented'].astype(int).ne(0).any():
            raise ValueError('Start factor decisions from original samples')
        self._log_probs, self._entropies, self._normalized_entropies = [], [], []
        stats = empty_stats()
        stats.update(action_counts=dict.fromkeys(self.action_names, 0), cropped=0,
                     replacement_fallbacks=0, crop_fallbacks=0, sample_decisions=[],
                     candidate_choices=0, trainable_decisions=0)
        rows = [batch.iloc[i] for i, row_id in enumerate(batch['_row_id'])
                if int(row_id) in self.eligible_ids]
        entries = [self.candidate_features(row, epoch) for row in rows]
        valid = [item for item in entries if item['plan'] is not None]
        stats['tail_samples'] = sum(int(v) in self.tail for v in batch['next'])
        stats['eligible_samples'] = stats['decisions'] = len(rows)
        weights = None
        if valid and self.policy is not None:
            if target_embeddings is None:
                raise ValueError('factor_agent requires current detached Target embeddings')
            weights = self.policy(*self.policy_inputs(valid, target_embeddings))
        elif valid and self.method == 'factor_equal':
            weights = torch.full((len(valid), len(self.factor_names)),
                                 1. / len(self.factor_names), device=self.device)
        weight_index = 0
        copies, recorded_weights = [], []
        for row, entry in zip(rows, entries):
            plan = entry['plan']
            record = dict(row_id=int(row['_row_id']), action='replace',
                          OldRecentRel=entry['old_recent'],
                          PretrainedOldRecentRel=entry['pretrained_old_recent'],
                          position=plan['position'] if plan is not None else None,
                          old_item=plan['old_item'] if plan is not None else None,
                          fallback=entry['reason'], candidates=[], factor_scores=[],
                          factor_weights=None, total_scores=None, candidate_probabilities=[],
                          selected_candidate=None, selected_candidate_index=None)
            if plan is None:
                duplicate = self.full_copy(row)
                stats['replacement_fallbacks'] += 1
                stats['no_legal'] += 1
                stats[entry['reason']] += 1
                stats['action_counts']['fallback_copy'] += 1
                record['action'] = 'fallback_copy'
            else:
                factors = entry['factors'].to(self.device)
                weight = weights[weight_index] if weights is not None else None
                weight_index += 1
                scores = factors @ weight if weight is not None else None
                logits = (scores / self.args.candidate_temperature if scores is not None
                          else torch.zeros(len(factors), device=self.device))
                distribution = Categorical(logits=logits)
                selected = int(torch.multinomial(distribution.probs, 1, generator=self.generator).item())
                candidate = plan['candidates'][selected]
                if self.policy is not None and len(factors) > 1:
                    self._log_probs.append(distribution.log_prob(
                        torch.tensor(selected, device=self.device)))
                    self._entropies.append(distribution.entropy())
                    self._normalized_entropies.append(distribution.entropy() / math.log(len(factors)))
                    stats['trainable_decisions'] += 1
                duplicate = self.chosen_copy(row, plan['position'], candidate)
                stats['candidate_choices'] += 1
                stats['action_counts']['replace'] += 1
                values = weight.detach().cpu().tolist() if weight is not None else None
                if values is not None:
                    recorded_weights.append(values)
                record.update(candidates=plan['candidates'], factor_scores=entry['factors'].tolist(),
                              factor_weights=values,
                              total_scores=scores.detach().cpu().tolist() if scores is not None else None,
                              candidate_probabilities=distribution.probs.detach().cpu().tolist(),
                              selected_candidate=candidate, selected_candidate_index=selected)
                record['factor_spans'] = (entry['factors'].max(0).values
                                          - entry['factors'].min(0).values).tolist()
                if self.use_source:
                    record['pretrained_recent_deltas'] = [float(v - entry['pretrained_old_recent'])
                                                          for v in entry['factors'][:, 2]]
            self.count_copy(row, duplicate, stats)
            copies.append(duplicate)
            stats['sample_decisions'].append(record)
        stats['factor_names'] = list(self.factor_names)
        stats['factor_weight_mean'] = ([sum(row[k] for row in recorded_weights) / len(recorded_weights)
                                       for k in range(len(self.factor_names))]
                                      if recorded_weights else None)
        stats['normalized_entropy'] = (float(torch.stack(self._normalized_entropies).mean().detach())
                                       if self._normalized_entropies else None)
        stats['copy_rate'] = stats['copies'] / stats['tail_samples'] if stats['tail_samples'] else None
        stats['copy_rate_within_pool'] = 1. if rows else None
        if stats['copies'] != stats['eligible_samples']:
            raise RuntimeError('Every factor-pool sample needs exactly one extra copy')
        augmented = (pd.concat([batch, pd.DataFrame(copies, columns=batch.columns)], ignore_index=True)
                     if copies else batch.copy().reset_index(drop=True))
        log_prob = torch.stack(self._log_probs).sum() if self._log_probs else None
        entropy = torch.stack(self._entropies).mean() if self._entropies else None
        return augmented, log_prob, entropy, stats
