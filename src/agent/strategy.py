"""One A1/A2/A3 decision and one extra copy per eligible original sample."""
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from rng_utils import isolated_rng
from .high_hpr_policy import AugmentationController, empty_stats
from .reward import RewardBaseline


ACTION_NAMES = ('A1_copy', 'A2_b3_replace', 'A3_recent_crop')
STRATEGY_METHODS = {'strategy_agent', 'random_strategy', 'recent_crop'}


class StrategyAgent(nn.Module):
    def __init__(self, embedding_dim, hidden=32):
        super().__init__()
        # Each token contains its item embedding, Popular bit and relative position.
        self.history_encoder = nn.GRU(embedding_dim + 2, hidden, batch_first=True)
        self.strategy_head = nn.Sequential(
            nn.Linear(hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, embeddings, token_features, lengths, relations):
        tokens = torch.cat((embeddings.detach(), token_features), dim=-1)
        packed = pack_padded_sequence(tokens, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, hidden = self.history_encoder(packed)
        return self.strategy_head(torch.cat((hidden[-1], relations), dim=-1))


class StrategyController(AugmentationController):
    """Reuse the pool, B3 validation, isolated RNG and REINFORCE update."""
    def __init__(self, train, popular, tail, candidates, args, similarities=None):
        super().__init__(train, popular, tail, candidates, args)
        if not self.eligible_ids:
            raise ValueError('High-HPR Tail-next pool is empty; check the pool definition')
        if not 1 <= args.recent_crop_count:
            raise ValueError('recent_crop_count must be positive')
        if similarities is not None:
            # State similarities include pairs with one co-occurrence. The B3
            # candidate table still enforces min_cooccurrence (normally two).
            self.similarities = {int(u): dict(pairs) for u, pairs in similarities.items()}
        if self.method == 'strategy_agent':
            with isolated_rng(self.policy_seed):
                self.policy = StrategyAgent(args.hidden_size, args.agent_hidden).to(self.device)
            self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=args.agent_lr)
            self.baseline = RewardBaseline(args.reward_baseline_window)

    def prepare_replacement(self, row, epoch):
        """Uniform random B3 proposal, fixed BEFORE the strategy decision."""
        history = [int(v) for v in row['seq'] if int(v) != 0]
        if len(history) <= self.args.preserve_recent:
            return None, 'too_short'
        positions = [t for t in range(len(history) - self.args.preserve_recent)
                     if history[t] in self.popular]
        if not positions:
            return None, 'no_older_popular'
        rng = self.edit_rng(epoch, int(row['_row_id']))
        position = rng.choice(positions)
        old = history[position]
        blocked = set(history) | {0, int(row['next'])}
        legal = [(int(v), float(sim)) for v, sim in self.candidates.get(old, [])
                 if int(v) not in blocked][:self.args.replacement_topk]
        if not legal:
            return None, 'no_candidate'
        candidate, similarity = rng.choice(legal)
        return dict(position=position, old_item=old, new_item=candidate,
                    similarity=similarity), None

    def relation_features(self, history, proposal):
        replace_rel = proposal['similarity'] if proposal is not None else 0.
        early_recent = (sum(self.similarity(history[0], v) for v in history[-2:]) / 2
                        if len(history) > self.args.preserve_recent else 0.)
        return [replace_rel, early_recent]

    def similarity(self, left, right):
        if int(left) == int(right) and int(left) != 0:
            return 1.
        return super().similarity(left, right)

    def policy_inputs(self, histories, relations, target_embeddings):
        lengths = torch.tensor([len(v) for v in histories], dtype=torch.long)
        if (lengths == 0).any():
            raise ValueError('A strategy state needs at least one non-padding history item')
        width = int(lengths.max())
        # Compact valid items to the left for packing; padding is never encoded.
        ids = torch.zeros((len(histories), width), dtype=torch.long, device=self.device)
        features = torch.zeros((len(histories), width, 2), device=self.device)
        for i, history in enumerate(histories):
            length = len(history)
            ids[i, :length] = torch.tensor(history, device=self.device)
            features[i, :length, 0] = torch.tensor(
                [float(v in self.popular) for v in history], device=self.device)
            features[i, :length, 1] = torch.arange(length, device=self.device) / max(1, length - 1)
        # The recommendation optimizer owns these embeddings. Policy gradients
        # update only the GRU and strategy head, including after a model update.
        with torch.no_grad():
            embeddings = target_embeddings(ids).detach()
        return (embeddings, features, lengths,
                torch.tensor(relations, dtype=torch.float32, device=self.device))

    def crop_copy(self, row):
        history = [int(v) for v in row['seq'] if int(v) != 0]
        if len(history) - self.args.recent_crop_count < self.args.preserve_recent:
            return self.full_copy(row), False
        history = history[self.args.recent_crop_count:]
        duplicate = self.full_copy(row)
        # Rebuild left padding and the effective length after deleting oldest items.
        duplicate['seq'] = [0] * (len(row['seq']) - len(history)) + history
        duplicate['len_seq'] = len(history)
        return duplicate, True

    @staticmethod
    def full_copy(row):
        duplicate = row.copy()
        duplicate['seq'] = list(row['seq'])
        duplicate['is_augmented'] = 1
        return duplicate

    def augment(self, batch, epoch, target_embeddings=None):
        if batch['is_augmented'].astype(int).ne(0).any():
            raise ValueError('Start every decision from original samples')
        self._log_probs, self._entropies, self._normalized_entropies = [], [], []
        stats = empty_stats()
        stats.update(action_counts=dict.fromkeys(ACTION_NAMES, 0), cropped=0,
                     replacement_fallbacks=0, crop_fallbacks=0, sample_decisions=[])
        positions = [i for i, row_id in enumerate(batch['_row_id'])
                     if int(row_id) in self.eligible_ids]
        stats['tail_samples'] = sum(int(y) in self.tail for y in batch['next'])
        stats['eligible_samples'] = stats['decisions'] = len(positions)
        rows = [batch.iloc[i] for i in positions]
        proposals = [self.prepare_replacement(row, epoch) for row in rows]
        histories = [[int(v) for v in row['seq'] if int(v) != 0] for row in rows]
        relations = [self.relation_features(history, plan)
                     for history, (plan, _) in zip(histories, proposals)]
        logits = None
        if rows and self.policy is not None:
            if target_embeddings is None:
                raise ValueError('strategy_agent requires current target embeddings')
            logits = self.policy(*self.policy_inputs(histories, relations, target_embeddings))
            stats['strategy_probability_mean'] = logits.softmax(-1).detach().mean(0).tolist()

        copies = []
        for i, (row, (proposal, reason)) in enumerate(zip(rows, proposals)):
            if self.method == 'recent_crop':
                action = 2
            else:
                action = self.draw(logits[i] if logits is not None
                                   else torch.zeros(3, device=self.device))
            name = ACTION_NAMES[action]
            stats['action_counts'][name] += 1
            fallback = None
            if action == 1 and proposal is not None:
                duplicate = self.chosen_copy(row, proposal['position'], proposal['new_item'])
                self.count_copy(row, duplicate, stats)
            elif action == 2:
                duplicate, cropped = self.crop_copy(row)
                if cropped:
                    stats['copies'] += 1
                    stats['cropped'] += 1
                    stats['selected_ids'].append(int(row['_row_id']))
                else:
                    self.count_copy(row, duplicate, stats)
                    stats['crop_fallbacks'] += 1
                    fallback = 'crop_would_remove_recent_items'
            else:
                duplicate = self.full_copy(row)
                self.count_copy(row, duplicate, stats)
                if action == 1:
                    stats['replacement_fallbacks'] += 1
                    stats['no_legal'] += 1
                    stats[reason] += 1
                    fallback = reason
            copies.append(duplicate)
            stats['sample_decisions'].append(dict(
                row_id=int(row['_row_id']), action=name, proposal=proposal,
                proposal_unavailable_reason=reason, ReplaceRel=relations[i][0],
                EarlyRecentRel=relations[i][1], fallback=fallback))

        stats['copy_rate'] = stats['copies'] / stats['tail_samples'] if stats['tail_samples'] else None
        stats['copy_rate_within_pool'] = 1. if rows else None
        stats['normalized_entropy'] = (float(torch.stack(self._normalized_entropies).mean().detach())
                                       if self._normalized_entropies else None)
        if stats['copies'] != stats['eligible_samples']:
            raise RuntimeError('Every eligible sample must produce exactly one copy')
        augmented = (pd.concat([batch, pd.DataFrame(copies, columns=batch.columns)], ignore_index=True)
                     if copies else batch.copy().reset_index(drop=True))
        log_prob = torch.stack(self._log_probs).sum() if self._log_probs else None
        entropy = torch.stack(self._entropies).mean() if self._entropies else None
        return augmented, log_prob, entropy, stats
