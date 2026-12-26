"""Frozen item-pair relations from the Source-pretrained Target table.

All IDs belong to Target. Only Target embedding + shared linear weights from
the Source checkpoint are used. No centers, positions or Source histories.
"""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


REPRESENTATION_VERSION = 'pretrained_target_shared_item_recent_cosine_v2'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class PretrainedItemRelations(nn.Module):
    def __init__(self, normalized_items, metadata):
        super().__init__()
        items = normalized_items.detach().to(device='cpu', dtype=torch.float32).clone()
        if items.ndim != 2 or len(items) < 2 or not torch.isfinite(items).all():
            raise ValueError('Invalid pretrained Target item representations')
        norms = items[1:].norm(dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5):
            raise ValueError('Non-padding pretrained item vectors must have unit norm')
        self.register_buffer('normalized_items', items)
        self.metadata = dict(metadata)

    @classmethod
    @torch.no_grad()
    def from_weights(cls, weights, source_sha256=None):
        target = weights['target_embeddings.weight'].detach().cpu().float()
        shared = weights['shared_layer.weight'].detach().cpu().float()
        bias = weights['shared_layer.bias'].detach().cpu().float()
        if target.ndim != 2 or shared.ndim != 2 or target.shape[1] != shared.shape[1]:
            raise ValueError('Target embedding and shared projection dimensions differ')
        projected = F.linear(target, shared, bias)
        if not torch.isfinite(projected).all():
            raise ValueError('Non-finite Source-pretrained Target representations')
        if projected[1:].norm(dim=-1).le(1e-12).any():
            raise ValueError('Zero-norm Source-pretrained Target item representation')
        metadata = dict(representation_version=REPRESENTATION_VERSION,
                        source_sha256=source_sha256, target_items=len(target) - 1,
                        embedding_dim=int(target.shape[1]), shared_dim=int(shared.shape[0]),
                        encoding='shared_layer(target_embedding[item]), without position',
                        similarity='(1 + cosine) / 2', recent_count=2,
                        notes='Source-pretraining-informed Target relations; not Source-user matching')
        return cls(F.normalize(projected, dim=-1, eps=1e-12), metadata)

    @classmethod
    def load(cls, path, expected_source_sha256=None):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('format') != REPRESENTATION_VERSION:
            raise ValueError('Expected simplified pretrained item relations; old center caches are incompatible')
        metadata = payload['metadata']
        if metadata.get('representation_version') != REPRESENTATION_VERSION:
            raise ValueError('Pretrained item representation metadata differs')
        if expected_source_sha256 is not None and metadata.get('source_sha256') != expected_source_sha256:
            raise ValueError('Source checkpoint SHA256 differs from the saved item relations')
        return cls(payload['normalized_items'], metadata)

    def save(self, path):
        torch.save(dict(format=REPRESENTATION_VERSION, normalized_items=self.normalized_items,
                        metadata=self.metadata), path)

    def _ids(self, items):
        ids = torch.as_tensor(items, dtype=torch.long, device='cpu')
        if ids.ndim != 1 or (ids <= 0).any() or (ids >= len(self.normalized_items)).any():
            raise ValueError('Pretrained relations require valid non-padding Target item IDs')
        return ids

    @torch.no_grad()
    def pair_similarity(self, left, right):
        ids = self._ids([left, right])
        cosine = torch.dot(self.normalized_items[ids[0]], self.normalized_items[ids[1]])
        return float((cosine.clamp(-1., 1.) + 1.) / 2.)

    @torch.no_grad()
    def recent_scores(self, items, recent):
        """Mean of TWO mapped pairwise cosines, not cosine of an averaged vector."""
        ids, recent_ids = self._ids(items), self._ids(recent)
        if len(recent_ids) != 2:
            raise ValueError('Pretrained recent relation requires the two protected recent items')
        cosine = self.normalized_items[ids] @ self.normalized_items[recent_ids].T
        return ((cosine.clamp(-1., 1.) + 1.) / 2.).mean(-1).tolist()


def get_pretrained_relations(weights, args):
    return PretrainedItemRelations.from_weights(weights, getattr(args, 'source_sha256', None))
