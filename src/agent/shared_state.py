"""Item relations frozen at the end of Source pretraining."""
import torch
from torch import nn
from torch.nn import functional as F


class FrozenSharedSimilarity(nn.Module):
    """Cosine of shared projections of Target items, without position features.

    Target IDs must index the Target embedding table from the Source checkpoint.
    Both that table and the shared projection are snapshotted before Target
    training. The CPU lookup owns no trainable parameters and consumes no RNG.
    """

    def __init__(self, normalized_items):
        super().__init__()
        self.register_buffer('normalized_items', normalized_items.detach().clone())

    @classmethod
    def from_model(cls, model):
        return cls.from_weights(model.target_embeddings.weight,
                                model.shared_layer.weight, model.shared_layer.bias)

    @classmethod
    @torch.no_grad()
    def from_weights(cls, target_embeddings, shared_weight, shared_bias):
        embedding = target_embeddings.detach().to(device='cpu', dtype=torch.float32)
        weight = shared_weight.detach().to(device='cpu', dtype=torch.float32)
        bias = (shared_bias.detach().to(device='cpu', dtype=torch.float32)
                if shared_bias is not None else None)
        if embedding.ndim != 2 or weight.ndim != 2 or embedding.shape[1] != weight.shape[1]:
            raise ValueError('Target embedding and shared projection dimensions differ')
        projected = F.linear(embedding, weight, bias)
        if not torch.isfinite(projected).all():
            raise ValueError('Source checkpoint produced non-finite shared item representations')
        return cls(F.normalize(projected, dim=-1, eps=1e-12))

    @torch.no_grad()
    def similarity(self, old_item, new_item):
        old_item, new_item = int(old_item), int(new_item)
        if not (0 < old_item < len(self.normalized_items)
                and 0 < new_item < len(self.normalized_items)):
            raise ValueError('SharedReplaceRel requires valid, non-padding Target item IDs')
        return float(torch.dot(self.normalized_items[old_item],
                               self.normalized_items[new_item]).clamp(-1., 1.))

    def proposal_similarity(self, proposal):
        if proposal is None:
            return 0.
        return self.similarity(proposal['old_item'], proposal['new_item'])
