"""CTHyper, implementing the relation forecasting path in method.tex."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from rgcn.layers import RelationTimeLayer, RoleHypergraph, kmeans
from rgcn.utils import Window
from src.decoder import PairDecoder
from src.hyperparameter_range import VARIANTS


def smoothness(relations: Tensor) -> Tensor:
    """Sum of historical adjacent Frobenius norms, normalized by |R|, excluding R_L."""
    differences = relations[1:-1] - relations[:-2]
    return torch.linalg.vector_norm(differences, dim=(1, 2)).sum() / relations.size(1)


def objective(logits, labels, penalty, weight):
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return bce.sum(dim=1).mean() + weight * penalty


class CTHyper(nn.Module):
    def __init__(self, n_entities, n_relations, category_map, *, length, k, dim=200,
                 layers=2, categories=4, iterations=8, dropout=0.2, variant="full"):
        super().__init__()
        if variant not in VARIANTS or min(n_entities, n_relations, length, k, layers,
                                          categories, iterations, dim) < 1 or dim < 2:
            raise ValueError("Invalid variant, dimension or number of layers / clusters")
        if variant == "no-categories":
            categories = 1
            category_map = torch.zeros(n_relations, dtype=torch.long)
        if category_map is not None:
            category_map = torch.as_tensor(category_map, dtype=torch.long)
            if category_map.shape != (n_relations,) or category_map.min() < 0 \
                    or category_map.max() >= categories:
                raise ValueError("Invalid relation-to-category mapping")
        self.register_buffer("category_map", category_map)
        self.length, self.categories, self.iterations = length, categories, iterations
        self.entities = nn.Parameter(torch.empty(n_entities, dim))
        self.relations = nn.Parameter(torch.empty(n_relations, dim))
        self.projections = nn.Parameter(torch.empty(length + 1, dim, dim))
        nn.init.xavier_uniform_(self.entities)
        nn.init.xavier_uniform_(self.relations)
        for projection in self.projections:
            nn.init.xavier_uniform_(projection)
        self.raw_beta = nn.Parameter(torch.tensor(-2.0)) if variant != "no-decay" else None
        self.layers = nn.ModuleList(RelationTimeLayer(dim) for _ in range(layers))
        self.hypergraph = None if variant == "no-hypergraph" else RoleHypergraph(
            dim, n_entities, categories, k, iterations, variant)
        self.decoder = PairDecoder(dim, dropout)
        self.variant = variant

    def evolved_relations(self):
        return self.relations + self.relations @ self.projections  # [L+1, |R|, d]

    def relation_categories(self):
        if self.category_map is not None:
            return self.category_map
        _, ids = kmeans(self.relations[None], self.categories, self.iterations)
        return ids[0]

    def decay(self, lag):
        if self.raw_beta is None:
            return torch.ones_like(lag, dtype=self.entities.dtype)
        beta = F.softplus(self.raw_beta) + 1e-8
        return torch.exp(-beta * lag)

    def encode(self, graph: Window):
        relations = self.evolved_relations()
        entities = self.entities
        if len(graph.nodes):
            x = entities[graph.nodes]
            alpha = self.decay(graph.lag)
            edge_rel = relations[graph.position, graph.rel]
            for layer in self.layers:
                x = layer(x, graph, edge_rel, alpha)
            if self.hypergraph is not None:
                x = self.hypergraph(x, graph, self.relation_categories(), alpha)
            entities = entities.index_copy(0, graph.nodes, x)
        return entities, relations

    def forward(self, graph: Window, pairs: Tensor):
        entities, relations = self.encode(graph)
        return self.decoder(entities, pairs, relations[-1]), relations

    def loss(self, graph, pairs, labels, weight):
        logits, relations = self(graph, pairs)
        penalty = smoothness(relations) if self.variant != "no-smoothness" else 0.0
        return objective(logits, labels, penalty, weight)

    @torch.no_grad()
    def predict(self, graph, pairs):
        """Independent probabilities for all original relation types. Call eval() first."""
        logits, _ = self(graph, pairs)
        return logits.sigmoid()
