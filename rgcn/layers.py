"""Relation-time-aware message passing and category-specific role hypergraphs."""
import torch
from torch import Tensor, nn

from rgcn.utils import Window


class RelationTimeLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Linear(dim, dim, bias=False)
        self.activation = nn.RReLU()

    def forward(self, x: Tensor, graph: Window, edge_rel: Tensor, alpha: Tensor) -> Tensor:
        # The manuscript leaves phi open. Compose all three arguments by subtraction.
        composed = x[graph.src] - edge_rel - x[graph.dst]
        messages = self.weight(composed) * alpha[:, None]
        summed = torch.zeros_like(x).index_add_(0, graph.dst, messages)
        degree = torch.bincount(graph.dst, minlength=len(x))[:, None]
        updated = self.activation(summed / degree.clamp_min(1))
        return torch.where(degree > 0, updated, x)


def role_profiles(graph: Window, categories: Tensor, alpha: Tensor,
                  n_categories: int, eps: float = 1e-8) -> Tensor:
    """[C,N,4] for all nodes in V_T, including those absent from a category."""
    n = len(graph.nodes)
    offset = categories[graph.rel] * n
    values = torch.stack((torch.ones_like(alpha), alpha), dim=1)

    def degrees(index):
        total = values.new_zeros(n_categories * n, 2)
        return total.index_add_(0, offset + index, values).view(n_categories, n, 2)

    out, incoming = degrees(graph.src), degrees(graph.dst)
    raw = torch.stack((out[..., 0], incoming[..., 0], out[..., 1], incoming[..., 1]), -1)
    lo, hi = raw.amin(dim=1, keepdim=True), raw.amax(dim=1, keepdim=True)
    return (raw - lo) / (hi - lo + eps)


@torch.no_grad()
def kmeans(points: Tensor, k: int, iterations: int) -> tuple[Tensor, Tensor]:
    """Batched Euclidean Lloyd updates on [C,N,D]. Hard assignments are detached."""
    c, n, d = points.shape
    if min(n, k, iterations) < 1:
        raise ValueError("K-means requires points, positive K and positive iteration count")
    # Farthest-first initialization avoids picking only zero-activity entities.
    batch = torch.arange(c, device=points.device)
    nearest = points.new_full((c, n), torch.inf)
    farthest = points.square().sum(-1).argmax(1)
    seeds = []
    for _ in range(k):
        center = points[batch, farthest]
        seeds.append(center)
        nearest = torch.minimum(nearest, (points - center[:, None]).square().sum(-1))
        farthest = nearest.argmax(1)
    centers = torch.stack(seeds, dim=1)

    def closest():
        # ||p||^2 cancels in argmin_j ||p - mu_j||^2.
        dist = centers.square().sum(-1)[:, None] - 2 * (points @ centers.transpose(1, 2))
        return dist.argmin(-1)

    for _ in range(iterations):
        labels = closest().unsqueeze(-1)
        sums = torch.zeros_like(centers).scatter_add_(1, labels.expand(-1, -1, d), points)
        sizes = points.new_zeros(c, k, 1).scatter_add_(1, labels, points.new_ones(c, n, 1))
        centers = torch.where(sizes > 0, sums / sizes.clamp_min(1), centers)
    return centers, closest()


def soft_incidence(profiles: Tensor, centers: Tensor, eps: float = 1e-8) -> Tensor:
    """Cosine with a floor on the product of norms. Zero profiles give uniform H."""
    dot = profiles @ centers.transpose(1, 2)
    denom = profiles.norm(dim=-1, keepdim=True) * centers.norm(dim=-1)[:, None]
    return (dot / denom.clamp_min(eps)).softmax(dim=-1)


class DenseMessages(nn.Module):
    """One f and one W for an ordered (receiver, sender) category pair."""
    def __init__(self, dim: int):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.value = nn.Linear(dim, dim, bias=False)

    def forward(self, receiver: Tensor, sender: Tensor) -> Tensor:
        left = receiver[:, None].expand(-1, len(sender), -1)
        right = sender[None].expand(len(receiver), -1, -1)
        weights = self.attention(torch.cat((left, right), -1)).squeeze(-1).sigmoid()
        return weights @ self.value(sender)


class RoleHypergraph(nn.Module):
    def __init__(self, dim: int, n_entities: int, categories: int, k: int,
                 iterations: int, variant: str):
        super().__init__()
        self.c, self.k, self.iterations = categories, k, iterations
        self.variant = variant
        if variant == "random-incidence":
            h = torch.rand(categories, n_entities, k)
            self.register_buffer("fixed_h", h / h.sum(-1, keepdim=True))
        if variant == "single-stage":
            self.dense = DenseMessages(dim)
        else:
            self.intra = nn.ModuleList(DenseMessages(dim) for _ in range(categories))
            self.inter = nn.ModuleDict({
                f"{i}_{j}": DenseMessages(dim)
                for i in range(categories) for j in range(categories) if i != j
            })
        if variant != "equal-weights":
            self.gates = nn.ModuleList(nn.Linear(2 * dim, 1) for _ in range(categories))

    def incidence(self, x, graph, categories, alpha):
        if self.variant == "random-incidence":
            return self.fixed_h[:, graph.nodes]
        if self.variant == "embedding-profiles":
            points = x.unsqueeze(0).expand(self.c, -1, -1)
        else:
            points = role_profiles(graph, categories, alpha, self.c)
        centers, _ = kmeans(points, self.k, self.iterations)
        return soft_incidence(points, centers)

    def propagate(self, z: Tensor) -> Tensor:
        if self.variant == "single-stage":
            flat = z.flatten(0, 1)
            return z + self.dense(flat, flat).view_as(z)
        intra = [layer(z[i], z[i]) for i, layer in enumerate(self.intra)]
        updated = []
        for i in range(self.c):
            # Both arguments of inter-category attention are pure intra outputs.
            state = z[i] + intra[i]
            for j in range(self.c):
                if i != j:
                    state = state + self.inter[f"{i}_{j}"](intra[i], intra[j])
            updated.append(state)
        return torch.stack(updated)

    def forward(self, x: Tensor, graph: Window, categories: Tensor, alpha: Tensor) -> Tensor:
        h = self.incidence(x, graph, categories, alpha)
        z = h.transpose(1, 2) @ x  # sum, without dividing by hyperedge mass
        context = h @ self.propagate(z)
        if self.variant == "equal-weights":
            return x + context.mean(0)
        gates = torch.stack([gate(torch.cat((x, context[i]), -1)).sigmoid()
                             for i, gate in enumerate(self.gates)])
        return x + (gates * context).sum(0)
