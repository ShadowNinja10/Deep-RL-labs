import torch
import torch.nn.functional as F
import random

def find_k_nearest(query, demonstration_embeddings, k=5):
    """
    Finds the indices and distances of the k nearest neighbors of query.

    Args:
        query (Tensor): shape (D,) — the query representation.
        demonstration_embeddings (Tensor): shape (N, D) — database of demonstration representations.
        k (int): number of nearest neighbors to consider.

    Returns:
        indices (Tensor): indices of the top-k neighbors (shape: (k,)).
        dists (Tensor): corresponding distances (shape: (k,)).
    """
    distances = torch.norm(demonstration_embeddings - query, dim=1)
    _, indices = torch.topk(-distances, k=k)  # use negative distances to get smallest ones
    dists = distances[indices]
    return indices, dists

def weighted_average_action(query, demonstration_embeddings, demonstration_actions, k=5):
    """
    Given a query representation, computes a weighted average action from the k nearest neighbors.
    Also randomly samples one of the k neighbors to inject multimodality.

    Args:
        query (Tensor): shape (D,) — the query representation.
        demonstration_embeddings (Tensor): shape (N, D)
        demonstration_actions (Tensor): shape (N, action_dim)
        k (int): number of neighbors to consider

    Returns:
        sampled_action (Tensor): randomly sampled action from the top k.
        weighted_avg_action (Tensor): weighted average of the top k actions.
    """
    indices, dists = find_k_nearest(query, demonstration_embeddings, k)
    weights = F.softmax(-dists, dim=0)
    weighted_avg_action = sum(weights[i] * demonstration_actions[indices[i]] for i in range(k))
    random_idx = random.choice(indices.tolist())
    sampled_action = demonstration_actions[random_idx]
    return sampled_action, weighted_avg_action
