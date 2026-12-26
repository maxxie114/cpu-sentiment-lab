"""Pure categorical bandit objectives. Rows are inputs; columns are sampled actions."""
from copy import deepcopy

import torch


def frozen_reference(policy):
    return deepcopy(policy).eval().requires_grad_(False)


def normalize_rewards(rewards, epsilon):
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    std = centered.square().mean(dim=-1, keepdim=True).sqrt()
    zero = std.eq(0)
    advantages = torch.where(zero, 0., centered / (std + epsilon))
    return advantages, zero.squeeze(-1)


def exact_kl(current_logp, reference_logp):
    return (current_logp.exp() * (current_logp - reference_logp.detach())).sum(-1).mean()


def clipped_surrogate(current, old, advantage, epsilon):
    ratio = (current - old.detach()).exp()
    advantage = advantage.detach()
    plain = ratio * advantage
    bounded = ratio.clamp(1. - epsilon, 1. + epsilon) * advantage
    loss = -torch.minimum(plain, bounded).mean()
    outside = ((ratio < 1. - epsilon) | (ratio > 1. + epsilon)).float().mean()
    active = (plain > bounded).float().mean()
    return loss, outside, active


@torch.no_grad()
def sample_actions(policy_logp, labels, group_size, epsilon, generator):
    logp = policy_logp.detach()
    actions = torch.multinomial(logp.exp(), group_size, replacement=True, generator=generator)
    rewards = actions.eq(labels[:, None]).to(logp.dtype)
    advantage, zero = normalize_rewards(rewards, epsilon)
    return actions, logp.gather(1, actions), advantage, rewards, zero
