"""Readout changes used by both training phases and inference."""

import math

import torch
from torch import nn

from numerics import gaussian_logp, symmetric_kl


class ProbabilityHead(nn.Module):
    """Keep the Gaussian head's feature MLP and replace its two outputs."""

    def __init__(self, gaussian_head):
        super().__init__()
        self.net = gaussian_head.net
        self.classifier = nn.Linear(gaussian_head.mu_head.in_features, 5)

    def forward(self, embedding):
        return torch.log_softmax(self.classifier(self.net(embedding)).double(), dim=1)


def apply_arm(model, arm):
    if arm not in ('Full', 'A', 'B', 'C'):
        raise ValueError(f'Invalid M2 arm: {arm}')
    model.m2_arm = arm
    base = model.inner.base
    if arm == 'B':
        # Full's shared initial tensors are constructed first. Give the two
        # replacement layers their own stream without advancing Full's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(model.seed + 510000)
            base.local_head = ProbabilityHead(base.local_head)
            base.global_head = ProbabilityHead(base.global_head)
        base.fusion = nn.Identity()
    if arm == 'C':
        base.fusion.beta = 0.0
    return model


def readout(model, zl, zg, s3, s4):
    base = model.inner.base
    output = {
        'aux_cumulative_stage3': model.inner.axis_stage3.cumulative(s3),
        'aux_cumulative_stage4': model.inner.axis_stage4.cumulative(s4),
        'contrastive_stage3': s3,
        'contrastive_stage4': s4,
    }
    if getattr(model, 'm2_arm', None) == 'B':
        local = base.local_head(zl)
        global_ = base.global_head(zg)
        output.update(logp=torch.logaddexp(local, global_) - math.log(2),
                      local_logp=local, global_logp=global_)
        return output

    lm, ls = base.local_head(zl)
    gm, gs = base.global_head(zg)
    fusion = base.fusion(local_mu=lm, local_sigma=ls, global_mu=gm, global_sigma=gs)
    stable = gaussian_logp(fusion.mean, fusion.std)
    output.update(logp=stable, mu=fusion.mean, sigma=fusion.std, v=fusion.variance,
                  muL=lm, muG=gm, vL=ls.float().square(), vG=gs.float().square(),
                  wL=fusion.local_weight, wG=fusion.global_weight,
                  within=fusion.within_variance, d_raw=fusion.disagreement_variance,
                  d_used=base.fusion.beta * fusion.disagreement_variance)
    if model.parent_new:
        raw = base._probs(fusion.mean, fusion.std)
        output.update(logp=raw.double().log(), historical_grade_probs=raw, stable_logp=stable)
    return output


def probability_objective(a, b, grade, sources, p4):
    # Use P4's exact ordinal BCE and cross-source terms. The five-class
    # averaged log probabilities are the only consumers for NLL and view KL.
    p4_inputs = {**a, 'grade_probs': a['logp'].exp()}
    _, raw, exposure = p4.p4_loss('C2', p4_inputs, grade, sources, None)
    nll = -a['logp'].gather(1, grade[:, None]).mean()
    kl = symmetric_kl(a['logp'], b['logp'])
    aux = .2 * raw['ord'].double() + .1 * raw['style'].double() + .2 * kl
    return nll, aux, {'main': nll, 'ord': raw['ord'], 'style': raw['style'],
                      'sym_kl': kl}, exposure
