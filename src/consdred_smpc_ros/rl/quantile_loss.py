import torch


def quantile_huber_loss(pred_quantiles: torch.Tensor,
                        target_quantiles: torch.Tensor,
                        taus: torch.Tensor,
                        kappa: float = 1.0) -> torch.Tensor:
    """Quantile Huber loss (QR) for distributional RL.

    pred_quantiles:   [B, N]
    target_quantiles: [B, N]
    taus:             [N] quantile fractions in (0,1)
    """
    td = target_quantiles.unsqueeze(1) - pred_quantiles.unsqueeze(2)  # [B, N, N]
    abs_td = td.abs()
    huber = torch.where(abs_td <= kappa, 0.5 * td.pow(2), kappa * (abs_td - 0.5 * kappa))
    taus = taus.view(1, -1, 1)
    weight = (taus - (td.detach() < 0).float()).abs()
    return (weight * huber).mean()
