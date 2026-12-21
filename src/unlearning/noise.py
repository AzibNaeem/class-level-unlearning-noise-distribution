"""Variance-matched noise families.

Every family is zero-mean with standard deviation matched to ``sigma``, expressed in
normalised input units so that a given sigma means the same thing on colour and
grayscale data. Only the *shape* of the distribution changes between families.

Two families cannot meet the target variance analytically and are rescaled empirically
after construction: ``student_t`` (clipping at +/-4 sigma removes tail mass and lowers
the variance) and ``structured_lowfreq`` (bilinear upsampling correlates neighbouring
pixels and shrinks the variance by an amount that depends on the resolution ratio).
Both rescalings are applied to tensors with >1e5 elements, so the realised standard
deviation matches the target to several decimal places.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import CLIP_SIGMAS, SPARSE_IMPULSE_P, STUDENT_T_DF

EXCESS_KURTOSIS = {
    "gaussian": 0.0,
    "uniform": -1.2,
    "rademacher": -2.0,
    "laplacian": 3.0,
    "student_t": 6.0,
    "structured_lowfreq": 0.0,
}


@dataclass(frozen=True)
class NoiseSpec:
    family: str
    sigma: float
    sparse_p: float = SPARSE_IMPULSE_P
    student_df: int = STUDENT_T_DF

    @property
    def label(self) -> str:
        if self.family == "sparse_impulse":
            return f"sparse_impulse(p={self.sparse_p})"
        if self.family == "student_t":
            return f"student_t(nu={self.student_df})"
        return self.family


def _rescale_to_sigma(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    tensor = tensor - tensor.mean()
    realised = tensor.std()
    if realised.item() == 0.0:
        return tensor
    return tensor * (sigma / realised)


def _student_t(shape, df, generator, device, dtype):
    normal = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    gamma_shape = torch.full(shape, df / 2.0, device=device, dtype=dtype)
    chi_square = torch._standard_gamma(gamma_shape, generator=generator) * 2.0
    return normal / torch.sqrt(chi_square / df)


def sample_noise(
    spec: NoiseSpec,
    shape: tuple[int, ...],
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw a noise tensor of ``shape`` from the requested family at the target sigma."""
    sigma = spec.sigma
    family = spec.family

    if family == "gaussian":
        noise = torch.randn(shape, generator=generator, device=device, dtype=dtype) * sigma

    elif family == "uniform":
        bound = math.sqrt(3.0) * sigma
        unit = torch.rand(shape, generator=generator, device=device, dtype=dtype)
        noise = unit * (2.0 * bound) - bound

    elif family == "rademacher":
        unit = torch.rand(shape, generator=generator, device=device, dtype=dtype)
        noise = torch.where(unit < 0.5, -sigma, sigma).to(dtype)

    elif family == "laplacian":
        scale = sigma / math.sqrt(2.0)
        unit = torch.rand(shape, generator=generator, device=device, dtype=dtype) - 0.5
        noise = -scale * torch.sign(unit) * torch.log1p(-2.0 * unit.abs().clamp(max=0.5 - 1e-7))

    elif family == "student_t":
        df = spec.student_df
        raw = _student_t(shape, df, generator, device, dtype)
        scaled = raw * sigma * math.sqrt((df - 2.0) / df)
        clipped = scaled.clamp(-CLIP_SIGMAS * sigma, CLIP_SIGMAS * sigma)
        noise = _rescale_to_sigma(clipped, sigma)

    elif family == "sparse_impulse":
        p = spec.sparse_p
        amplitude = sigma / math.sqrt(p)
        unit = torch.rand(shape, generator=generator, device=device, dtype=dtype)
        sign = torch.where(
            torch.rand(shape, generator=generator, device=device, dtype=dtype) < 0.5, -1.0, 1.0
        )
        noise = torch.where(unit < p, sign * amplitude, torch.zeros((), device=device, dtype=dtype))

    elif family == "structured_lowfreq":
        if len(shape) != 4:
            raise ValueError("structured_lowfreq requires a 4D (N, C, H, W) shape")
        n, c, h, w = shape
        low = torch.randn(
            (n, c, max(1, h // 4), max(1, w // 4)), generator=generator, device=device, dtype=dtype
        )
        upsampled = torch.nn.functional.interpolate(
            low, size=(h, w), mode="bilinear", align_corners=False
        )
        noise = _rescale_to_sigma(upsampled, sigma)

    else:
        raise ValueError(f"unknown noise family: {family}")

    return noise.contiguous()


def tensor_statistics(tensor: torch.Tensor) -> dict[str, float]:
    """Realised statistics of a drawn tensor, used to verify variance matching."""
    flat = tensor.detach().float().flatten()
    mean = flat.mean()
    std = flat.std()
    centred = flat - mean
    variance = centred.pow(2).mean()
    kurtosis = (centred.pow(4).mean() / variance.pow(2) - 3.0) if variance > 0 else torch.zeros(())
    skew = (centred.pow(3).mean() / variance.pow(1.5)) if variance > 0 else torch.zeros(())
    return {
        "mean": mean.item(),
        "std": std.item(),
        "excess_kurtosis": kurtosis.item(),
        "skewness": skew.item(),
        "abs_max": flat.abs().max().item(),
        "fraction_zero": (flat == 0).float().mean().item(),
    }


def radial_spectrum(tensor: torch.Tensor, bins: int = 16) -> list[float]:
    """Mean radial power spectrum, used to separate spatially correlated noise from white noise."""
    image = tensor.detach().float().mean(dim=1) if tensor.dim() == 4 else tensor.detach().float()
    spectrum = torch.fft.fftshift(torch.fft.fft2(image), dim=(-2, -1)).abs().pow(2).mean(dim=0)
    h, w = spectrum.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(h, device=spectrum.device) - h // 2,
        torch.arange(w, device=spectrum.device) - w // 2,
        indexing="ij",
    )
    radius = torch.sqrt(yy.float() ** 2 + xx.float() ** 2)
    max_radius = radius.max()
    profile = []
    for i in range(bins):
        lo = max_radius * i / bins
        hi = max_radius * (i + 1) / bins
        mask = (radius >= lo) & (radius < hi if i < bins - 1 else radius <= hi)
        profile.append(spectrum[mask].mean().item() if mask.any() else 0.0)
    return profile
