"""Directional profile extraction for 2D datasets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..models import Dataset


@dataclass
class ProfileSeries:
    """A set of parallel, optionally integrated profiles from a 2D image."""

    profile_axis: str
    profile_axis_name: str
    profile_axis_unit: str
    profile_values: NDArray[np.floating]
    slice_axis_name: str
    slice_axis_unit: str
    slice_values: NDArray[np.floating]
    curves: NDArray[np.floating]


def extract_profile_series(
    dataset: Dataset,
    *,
    profile_axis: str,
    slice_range: tuple[float, float],
    slice_step: float,
    integration_half_width: float = 0.0,
) -> ProfileSeries:
    """Extract horizontal (X) or vertical (Y) profiles from a 2D dataset."""
    if not dataset.is_2d:
        raise ValueError("Profile extraction requires a 2D dataset.")
    if slice_step <= 0:
        raise ValueError("Slice step must be greater than zero.")
    if integration_half_width < 0:
        raise ValueError("Integration half-width cannot be negative.")

    profile_axis = "y" if profile_axis == "y" else "x"
    if profile_axis == "y":
        profile = dataset.y_axis
        slices = dataset.x_axis
    else:
        profile = dataset.x_axis
        slices = dataset.y_axis

    profile_values = np.asarray(profile.values, dtype=float)
    slice_values = np.asarray(slices.values, dtype=float)
    intensity = np.asarray(dataset.intensity, dtype=float)
    if profile_values.size == 0 or slice_values.size == 0:
        raise ValueError("Dataset axes must not be empty.")

    lower, upper = sorted((float(slice_range[0]), float(slice_range[1])))
    targets = np.arange(lower, upper + 0.5 * slice_step, slice_step)
    indices: list[int] = []
    for target in targets:
        index = int(np.argmin(np.abs(slice_values - target)))
        if index not in indices:
            indices.append(index)
    if not indices:
        raise ValueError("The selected slice range produced no profiles.")

    selected_values: list[float] = []
    curves: list[NDArray[np.floating]] = []
    for index in indices:
        center = float(slice_values[index])
        if integration_half_width > 0:
            mask = (slice_values >= center - integration_half_width) & (
                slice_values <= center + integration_half_width
            )
            if not np.any(mask):
                continue
            curve = (
                np.nanmean(intensity[:, mask], axis=1)
                if profile_axis == "y"
                else np.nanmean(intensity[mask, :], axis=0)
            )
        else:
            curve = intensity[:, index] if profile_axis == "y" else intensity[index, :]
        selected_values.append(center)
        curves.append(np.asarray(curve, dtype=float))

    if not curves:
        raise ValueError("The selected integration settings produced no profiles.")

    return ProfileSeries(
        profile_axis=profile_axis,
        profile_axis_name=profile.name,
        profile_axis_unit=profile.unit,
        profile_values=profile_values,
        slice_axis_name=slices.name,
        slice_axis_unit=slices.unit,
        slice_values=np.asarray(selected_values, dtype=float),
        curves=np.vstack(curves),
    )
