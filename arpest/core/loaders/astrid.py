"""ASTRID2 SGM4 HDF5 data loader.

The SGM4 acquisition software stores every analyser image as a point in a
flattened slow scan.  The first slow dimension varies fastest.  This loader
restores those dimensions and converts the result to ARpest's axis order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import h5py
import numpy as np
from numpy.typing import NDArray

from ...models import Axis, AxisType, Dataset, Measurement
from .base import BaseLoader


@dataclass
class _SlowAxis:
    """Description of one ASTRID slow-scan dimension."""

    name: str
    values: NDArray[np.floating]
    unit: str = ""


class AstridLoader(BaseLoader):
    """Load HDF5 files produced at the ASTRID2 SGM4 beamline."""

    _DATA_PATH = "Entry/Data/TransformedData"
    _SCAN_PATH = "Entry/Data/ScanDetails"
    _BEAMLINE = "ASTRID2 SGM4 (Aarhus)"

    @property
    def name(self) -> str:
        return self._BEAMLINE

    @property
    def extensions(self) -> list[str]:
        return [".h5"]

    def can_load(self, filepath: Union[str, Path]) -> bool:
        """Return whether *filepath* has the characteristic SGM4 layout."""
        filepath = Path(filepath)
        if filepath.suffix.lower() not in self.extensions:
            return False

        try:
            with h5py.File(filepath, "r") as infile:
                if self._DATA_PATH not in infile or self._SCAN_PATH not in infile:
                    return False
                facility = self._decode(infile.get("Entry/Facility"))
                return facility.upper().startswith("SGM")
        except (OSError, KeyError, TypeError, ValueError):
            return False

    def load(self, filepath: Union[str, Path]) -> Dataset:
        """Load an ASTRID2 deflector, spatial, photon-energy, or overview scan."""
        filepath = Path(filepath)
        if filepath.suffix.lower() not in self.extensions:
            raise ValueError(f"Unsupported ASTRID file type: {filepath.suffix}")

        try:
            infile = h5py.File(filepath, "r")
        except OSError as exc:
            raise ValueError(f"Could not open ASTRID HDF5 file: {filepath}") from exc

        with infile:
            facility = self._decode(infile.get("Entry/Facility"))
            if (
                self._DATA_PATH not in infile
                or self._SCAN_PATH not in infile
                or not facility.upper().startswith("SGM")
            ):
                raise ValueError(f"File does not contain ASTRID2 SGM4 data: {filepath}")

            slow_axes = self._read_slow_axes(infile)
            fast_axes = self._read_fast_axes(infile)
            raw = infile[self._DATA_PATH]
            slow_axes = self._reconcile_slow_axes(infile, raw, slow_axes)
            self._validate_shape(raw, slow_axes, fast_axes)

            data, remaining_axes, loop_repetitions = self._read_intensity(raw, slow_axes)
            data, energy_axis, angle_axis = self._order_fast_axes(
                data, fast_axes, len(remaining_axes)
            )

            # MEG is the monochromator photon-energy motor.  The recorded
            # readback is more accurate than its nominal set points.
            if len(remaining_axes) == 1 and self._is_photon_axis(remaining_axes[0].name):
                photon_values = self._collapsed_series(
                    infile, "Entry/Instrument/Monochromator/Photon Energy", slow_axes
                )
                if (
                    photon_values is not None
                    and photon_values.size == len(remaining_axes[0].values)
                ):
                    remaining_axes[0].values = photon_values.astype(float, copy=False)

            measurement = self._extract_measurement(
                infile,
                energy_axis,
                slow_axes,
                loop_repetitions=loop_repetitions,
                intensity_shape=data.shape,
            )
            dataset = self._create_dataset(
                data,
                remaining_axes,
                energy_axis,
                angle_axis,
                measurement,
                filepath.name,
            )
            dataset.validate()
            return dataset

    def _read_slow_axes(self, infile: h5py.File) -> list[_SlowAxis]:
        group = infile[self._SCAN_PATH]
        try:
            names = [self._decode(value) for value in np.asarray(group["SlowAxis_names"])]
            lengths = np.asarray(group["SlowAxis_length"], dtype=int).reshape(-1)
            starts = np.asarray(group["SlowAxis_start"], dtype=float).reshape(-1)
            steps = np.asarray(group["SlowAxis_step"], dtype=float).reshape(-1)
        except KeyError as exc:
            raise ValueError(f"Missing ASTRID slow-axis metadata: {exc}") from exc

        if not (len(names) == lengths.size == starts.size == steps.size):
            raise ValueError("Inconsistent ASTRID slow-axis metadata lengths")

        axes = []
        for index, (name, length, start, step) in enumerate(
            zip(names, lengths, starts, steps), start=1
        ):
            if length < 1:
                raise ValueError(f"Invalid length {length} for ASTRID scan axis {name!r}")
            unit = ""
            dimension_start = group.get(f"Dim{index}_start")
            if dimension_start is not None:
                unit = self._decode(dimension_start.attrs.get("units", ""))
            values = start + np.arange(int(length), dtype=float) * step
            axes.append(_SlowAxis(name=name, values=values, unit=unit))
        return axes

    def _reconcile_slow_axes(
        self,
        infile: h5py.File,
        raw: h5py.Dataset,
        slow_axes: list[_SlowAxis],
    ) -> list[_SlowAxis]:
        """Fit planned slow-axis metadata to the records actually acquired.

        SGM4 writes the requested axis lengths when a scan starts, but an
        interrupted scan can contain fewer images.  ``TruePositions`` records
        the points which were really acquired, so prefer it when it describes
        a complete rectangular grid.  The nominal-axis fallback covers older
        files without per-record positions.
        """
        if raw.ndim != 3:
            return slow_axes

        actual_records = raw.shape[0]
        planned_records = int(
            np.prod([len(axis.values) for axis in slow_axes], dtype=np.int64)
        )
        if actual_records == planned_records or actual_records < 1:
            return slow_axes

        # More records than the declared grid cannot be explained by a scan
        # that merely stopped early.
        if actual_records > planned_records:
            return slow_axes

        positions = infile.get(f"{self._SCAN_PATH}/TruePositions")
        if positions is not None:
            try:
                recorded = np.asarray(positions[()], dtype=float)
            except (TypeError, ValueError):
                recorded = np.empty((0, 0), dtype=float)
            reconciled = self._axes_from_positions(
                slow_axes, recorded, actual_records
            )
            if reconciled is not None:
                return reconciled

        # Older SGM4 files may not have TruePositions.  A stopped flattened
        # scan is still rectangular if all faster dimensions were completed.
        lengths = [len(axis.values) for axis in slow_axes]
        faster_product = 1
        candidate_lengths: Optional[list[int]] = None
        for index, length in enumerate(lengths):
            if actual_records % faster_product == 0:
                acquired = actual_records // faster_product
                if 1 <= acquired <= length:
                    candidate_lengths = lengths[:index] + [acquired]
                    candidate_lengths.extend([1] * (len(lengths) - index - 1))
            faster_product *= length

        if candidate_lengths is None:
            return slow_axes

        return [
            _SlowAxis(axis.name, axis.values[:length], axis.unit)
            for axis, length in zip(slow_axes, candidate_lengths)
        ]

    @staticmethod
    def _axes_from_positions(
        slow_axes: list[_SlowAxis],
        positions: NDArray[np.floating],
        record_count: int,
    ) -> Optional[list[_SlowAxis]]:
        """Return axes when per-record positions form a rectangular grid."""
        if len(slow_axes) == 1 and positions.ndim == 1:
            positions = positions.reshape(-1, 1)
        if positions.shape != (record_count, len(slow_axes)):
            return None
        if not np.all(np.isfinite(positions)):
            return None

        acquired_values: list[NDArray[np.floating]] = []
        for column in range(positions.shape[1]):
            _, first_indices = np.unique(positions[:, column], return_index=True)
            values = positions[np.sort(first_indices), column]
            acquired_values.append(values.astype(float, copy=False))

        acquired_records = int(
            np.prod([len(values) for values in acquired_values], dtype=np.int64)
        )
        if acquired_records != record_count:
            return None

        # The first slow axis varies fastest in TransformedData.
        stride = 1
        for column, values in enumerate(acquired_values):
            indices = (np.arange(record_count) // stride) % len(values)
            if not np.allclose(
                positions[:, column], values[indices], rtol=1e-9, atol=1e-9
            ):
                return None
            stride *= len(values)

        return [
            _SlowAxis(axis.name, values, axis.unit)
            for axis, values in zip(slow_axes, acquired_values)
        ]

    def _read_fast_axes(self, infile: h5py.File) -> list[_SlowAxis]:
        group = infile[self._SCAN_PATH]
        try:
            names = [self._decode(value) for value in np.asarray(group["FastAxis_names"])]
            lengths = np.asarray(group["FastAxis_length"], dtype=int).reshape(-1)
            starts = np.asarray(group["FastAxis_start"], dtype=float).reshape(-1)
            steps = np.asarray(group["FastAxis_step"], dtype=float).reshape(-1)
        except KeyError as exc:
            raise ValueError(f"Missing ASTRID analyser-axis metadata: {exc}") from exc

        if len(names) != 2 or not (len(names) == lengths.size == starts.size == steps.size):
            raise ValueError("ASTRID analyser data must contain exactly two fast axes")

        return [
            _SlowAxis(
                name=name,
                values=start + np.arange(int(length), dtype=float) * step,
            )
            for name, length, start, step in zip(names, lengths, starts, steps)
        ]

    @staticmethod
    def _validate_shape(
        raw: h5py.Dataset, slow_axes: list[_SlowAxis], fast_axes: list[_SlowAxis]
    ) -> None:
        if raw.ndim != 3:
            raise ValueError(
                f"Expected ASTRID TransformedData to be 3D, received shape {raw.shape}"
            )
        expected = (
            int(np.prod([len(axis.values) for axis in slow_axes], dtype=np.int64)),
            len(fast_axes[0].values),
            len(fast_axes[1].values),
        )
        if raw.shape != expected:
            raise ValueError(
                f"ASTRID data shape {raw.shape} does not match scan metadata {expected}"
            )

    def _read_intensity(
        self, raw: h5py.Dataset, slow_axes: list[_SlowAxis]
    ) -> tuple[NDArray[np.floating], list[_SlowAxis], int]:
        """Read as float32 and sum Loop acquisitions without retaining them."""
        loop_indices = [
            index for index, axis in enumerate(slow_axes) if self._is_loop_axis(axis.name)
        ]
        repetitions = int(
            np.prod([len(slow_axes[index].values) for index in loop_indices], dtype=np.int64)
        ) if loop_indices else 1

        # Loop is normally Dim1 at SGM4, making repetitions contiguous in
        # TransformedData.  Reduce one output image at a time to keep photon
        # scans with many repeats memory-efficient.
        leading_loops = 0
        for axis in slow_axes:
            if not self._is_loop_axis(axis.name):
                break
            leading_loops += 1

        if loop_indices and loop_indices == list(range(leading_loops)):
            remaining = slow_axes[leading_loops:]
            output_records = raw.shape[0] // repetitions
            flat = np.empty((output_records, raw.shape[1], raw.shape[2]), dtype=np.float32)
            for record in range(output_records):
                start = record * repetitions
                block = np.asarray(raw[start : start + repetitions], dtype=np.float32)
                flat[record] = np.sum(block, axis=0, dtype=np.float32)
            shape = tuple(reversed([len(axis.values) for axis in remaining])) + raw.shape[1:]
            return flat.reshape(shape), list(reversed(remaining)), repetitions

        flat = np.empty(raw.shape, dtype=np.float32)
        raw.read_direct(flat)
        current_axes = list(reversed(slow_axes))
        shape = tuple(len(axis.values) for axis in current_axes) + raw.shape[1:]
        data = flat.reshape(shape)

        # This fallback handles unusual files in which Loop is not the
        # fastest dimension.
        for axis_index in range(len(current_axes) - 1, -1, -1):
            if self._is_loop_axis(current_axes[axis_index].name):
                data = np.sum(data, axis=axis_index, dtype=np.float32)
                current_axes.pop(axis_index)
        return data, current_axes, repetitions

    @staticmethod
    def _order_fast_axes(
        data: NDArray[np.floating], fast_axes: list[_SlowAxis], slow_dimensions: int
    ) -> tuple[NDArray[np.floating], _SlowAxis, _SlowAxis]:
        names = [axis.name.lower() for axis in fast_axes]
        energy_index = next((i for i, name in enumerate(names) if "energy" in name), 0)
        angle_index = next(
            (i for i, name in enumerate(names) if "ordinate" in name or "angle" in name),
            1 if energy_index == 0 else 0,
        )
        if energy_index == angle_index:
            raise ValueError("Could not distinguish ASTRID kinetic-energy and angle axes")

        order = list(range(slow_dimensions)) + [
            slow_dimensions + energy_index,
            slow_dimensions + angle_index,
        ]
        if order != list(range(data.ndim)):
            data = np.transpose(data, order)
        return data, fast_axes[energy_index], fast_axes[angle_index]

    def _create_dataset(
        self,
        data: NDArray[np.floating],
        slow_axes: list[_SlowAxis],
        energy_axis: _SlowAxis,
        angle_axis: _SlowAxis,
        measurement: Measurement,
        filename: str,
    ) -> Dataset:
        energy = Axis(
            energy_axis.values, AxisType.ENERGY_KINETIC, "Kinetic Energy", "eV"
        )
        angle = Axis(angle_axis.values, AxisType.ANGLE, "Analyser angle", "°")

        if not slow_axes:
            # Source order is (energy, angle); Dataset order is (y, x).
            return Dataset(
                x_axis=energy,
                y_axis=angle,
                intensity=np.transpose(data, (1, 0)),
                measurement=measurement,
                filename=filename,
            )

        if len(slow_axes) == 1:
            scan = self._make_scan_axis(slow_axes[0])
            # (scan, energy, angle) -> (angle, scan, energy)
            return Dataset(
                x_axis=scan,
                y_axis=angle,
                z_axis=energy,
                intensity=np.transpose(data, (2, 0, 1)),
                measurement=measurement,
                filename=filename,
            )

        if len(slow_axes) == 2 and all(self._is_spatial_axis(axis.name) for axis in slow_axes):
            x_index = next(
                (i for i, axis in enumerate(slow_axes) if axis.name.lower().endswith("x")),
                1,
            )
            y_index = 1 - x_index
            x_axis = self._make_scan_axis(slow_axes[x_index])
            y_axis = self._make_scan_axis(slow_axes[y_index])
            # The two current slow dimensions may be in either order.
            intensity = np.transpose(data, (y_index, x_index, 2, 3))
            return Dataset(
                x_axis=x_axis,
                y_axis=y_axis,
                z_axis=energy,
                w_axis=angle,
                intensity=intensity,
                measurement=measurement,
                filename=filename,
            )

        names = ", ".join(axis.name for axis in slow_axes)
        raise ValueError(f"Unsupported ASTRID scan dimensions: {names}")

    def _make_scan_axis(self, axis: _SlowAxis) -> Axis:
        name = axis.name.strip()
        lower = name.lower()
        if self._is_photon_axis(name):
            return Axis(axis.values, AxisType.PHOTON_ENERGY, "Photon Energy", "eV")
        if lower in {"shiftx", "shifty"} or "deflector" in lower:
            direction = "X" if lower.endswith("x") else "Y" if lower.endswith("y") else ""
            return Axis(axis.values, AxisType.ANGLE, f"Deflector {direction}".strip(), "°")
        if self._is_spatial_axis(name):
            direction = name[-1].upper() if name[-1:].lower() in {"x", "y", "z"} else ""
            unit = axis.unit.replace("um", "µm") if axis.unit else "µm"
            prefix = name[:-1].strip()
            label = "Sample" if prefix.lower() == "fsam" else prefix
            return Axis(
                axis.values,
                AxisType.POSITION,
                f"{label} {direction} position".strip(),
                unit,
            )
        return Axis(axis.values, AxisType.GENERIC, name, axis.unit)

    def _extract_measurement(
        self,
        infile: h5py.File,
        energy_axis: _SlowAxis,
        slow_axes: list[_SlowAxis],
        *,
        loop_repetitions: int,
        intensity_shape: tuple[int, ...],
    ) -> Measurement:
        photon_values = self._series(infile, "Entry/Instrument/Monochromator/Photon Energy")
        sample_temperature = self._series(
            infile, "Entry/Instrument/Temperature/Sample Stage"
        )
        cold_head_temperature = self._series(
            infile, "Entry/Instrument/Temperature/Cold Head"
        )
        timestamp = self._series(infile, "Entry/Data/Timestamp", numeric=False)
        command = self._decode(infile.get("Entry/Data/Command"))
        scan_names = [axis.name for axis in slow_axes]

        def median(path: str) -> Optional[float]:
            values = self._series(infile, path)
            if values is None or values.size == 0:
                return None
            finite = values[np.isfinite(values)]
            return float(np.median(finite)) if finite.size else None

        custom = {
            "facility": self._decode(infile.get("Entry/Facility")),
            "scan_command": command,
            "scan_axes": scan_names,
            "acquisition_mode": self._acquisition_mode(command),
            "loop_repetitions": loop_repetitions,
            "loop_reduction": "sum" if loop_repetitions > 1 else "none",
            "source_intensity_shape": tuple(infile[self._DATA_PATH].shape),
            "loaded_intensity_shape": tuple(int(value) for value in intensity_shape),
            "source_intensity_dtype": str(infile[self._DATA_PATH].dtype),
            "loaded_intensity_dtype": "float32",
            "lens_mode": self._decode(infile.get("Entry/Instrument/Detector/Lens Mode")).strip(),
            "dwell_time": median("Entry/Instrument/Detector/Dwell Time"),
            "cold_head_temperature": self._finite_median(cold_head_temperature),
            "sample_stage_temperature": self._finite_median(sample_temperature),
        }

        if timestamp is not None and timestamp.size:
            custom["start_timestamp"] = self._decode(timestamp.reshape(-1)[0])
            custom["end_timestamp"] = self._decode(timestamp.reshape(-1)[-1])

        scanned = {name.lower() for name in scan_names}
        shift_axis = next(
            (axis for axis in slow_axes if axis.name.lower() in {"shiftx", "shifty"}), None
        )
        photon_energy = self._finite_median(photon_values)
        temperature = self._finite_median(sample_temperature)
        if temperature is None:
            temperature = self._finite_median(cold_head_temperature)

        return Measurement(
            photon_energy=photon_energy,
            temperature=temperature,
            beamline=self._BEAMLINE,
            time=custom.get("start_timestamp"),
            pass_energy=median("Entry/Instrument/Detector/Pass Energy"),
            slit_size=median("Entry/Instrument/Monochromator/Exit Slit"),
            mode=custom["acquisition_mode"],
            center_energy=float(np.mean([energy_axis.values[0], energy_axis.values[-1]])),
            deflector=float(np.median(shift_axis.values)) if shift_axis is not None else None,
            x=None if "fsamx" in scanned else median("Entry/Instrument/Positioner/FSamX"),
            y=None if "fsamy" in scanned else median("Entry/Instrument/Positioner/FSamY"),
            z=None if "fsamz" in scanned else median("Entry/Instrument/Positioner/FSamZ"),
            phi=self._normalise_angle(median("Entry/Instrument/Positioner/SamAzi")),
            theta=self._normalise_angle(median("Entry/Instrument/Positioner/SamPolar")),
            chi=self._normalise_angle(median("Entry/Instrument/Positioner/SamTilt")),
            custom=custom,
        )

    def _collapsed_series(
        self, infile: h5py.File, path: str, slow_axes: list[_SlowAxis]
    ) -> Optional[NDArray[np.floating]]:
        values = self._series(infile, path)
        expected = int(np.prod([len(axis.values) for axis in slow_axes], dtype=np.int64))
        if values is None or values.size != expected:
            return None

        current_axes = list(reversed(slow_axes))
        values = values.reshape(tuple(len(axis.values) for axis in current_axes))
        for axis_index in range(len(current_axes) - 1, -1, -1):
            if self._is_loop_axis(current_axes[axis_index].name):
                values = np.mean(values, axis=axis_index)
                current_axes.pop(axis_index)
        return np.asarray(values, dtype=float).reshape(-1)

    @staticmethod
    def _series(
        infile: h5py.File, path: str, *, numeric: bool = True
    ) -> Optional[NDArray]:
        dataset = infile.get(path)
        if dataset is None:
            return None
        try:
            return np.asarray(dataset[()], dtype=float if numeric else None).reshape(-1)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _finite_median(values: Optional[NDArray]) -> Optional[float]:
        if values is None or values.size == 0:
            return None
        numeric = np.asarray(values, dtype=float).reshape(-1)
        finite = numeric[np.isfinite(numeric)]
        return float(np.median(finite)) if finite.size else None

    @staticmethod
    def _normalise_angle(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        # SGM4 sample motors sometimes report millidegrees (e.g. 45064).
        return value / 1000.0 if abs(value) > 360.0 else value

    @staticmethod
    def _acquisition_mode(command: str) -> str:
        if re.search(r"\bSFAT\b", command, re.IGNORECASE):
            return "snapshot"
        if re.search(r"\bFAT\b", command, re.IGNORECASE):
            return "sweep"
        return "unknown"

    @staticmethod
    def _is_loop_axis(name: str) -> bool:
        return name.strip().lower() == "loop"

    @staticmethod
    def _is_photon_axis(name: str) -> bool:
        return name.strip().lower() in {"meg", "photon energy", "photon_energy", "hv"}

    @staticmethod
    def _is_spatial_axis(name: str) -> bool:
        lower = name.strip().lower()
        return lower[:-1] in {"fsam", "cap"} and lower[-1:] in {
            "x",
            "y",
            "z",
        }

    @staticmethod
    def _decode(value) -> str:
        """Decode a scalar HDF5 value, dataset, or attribute as text."""
        if value is None:
            return ""
        if isinstance(value, h5py.Dataset):
            value = value[()]
        if isinstance(value, np.ndarray) and value.ndim == 0:
            value = value.item()
        if isinstance(value, np.bytes_):
            value = bytes(value)
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)
