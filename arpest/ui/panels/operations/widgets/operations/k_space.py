"""UI widget for k-space conversion."""

from __future__ import annotations

from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ......models import AxisType, Dataset
from ......operations.k_space import (
    CrystalReciprocalContext,
    KSpaceConversionContext,
    KSpaceConversionMode,
    ReciprocalUnitMode,
    convert_dataset,
    determine_mode,
    reciprocal_direction_scale,
)
from ......utils.cursor.cursor_manager import CursorState
from .base import OperationWidget


class KSpaceOperationWidget(OperationWidget):
    title = "Convert to k-space"
    category = "KSpace"
    description = "Convert to k space, with cursor position assumed as Gamma."

    def _build_ui(self) -> None:
        layout = QVBoxLayout()
        layout.setSpacing(8)

        self.dataset_info_label = QLabel("No dataset selected.")
        self.dataset_info_label.setWordWrap(True)
        layout.addWidget(self.dataset_info_label)

        params_group = QGroupBox("Conversion Parameters")
        params_form = QFormLayout()

        self.photon_energy_spin = QDoubleSpinBox()
        self.photon_energy_spin.setRange(0.0, 5000.0)
        self.photon_energy_spin.setDecimals(3)
        self.photon_energy_spin.setSuffix(" eV")
        self.photon_energy_spin.setValue(0.0)
        params_form.addRow("Photon energy:", self.photon_energy_spin)

        self.work_function_spin = QDoubleSpinBox()
        self.work_function_spin.setRange(0.0, 10.0)
        self.work_function_spin.setDecimals(3)
        self.work_function_spin.setSuffix(" eV")
        self.work_function_spin.setValue(4.5)
        params_form.addRow("Work function:", self.work_function_spin)

        self.inner_potential_spin = QDoubleSpinBox()
        self.inner_potential_spin.setRange(0.0, 100.0)
        self.inner_potential_spin.setDecimals(3)
        self.inner_potential_spin.setSuffix(" eV")
        self.inner_potential_spin.setValue(12.0)
        params_form.addRow("Inner potential:", self.inner_potential_spin)

        self.angle_offset_x_spin = QDoubleSpinBox()
        self.angle_offset_x_spin.setRange(-90.0, 90.0)
        self.angle_offset_x_spin.setDecimals(3)
        self.angle_offset_x_spin.setSuffix(" deg")
        self.angle_offset_x_spin.setValue(0.0)
        params_form.addRow("Angle offset (X):", self.angle_offset_x_spin)

        self.angle_offset_y_spin = QDoubleSpinBox()
        self.angle_offset_y_spin.setRange(-90.0, 90.0)
        self.angle_offset_y_spin.setDecimals(3)
        self.angle_offset_y_spin.setSuffix(" deg")
        self.angle_offset_y_spin.setValue(0.0)
        params_form.addRow("Angle offset (Y):", self.angle_offset_y_spin)

        params_group.setLayout(params_form)
        layout.addWidget(params_group)

        crystal_group = QGroupBox("Crystal / reciprocal units")
        crystal_layout = QVBoxLayout(crystal_group)
        crystal_intro = QLabel(
            "Optionally express converted momentum axes using manually supplied lattice and "
            "sample-orientation information."
        )
        crystal_intro.setWordWrap(True)
        crystal_layout.addWidget(crystal_intro)
        unit_form = QFormLayout()
        self.reciprocal_unit_combo = QComboBox()
        self.reciprocal_unit_combo.addItem("Å⁻¹ (physical momentum)", ReciprocalUnitMode.ANGSTROM_INVERSE)
        self.reciprocal_unit_combo.addItem("r.l.u. (full 2π reciprocal vector)", ReciprocalUnitMode.RLU)
        self.reciprocal_unit_combo.addItem("π-normalized (half reciprocal vector)", ReciprocalUnitMode.PI_NORMALIZED)
        unit_form.addRow("Output units:", self.reciprocal_unit_combo)
        crystal_layout.addLayout(unit_form)

        crystal_form = QFormLayout()

        self.lattice_a_spin = self._lattice_spin()
        self.lattice_b_spin = self._lattice_spin()
        self.lattice_c_spin = self._lattice_spin()
        crystal_form.addRow("a:", self.lattice_a_spin)
        crystal_form.addRow("b:", self.lattice_b_spin)
        crystal_form.addRow("c:", self.lattice_c_spin)

        self.alpha_spin = self._cell_angle_spin()
        self.beta_spin = self._cell_angle_spin()
        self.gamma_spin = self._cell_angle_spin()
        crystal_form.addRow("α:", self.alpha_spin)
        crystal_form.addRow("β:", self.beta_spin)
        crystal_form.addRow("γ:", self.gamma_spin)

        self.surface_normal_edit = QLineEdit("0 0 1")
        self.surface_normal_edit.setPlaceholderText("h k l")
        crystal_form.addRow("Surface normal (h k l):", self.surface_normal_edit)
        self.slit_direction_edit = QLineEdit("1 0 0")
        self.slit_direction_edit.setPlaceholderText("h k l")
        self.slit_direction_edit.setToolTip("Reciprocal direction represented by the converted k_y axis.")
        crystal_form.addRow("Slit direction (h k l):", self.slit_direction_edit)
        self.scan_direction_edit = QLineEdit("0 1 0")
        self.scan_direction_edit.setPlaceholderText("h k l")
        self.scan_direction_edit.setToolTip("Reciprocal direction represented by the converted k_x axis.")
        crystal_form.addRow("Scan direction (h k l):", self.scan_direction_edit)

        self.crystal_details_widget = QWidget()
        self.crystal_details_widget.setLayout(crystal_form)
        crystal_layout.addWidget(self.crystal_details_widget)
        self.reciprocal_preview_label = QLabel("")
        self.reciprocal_preview_label.setWordWrap(True)
        self.reciprocal_preview_label.setStyleSheet("color: #555555;")
        crystal_layout.addWidget(self.reciprocal_preview_label)
        layout.addWidget(crystal_group)

        self.reciprocal_unit_combo.currentIndexChanged.connect(self._on_reciprocal_units_changed)
        for spin in (
            self.lattice_a_spin,
            self.lattice_b_spin,
            self.lattice_c_spin,
            self.alpha_spin,
            self.beta_spin,
            self.gamma_spin,
        ):
            spin.valueChanged.connect(self._update_reciprocal_preview)
        for edit in (
            self.surface_normal_edit,
            self.slit_direction_edit,
            self.scan_direction_edit,
        ):
            edit.textChanged.connect(self._update_reciprocal_preview)

        self.mode_hint_label = QLabel("Mode: waiting for dataset.")
        self.mode_hint_label.setWordWrap(True)
        layout.addWidget(self.mode_hint_label)

        button_row = QHBoxLayout()
        self.refresh_btn = QPushButton("Refresh from dataset")
        self.refresh_btn.clicked.connect(self._on_refresh_clicked)
        button_row.addWidget(self.refresh_btn)
        button_row.addStretch()
        self.convert_btn = QPushButton("Convert")
        self.convert_btn.clicked.connect(self._on_convert_clicked)
        button_row.addWidget(self.convert_btn)
        layout.addLayout(button_row)

        layout.addStretch()
        self.setLayout(layout)
        self._last_dataset_id: int | None = None
        self._current_mode: KSpaceConversionMode | None = None
        self._on_reciprocal_units_changed()
        self._init_from_current_dataset()

    @staticmethod
    def _lattice_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.001, 1000.0)
        spin.setDecimals(6)
        spin.setSuffix(" Å")
        spin.setValue(1.0)
        return spin

    @staticmethod
    def _cell_angle_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.001, 179.999)
        spin.setDecimals(4)
        spin.setSuffix("°")
        spin.setValue(90.0)
        return spin

    def _on_reciprocal_units_changed(self) -> None:
        enabled = self.reciprocal_unit_combo.currentData() is not ReciprocalUnitMode.ANGSTROM_INVERSE
        self.crystal_details_widget.setEnabled(enabled)
        self._update_reciprocal_preview()

    def _update_reciprocal_preview(self) -> None:
        mode = self.reciprocal_unit_combo.currentData()
        if mode is ReciprocalUnitMode.ANGSTROM_INVERSE:
            self.reciprocal_preview_label.setText("Axes remain in physical Å⁻¹ coordinates.")
            return
        try:
            crystal = self._build_crystal_context()
            if crystal is None:
                return
            multiplier = 1.0 if mode is ReciprocalUnitMode.RLU else 0.5
            slit = multiplier * reciprocal_direction_scale(crystal, crystal.slit_direction)
            scan = multiplier * reciprocal_direction_scale(crystal, crystal.scan_direction)
            normal = multiplier * reciprocal_direction_scale(crystal, crystal.surface_normal)
        except ValueError as exc:
            self.reciprocal_preview_label.setText(f"Invalid crystal information: {exc}")
            return
        self.reciprocal_preview_label.setText(
            "Axis denominators: "
            f"k_y ÷ {slit:.6g} Å⁻¹, "
            f"k_x ÷ {scan:.6g} Å⁻¹, "
            f"k_z ÷ {normal:.6g} Å⁻¹."
        )

    @staticmethod
    def _parse_direction(text: str, label: str) -> tuple[float, float, float]:
        values = text.replace(",", " ").split()
        if len(values) != 3:
            raise ValueError(f"{label} must contain exactly three indices (h k l).")
        try:
            direction = tuple(float(value) for value in values)
        except ValueError as exc:
            raise ValueError(f"{label} contains a non-numeric index.") from exc
        if all(abs(value) < 1e-12 for value in direction):
            raise ValueError(f"{label} cannot be 0 0 0.")
        return direction

    def _build_crystal_context(self) -> CrystalReciprocalContext | None:
        mode = self.reciprocal_unit_combo.currentData()
        if mode is ReciprocalUnitMode.ANGSTROM_INVERSE:
            return None
        return CrystalReciprocalContext(
            a=self.lattice_a_spin.value(),
            b=self.lattice_b_spin.value(),
            c=self.lattice_c_spin.value(),
            alpha=self.alpha_spin.value(),
            beta=self.beta_spin.value(),
            gamma=self.gamma_spin.value(),
            surface_normal=self._parse_direction(self.surface_normal_edit.text(), "Surface normal"),
            slit_direction=self._parse_direction(self.slit_direction_edit.text(), "Slit direction"),
            scan_direction=self._parse_direction(self.scan_direction_edit.text(), "Scan direction"),
            unit_mode=mode,
        )

    def _init_from_current_dataset(self) -> None:
        file_stack = self.get_file_stack()
        if file_stack is None:
            return
        dataset = file_stack.current_state
        self._update_dataset_summary(dataset, sync_parameters=True)

    def _on_refresh_clicked(self) -> None:
        file_stack = self.get_file_stack()
        if file_stack is None:
            self.dataset_info_label.setText("No dataset selected.")
            self.mode_hint_label.setText("Mode: unavailable.")
            return
        self._update_dataset_summary(file_stack.current_state, sync_parameters=True)

    def _on_convert_clicked(self) -> None:
        file_stack = self.get_file_stack()
        if file_stack is not None:
            self._update_dataset_summary(file_stack.current_state, sync_parameters=False)
        self._trigger_apply()

    def _apply_operation(self, dataset: Dataset) -> tuple[Dataset, str]:
        if dataset is None:
            raise ValueError("No dataset available for conversion.")

        if self._last_dataset_id != id(dataset):
            self._update_dataset_summary(dataset, sync_parameters=True)

        context = self._build_context(dataset)
        return convert_dataset(dataset, context)

    def _update_dataset_summary(self, dataset: Dataset, sync_parameters: bool) -> None:
        if dataset is None:
            self.dataset_info_label.setText("No dataset selected.")
            self.mode_hint_label.setText("Mode: unavailable.")
            self.convert_btn.setEnabled(False)
            self._last_dataset_id = None
            self._current_mode = None
            return

        try:
            mode = determine_mode(dataset)
        except ValueError:
            self.dataset_info_label.setText("Dataset dimensionality is not supported for k-space conversion.")
            self.mode_hint_label.setText("Mode: unavailable for this dataset.")
            self.convert_btn.setEnabled(False)
            self._current_mode = None
            self._last_dataset_id = id(dataset)
            return

        self.convert_btn.setEnabled(True)
        self._current_mode = mode

        axis_lines = [
            f"X-axis: {dataset.x_axis.name} ({dataset.x_axis.unit})",
            f"Y-axis: {dataset.y_axis.name} ({dataset.y_axis.unit})",
        ]
        if dataset.z_axis is not None:
            axis_lines.append(f"Z-axis: {dataset.z_axis.name} ({dataset.z_axis.unit})")
        if dataset.w_axis is not None:
            axis_lines.append(f"W-axis: {dataset.w_axis.name} ({dataset.w_axis.unit})")

        self.dataset_info_label.setText("\n".join(axis_lines))
        self.mode_hint_label.setText(f"Mode: {mode.describe()}")

        hv_default = self._default_photon_energy(dataset, mode)
        angle_x_default, angle_y_default = self._default_angle_offsets(dataset)

        if sync_parameters:
            if hv_default is not None:
                self.photon_energy_spin.setValue(hv_default)
            if dataset.measurement.work_function is not None:
                self.work_function_spin.setValue(dataset.measurement.work_function)
            if angle_x_default is not None:
                self.angle_offset_x_spin.setValue(angle_x_default)
            if angle_y_default is not None:
                self.angle_offset_y_spin.setValue(angle_y_default)
        self._last_dataset_id = id(dataset)

    def _build_context(self, dataset: Dataset) -> KSpaceConversionContext:
        if self._current_mode is None:
            raise ValueError("Dataset cannot be converted to k-space.")
        return KSpaceConversionContext(
            mode=self._current_mode,
            photon_energy=self.photon_energy_spin.value() or dataset.measurement.photon_energy,
            work_function=self.work_function_spin.value(),
            inner_potential=self.inner_potential_spin.value(),
            angle_offset_x=self.angle_offset_x_spin.value(),
            angle_offset_y=self.angle_offset_y_spin.value(),
            crystal=self._build_crystal_context(),
        )

    def _default_photon_energy(
        self, dataset: Dataset, mode: KSpaceConversionMode
    ) -> float | None:
        measurement_hv = dataset.measurement.photon_energy
        if mode is not KSpaceConversionMode.PHOTON_SCAN:
            return measurement_hv

        context_value = self._get_context_value("photon_energy_cursor")
        if context_value is not None:
            try:
                return float(context_value)
            except (TypeError, ValueError):
                pass

        if dataset.z_axis is not None and len(dataset.z_axis.values) > 0:
            mid = len(dataset.z_axis.values) // 2
            return float(dataset.z_axis.values[mid])

        return measurement_hv

    def _default_angle_offsets(self, dataset: Dataset) -> tuple[float | None, float | None]:
        cut_state: CursorState | None = self._get_context_value("cut_state")
        state = cut_state
        if state is None:
            return (None, None)

        x_default: float | None = None
        y_default: float | None = None

        if dataset.x_axis.axis_type is AxisType.ANGLE:
            x_default = float(state.x_value)
        if dataset.y_axis.axis_type is AxisType.ANGLE:
            y_default = float(state.y_value)

        return (x_default, y_default)
