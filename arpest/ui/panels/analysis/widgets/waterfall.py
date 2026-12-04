"""Waterfall plots and optional batch fitting for parallel 2D profiles."""

from __future__ import annotations

import copy
from typing import Optional

import numpy as np
from matplotlib import cm, colors
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .....operations.fit import (
    FitComponentConfig,
    FitResult,
    get_fit_function,
    perform_curve_fit,
)
from .....operations.profiles import ProfileSeries, extract_profile_series
from .....utils.colour_map import available_colour_maps
from .....visualization.analysis_canvas import CurveDisplayData
from ..history import ViewCaptureEntry
from .base import AnalysisModule, AnalysisModuleContext
from .fit_model_editor import FitModelEditor


class WaterfallModule(AnalysisModule):
    """Extract, offset, colour, and fit a series of profiles from a 2D view."""

    title = "Waterfall"
    wrap_in_scroll = False

    def __init__(self, context: AnalysisModuleContext, parent: Optional[QWidget] = None) -> None:
        super().__init__(context, parent)
        self.canvas = context.canvas
        self._view: ViewCaptureEntry | None = None
        self._series: ProfileSeries | None = None
        self._fit_results: list[FitResult | None] = []
        self._selected_profile: int | None = None
        self._single_color = "#1f77b4"
        self._syncing_ranges = False
        self._build_ui()
        context.register_view_selection_callback(self._on_view_selected)

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(6)

        actions = QGroupBox("Actions")
        actions_layout = QVBoxLayout(actions)
        actions_layout.setContentsMargins(8, 6, 8, 6)
        actions_layout.setSpacing(4)
        source_actions = QHBoxLayout()
        self.guides_btn = QPushButton("Show source and ranges")
        self.guides_btn.clicked.connect(self._show_source_and_guides)
        source_actions.addWidget(self.guides_btn)
        self.plot_btn = QPushButton("Plot waterfall")
        self.plot_btn.clicked.connect(self._plot_waterfall)
        source_actions.addWidget(self.plot_btn)
        source_actions.addStretch()
        actions_layout.addLayout(source_actions)

        batch_actions = QHBoxLayout()
        self.fit_all_btn = QPushButton("Fit all profiles")
        self.fit_all_btn.clicked.connect(self._fit_all)
        batch_actions.addWidget(self.fit_all_btn)
        self.peak_positions_btn = QPushButton("Show peak positions")
        self.peak_positions_btn.clicked.connect(self._show_peak_positions)
        self.peak_positions_btn.setEnabled(False)
        batch_actions.addWidget(self.peak_positions_btn)
        batch_actions.addStretch()
        actions_layout.addLayout(batch_actions)

        selected_actions = QHBoxLayout()
        self.refit_btn = QPushButton("Refit selected profile")
        self.refit_btn.clicked.connect(self._refit_selected)
        self.refit_btn.setEnabled(False)
        selected_actions.addWidget(self.refit_btn)
        self.update_plot_btn = QPushButton("Update plot")
        self.update_plot_btn.clicked.connect(self._update_selected_plot)
        self.update_plot_btn.setEnabled(False)
        selected_actions.addWidget(self.update_plot_btn)
        selected_actions.addStretch()
        actions_layout.addLayout(selected_actions)
        root_layout.addWidget(actions)
        self.actions_group = actions

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignTop)

        intro = QLabel(
            "Select a captured 2D view, extract parallel profiles, and display them with a configurable offset."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.source_label = QLabel("Select a captured 2D view in the capture history.")
        self.source_label.setWordWrap(True)
        layout.addWidget(self.source_label)

        profile_group = QGroupBox("Profiles")
        profile_layout = QVBoxLayout(profile_group)
        form = QFormLayout()
        self._configure_form_layout(form)
        self.profile_form = form
        self.direction_combo = QComboBox()
        self.direction_combo.addItem("Horizontal — plot X, step Y", "x")
        self.direction_combo.addItem("Vertical — plot Y, step X", "y")
        self.direction_combo.setMaximumWidth(280)
        self.direction_combo.currentIndexChanged.connect(self._direction_changed)
        form.addRow("Direction:", self.direction_combo)

        self.slice_min = self._spin()
        self.slice_max = self._spin()
        form.addRow("First slice:", self.slice_min)
        form.addRow("Last slice:", self.slice_max)
        self.slice_step = self._spin(minimum=1e-9)
        form.addRow("Slice step:", self.slice_step)
        self.integration = self._spin(minimum=0.0)
        form.addRow("Integration half-width:", self.integration)
        self.fit_min = self._spin()
        self.fit_max = self._spin()
        form.addRow("Fit minimum:", self.fit_min)
        form.addRow("Fit maximum:", self.fit_max)
        profile_layout.addLayout(form)
        for spin in (self.slice_min, self.slice_max, self.fit_min, self.fit_max):
            spin.valueChanged.connect(self._numeric_ranges_changed)
        layout.addWidget(profile_group)

        display_group = QGroupBox("Display")
        display_form = QFormLayout(display_group)
        self._configure_form_layout(display_form)
        self.display_form = display_form
        self.normalization_combo = QComboBox()
        self.normalization_combo.addItems(["Maximum", "Area", "None"])
        display_form.addRow("Normalize each profile:", self.normalization_combo)
        self.vertical_position_combo = QComboBox()
        self.vertical_position_combo.addItem("Cut position", "cut")
        self.vertical_position_combo.addItem("Uniform offset", "uniform")
        display_form.addRow("Vertical position:", self.vertical_position_combo)
        self.offset_spin = self._spin(minimum=-100.0, maximum=100.0, value=1.0)
        self.offset_spin.setSingleStep(0.1)
        self.offset_label = QLabel("Trace height (slice steps):")
        display_form.addRow(self.offset_label, self.offset_spin)
        self.vertical_position_combo.currentIndexChanged.connect(self._vertical_position_changed)
        self.order_combo = QComboBox()
        self.order_combo.addItems(["Ascending slices", "Descending slices"])
        display_form.addRow("Order:", self.order_combo)
        self.color_mode = QComboBox()
        self.color_mode.addItems(["Colormap", "Single color"])
        display_form.addRow("Colors:", self.color_mode)
        self.colormap_combo = QComboBox()
        self.colormap_combo.addItems(available_colour_maps())
        display_form.addRow("Colormap:", self.colormap_combo)
        color_row = QWidget()
        color_layout = QHBoxLayout(color_row)
        color_layout.setContentsMargins(0, 0, 0, 0)
        self.color_btn = QPushButton("Choose…")
        self.color_btn.clicked.connect(self._choose_color)
        color_layout.addWidget(self.color_btn)
        self.reverse_colors = QCheckBox("Reverse")
        color_layout.addWidget(self.reverse_colors)
        color_layout.addStretch()
        display_form.addRow("Color options:", color_row)
        self.line_width = self._spin(minimum=1.0, maximum=10.0, value=2.0, decimals=0)
        display_form.addRow("Line width:", self.line_width)
        self.opacity = self._spin(minimum=0.05, maximum=1.0, value=1.0)
        self.opacity.setSingleStep(0.05)
        display_form.addRow("Opacity:", self.opacity)
        self.show_labels = QCheckBox("Show one legend label per profile")
        display_form.addRow("Legend:", self.show_labels)
        self.fit_display = QComboBox()
        self.fit_display.addItems(["Data only", "Data + total fit", "Data + fit components"])
        display_form.addRow("Fit overlay:", self.fit_display)
        layout.addWidget(display_group)

        fit_group = QGroupBox("Optional profile fitting")
        fit_layout = QVBoxLayout(fit_group)
        self.model_editor = FitModelEditor()
        fit_layout.addWidget(self.model_editor)
        self.chain_fit_box = QCheckBox("Chain fits from previous result")
        self.chain_fit_box.setChecked(True)
        self.chain_fit_box.setToolTip(
            "Fit slices in ascending order and seed each fit from the preceding successful result."
        )
        fit_layout.addWidget(self.chain_fit_box)
        self.results_tree = QTreeWidget()
        self.results_tree.setColumnCount(3)
        self.results_tree.setHeaderLabels(["Profile", "Result / Parameter", "Value"])
        self.results_tree.setFixedHeight(180)
        self.results_tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        header = self.results_tree.header()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.Stretch)
            header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
            header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.results_tree.itemSelectionChanged.connect(self._result_selected)
        fit_layout.addWidget(self.results_tree)
        self.status_label = QLabel("No profile fits yet.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #555555;")
        fit_layout.addWidget(self.status_label)
        layout.addWidget(fit_group)
        layout.addStretch()
        scroll.setWidget(content)
        root_layout.addWidget(scroll, 1)
        self.settings_scroll = scroll
        self._set_controls_enabled(False)
        self.setMinimumWidth(0)

    @staticmethod
    def _configure_form_layout(form: QFormLayout) -> None:
        """Keep form rows usable in the narrow analysis sidebar."""
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

    @staticmethod
    def _spin(
        *, minimum: float = -1e9, maximum: float = 1e9, value: float = 0.0, decimals: int = 6
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setFixedWidth(115)
        return spin

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.direction_combo, self.slice_min, self.slice_max, self.slice_step,
            self.integration, self.fit_min, self.fit_max, self.guides_btn, self.plot_btn,
            self.fit_all_btn,
        ):
            widget.setEnabled(enabled)

    def _on_view_selected(self, entry: ViewCaptureEntry | None) -> None:
        if entry is None or not entry.dataset.is_2d:
            self._view = None
            self._series = None
            self._fit_results = []
            self._selected_profile = None
            self._set_controls_enabled(False)
            self.source_label.setText("Select a captured 2D view in the capture history.")
            self._refresh_results()
            return
        self._view = entry
        self._series = None
        self._fit_results = []
        self._selected_profile = None
        self._set_controls_enabled(True)
        self.source_label.setText(f"Using {entry.dataset_label} — {entry.view_label}")
        if self.colormap_combo.findText(entry.colormap) >= 0:
            self.colormap_combo.setCurrentText(entry.colormap)
        self._configure_ranges()
        self._refresh_results()
        self._show_source_and_guides()

    def _direction_changed(self) -> None:
        if self._view is not None:
            self._configure_ranges()
            self._series = None
            self._fit_results = []
            self._refresh_results()
            self._show_source_and_guides()

    def _vertical_position_changed(self) -> None:
        if self.vertical_position_combo.currentData() == "cut":
            self.offset_label.setText("Trace height (slice steps):")
        else:
            self.offset_label.setText("Offset:")

    def _configure_ranges(self) -> None:
        if self._view is None:
            return
        dataset = self._view.dataset
        profile_axis = self._profile_axis()
        profile = dataset.y_axis if profile_axis == "y" else dataset.x_axis
        slices = dataset.x_axis if profile_axis == "y" else dataset.y_axis
        pmin, pmax = sorted((float(np.nanmin(profile.values)), float(np.nanmax(profile.values))))
        smin, smax = sorted((float(np.nanmin(slices.values)), float(np.nanmax(slices.values))))
        self._syncing_ranges = True
        try:
            for spin in (self.fit_min, self.fit_max):
                spin.setRange(pmin, pmax)
            for spin in (self.slice_min, self.slice_max):
                spin.setRange(smin, smax)
            self.fit_min.setValue(pmin)
            self.fit_max.setValue(pmax)
            self.slice_min.setValue(smin)
            self.slice_max.setValue(smax)
            unique_slices = np.unique(np.asarray(slices.values, dtype=float))
            differences = np.abs(np.diff(unique_slices))
            differences = differences[differences > 0]
            native_step = float(np.nanmedian(differences)) if differences.size else 1.0
            self.slice_step.setValue(max(native_step, (smax - smin) / 20.0 if smax > smin else native_step))
            self.integration.setValue(0.0)
        finally:
            self._syncing_ranges = False

    def _profile_axis(self) -> str:
        return str(self.direction_combo.currentData() or "x")

    def _show_source_and_guides(self) -> None:
        if self._view is None:
            return
        self.canvas.display_dataset(
            self._view.dataset,
            colormap=self._view.colormap,
            integration_radius=self._view.integration_radius,
        )
        self.canvas.set_batch_fit_regions(
            self._profile_axis(), self._fit_range(), self._slice_range(), self._guides_changed
        )

    def _show_peak_positions(self) -> None:
        """Overlay fitted component centers on their corresponding 2D slices."""
        if self._view is None or self._series is None:
            return
        grouped: dict[str, dict[str, list[float]]] = {}
        for profile_index, result in enumerate(self._fit_results):
            if (
                result is None
                or not result.success
                or profile_index >= len(self._series.slice_values)
            ):
                continue
            slice_value = float(self._series.slice_values[profile_index])
            for component_index, component in enumerate(result.components):
                center = component.parameters.get("center")
                if center is None or not np.isfinite(center):
                    continue
                key = component.component_id or f"{component.function_id}:{component_index}"
                values = grouped.setdefault(key, {"centers": [], "slices": []})
                values["centers"].append(float(center))
                values["slices"].append(slice_value)
        if not grouped:
            QMessageBox.information(
                self,
                "No peak positions",
                "The current fits do not contain components with a fitted center parameter.",
            )
            return

        self._show_source_and_guides()
        palette = ("#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf")
        overlay = []
        for color_index, values in enumerate(grouped.values()):
            centers = np.asarray(values["centers"], dtype=float)
            slices = np.asarray(values["slices"], dtype=float)
            if self._series.profile_axis == "x":
                x_values, y_values = centers, slices
            else:
                x_values, y_values = slices, centers
            overlay.append(
                {
                    "x_values": x_values,
                    "y_values": y_values,
                    "color": palette[color_index % len(palette)],
                    "size": 7,
                    "symbol": "o",
                }
            )
        self.canvas.set_overlay_series(overlay)
        point_count = sum(len(values["centers"]) for values in grouped.values())
        self.status_label.setText(f"Showing {point_count} fitted peak positions on the 2D source.")

    def _numeric_ranges_changed(self) -> None:
        if not self._syncing_ranges:
            self.canvas.update_batch_fit_regions(self._fit_range(), self._slice_range())

    def _guides_changed(
        self, fit_range: tuple[float, float], slice_range: tuple[float, float]
    ) -> None:
        self._syncing_ranges = True
        try:
            self.fit_min.setValue(fit_range[0])
            self.fit_max.setValue(fit_range[1])
            self.slice_min.setValue(slice_range[0])
            self.slice_max.setValue(slice_range[1])
        finally:
            self._syncing_ranges = False

    def _fit_range(self) -> tuple[float, float]:
        return tuple(sorted((self.fit_min.value(), self.fit_max.value())))

    def _slice_range(self) -> tuple[float, float]:
        return tuple(sorted((self.slice_min.value(), self.slice_max.value())))

    def _extract_series(self) -> ProfileSeries | None:
        if self._view is None:
            QMessageBox.information(self, "No source", "Select a captured 2D view first.")
            return None
        try:
            series = extract_profile_series(
                self._view.dataset,
                profile_axis=self._profile_axis(),
                slice_range=self._slice_range(),
                slice_step=self.slice_step.value(),
                integration_half_width=self.integration.value(),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid profiles", str(exc))
            return None
        if not self._same_series(self._series, series):
            self._fit_results = []
            self._selected_profile = None
        self._series = series
        return series

    @staticmethod
    def _same_series(old: ProfileSeries | None, new: ProfileSeries) -> bool:
        return (
            old is not None
            and old.profile_axis == new.profile_axis
            and np.array_equal(old.profile_values, new.profile_values)
            and np.array_equal(old.slice_values, new.slice_values)
            and np.array_equal(old.curves, new.curves, equal_nan=True)
        )

    def _plot_waterfall(self) -> None:
        series = self._extract_series()
        if series is None:
            return
        curves = self._waterfall_curves(series)
        if not curves:
            QMessageBox.warning(
                self,
                "Empty display range",
                "The fit minimum/maximum contains no profile-axis data points.",
            )
            return
        self.canvas.clear_batch_fit_regions()
        self.canvas.display_curves(curves)
        self.status_label.setText(f"Displayed {len(series.slice_values)} profiles.")

    def _waterfall_curves(self, series: ProfileSeries) -> list[CurveDisplayData]:
        profile_mask = self._fit_range_mask(series.profile_values)
        if not np.any(profile_mask):
            return []
        profile_values = np.asarray(series.profile_values, dtype=float)[profile_mask]
        indices = list(range(len(series.slice_values)))
        if self.order_combo.currentIndex() == 1:
            indices.reverse()
        displayed_data = [np.asarray(series.curves[index], dtype=float)[profile_mask] for index in indices]
        normalized = [self._normalize(curve, profile_values) for curve in displayed_data]
        spans = [
            np.nanmax(curve) - np.nanmin(curve)
            for curve in normalized
            if np.any(np.isfinite(curve))
        ]
        profile_span = float(np.nanmedian(spans)) if spans else 1.0
        if not np.isfinite(profile_span) or profile_span == 0:
            profile_span = 1.0
        use_cut_positions = self.vertical_position_combo.currentData() == "cut"
        if use_cut_positions:
            slice_spacing = self._typical_slice_spacing(series.slice_values)
            amplitude_scale = self.offset_spin.value() * slice_spacing / profile_span
            uniform_offset = 0.0
            intensity_label = self._axis_label(series.slice_axis_name, series.slice_axis_unit)
        else:
            amplitude_scale = 1.0
            uniform_offset = self.offset_spin.value() * profile_span
            intensity_label = "Offset intensity"
        output: list[CurveDisplayData] = []
        count = max(1, len(indices) - 1)
        fit_mode = self.fit_display.currentIndex()
        for display_index, source_index in enumerate(indices):
            color = self._curve_color(display_index / count)
            shift = (
                float(series.slice_values[source_index])
                if use_cut_positions
                else display_index * uniform_offset
            )
            raw_curve = np.asarray(series.curves[source_index], dtype=float)[profile_mask]
            factor = self._normalization_factor(raw_curve, profile_values)
            data_curve = normalized[display_index]
            baseline = 0.0
            if use_cut_positions and np.any(np.isfinite(data_curve)):
                baseline = float(np.nanmin(data_curve))
            label = self._slice_label(series, source_index)
            output.append(
                CurveDisplayData(
                    profile_values,
                    (data_curve - baseline) * amplitude_scale + shift,
                    label,
                    self._axis_label(series.profile_axis_name, series.profile_axis_unit),
                    color,
                    intensity_label=intensity_label,
                    width=int(self.line_width.value()),
                    opacity=self.opacity.value(),
                    show_in_legend=self.show_labels.isChecked(),
                )
            )
            result = self._fit_results[source_index] if source_index < len(self._fit_results) else None
            if fit_mode > 0 and result is not None:
                result_mask = self._fit_range_mask(result.x)
                output.append(
                    CurveDisplayData(
                        result.x[result_mask],
                        (result.y_fit[result_mask] / factor - baseline) * amplitude_scale + shift,
                        f"{label} fit",
                        self._axis_label(series.profile_axis_name, series.profile_axis_unit),
                        color,
                        intensity_label=intensity_label,
                        style="dash", width=max(1, int(self.line_width.value())),
                        opacity=self.opacity.value(), show_in_legend=False,
                    )
                )
                if fit_mode == 2:
                    for component in result.components:
                        output.append(
                            CurveDisplayData(
                                result.x[result_mask],
                                component.contribution[result_mask] / factor * amplitude_scale + shift,
                                component.label,
                                self._axis_label(series.profile_axis_name, series.profile_axis_unit),
                                color,
                                intensity_label=intensity_label,
                                style="dot", width=1,
                                opacity=self.opacity.value(), show_in_legend=False,
                            )
                        )
        return output

    def _fit_range_mask(self, values: np.ndarray) -> np.ndarray:
        lower, upper = self._fit_range()
        values = np.asarray(values, dtype=float)
        return np.isfinite(values) & (values >= lower) & (values <= upper)

    @staticmethod
    def _typical_slice_spacing(slice_values: np.ndarray) -> float:
        unique_values = np.unique(np.asarray(slice_values, dtype=float))
        differences = np.abs(np.diff(unique_values))
        differences = differences[np.isfinite(differences) & (differences > 0)]
        if differences.size:
            return float(np.nanmedian(differences))
        return 1.0

    def _normalization_factor(self, curve: np.ndarray, x: np.ndarray) -> float:
        mode = self.normalization_combo.currentText()
        if mode == "Maximum":
            factor = float(np.nanmax(np.abs(curve)))
        elif mode == "Area":
            finite = np.isfinite(curve) & np.isfinite(x)
            factor = float(abs(np.trapz(np.abs(curve[finite]), x[finite]))) if np.count_nonzero(finite) > 1 else 1.0
        else:
            factor = 1.0
        return factor if np.isfinite(factor) and factor > 0 else 1.0

    def _normalize(self, curve: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.asarray(curve, dtype=float) / self._normalization_factor(curve, x)

    def _curve_color(self, fraction: float) -> str:
        if self.color_mode.currentText() == "Single color":
            return self._single_color
        if self.reverse_colors.isChecked():
            fraction = 1.0 - fraction
        try:
            colormap = cm.get_cmap(self.colormap_combo.currentText())
        except ValueError:
            colormap = cm.get_cmap("viridis")
        return colors.to_hex(colormap(fraction))

    def _choose_color(self) -> None:
        selected = QColorDialog.getColor(QColor(self._single_color), self, "Waterfall color")
        if selected.isValid():
            self._single_color = selected.name()
            self.color_btn.setStyleSheet(f"background-color: {self._single_color};")

    def _fit_all(self) -> None:
        series = self._extract_series()
        if series is None:
            return
        components = self.model_editor.component_configs()
        if not components:
            QMessageBox.information(self, "Components required", "Add at least one fit component.")
            return
        results: list[FitResult | None] = []
        working = copy.deepcopy(components)
        chain_fits = self.chain_fit_box.isChecked()
        for curve in series.curves:
            candidate = copy.deepcopy(working if chain_fits else components)
            try:
                result = perform_curve_fit(
                    series.profile_values, curve, candidate, fit_range=self._fit_range()
                )
            except ValueError:
                results.append(None)
                continue
            results.append(result)
            if chain_fits and result.success:
                working = self._configs_from_result(result)
        self._fit_results = results
        self._refresh_results()
        fitted = sum(result is not None and result.success for result in results)
        if self.fit_display.currentIndex() == 0:
            self.fit_display.setCurrentIndex(1)
        self._plot_waterfall()
        mode = "chained" if chain_fits else "independent"
        self.status_label.setText(
            f"Fitted {fitted} of {len(results)} profiles ({mode}). "
            "Select one to inspect or tune it."
        )

    def _refit_selected(self) -> None:
        if self._series is None or self._selected_profile is None:
            return
        components = self.model_editor.component_configs()
        if not components:
            QMessageBox.information(self, "Components required", "Add at least one fit component.")
            return
        index = self._selected_profile
        try:
            result = perform_curve_fit(
                self._series.profile_values,
                self._series.curves[index],
                components,
                fit_range=self._fit_range(),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid fit", str(exc))
            return
        while len(self._fit_results) < len(self._series.curves):
            self._fit_results.append(None)
        self._fit_results[index] = result
        self._refresh_results(select_index=index)
        self._show_profile_fit(index)
        self.status_label.setText(f"Refitted {self._slice_label(self._series, index)}.")

    def _update_selected_plot(self) -> None:
        """Preview current editor values without changing the stored fit result."""
        if self._series is None or self._selected_profile is None:
            return
        components = self.model_editor.component_configs()
        if not components:
            QMessageBox.information(self, "Components required", "Add at least one fit component.")
            return
        self._show_profile_fit(self._selected_profile, preview_components=components)
        self.status_label.setText(
            "Previewing the current parameter values. Use “Refit selected profile” to optimize and save them."
        )

    @staticmethod
    def _configs_from_result(result: FitResult):
        from .....operations.fit import FitComponentConfig, FitParameterConfig

        return [
            FitComponentConfig(
                function_id=component.function_id,
                label=component.label,
                component_id=component.component_id,
                parameters={
                    name: FitParameterConfig(
                        name=name,
                        value=float(metadata.get("value", component.parameters.get(name, 0.0))),
                        fixed=bool(metadata.get("fixed", False)),
                        lower=metadata.get("lower"),
                        upper=metadata.get("upper"),
                    )
                    for name, metadata in (component.metadata or {}).items()
                },
            )
            for component in result.components
        ]

    def _refresh_results(self, select_index: int | None = None) -> None:
        self.results_tree.blockSignals(True)
        self.results_tree.clear()
        selected_item = None
        if self._series is not None:
            for index, result in enumerate(self._fit_results):
                if result is None:
                    continue
                r2 = "n/a" if result.r_squared is None else f"{result.r_squared:.5g}"
                parent = QTreeWidgetItem([self._slice_label(self._series, index), "R²", r2])
                parent.setData(0, Qt.UserRole, index)
                for component in result.components:
                    component_item = QTreeWidgetItem(["", component.label, ""])
                    for name, value in component.parameters.items():
                        component_item.addChild(QTreeWidgetItem(["", name, f"{value:.6g}"]))
                    parent.addChild(component_item)
                self.results_tree.addTopLevelItem(parent)
                if index == select_index:
                    selected_item = parent
        self.results_tree.blockSignals(False)
        if selected_item is not None:
            self.results_tree.setCurrentItem(selected_item)
        has_selection = self._selected_profile is not None
        self.refit_btn.setEnabled(has_selection)
        self.update_plot_btn.setEnabled(has_selection)
        self.peak_positions_btn.setEnabled(self._has_peak_positions())

    def _has_peak_positions(self) -> bool:
        return any(
            result is not None
            and result.success
            and any(
                component.parameters.get("center") is not None
                and np.isfinite(component.parameters.get("center"))
                for component in result.components
            )
            for result in self._fit_results
        )

    def _result_selected(self) -> None:
        items = self.results_tree.selectedItems()
        if not items or self._series is None:
            self._selected_profile = None
            self.refit_btn.setEnabled(False)
            self.update_plot_btn.setEnabled(False)
            return
        item = items[0]
        while item.parent() is not None:
            item = item.parent()
        index = item.data(0, Qt.UserRole)
        if index is None or index >= len(self._fit_results):
            return
        self._selected_profile = int(index)
        result = self._fit_results[self._selected_profile]
        if result is not None:
            self.model_editor.set_from_result(result)
            self._show_profile_fit(self._selected_profile)
        self.refit_btn.setEnabled(True)
        self.update_plot_btn.setEnabled(True)

    def _show_profile_fit(
        self,
        index: int,
        *,
        preview_components: list[FitComponentConfig] | None = None,
    ) -> None:
        if self._series is None:
            return
        mask = self._fit_range_mask(self._series.profile_values)
        if not np.any(mask):
            return
        x_values = np.asarray(self._series.profile_values, dtype=float)[mask]
        y_values = np.asarray(self._series.curves[index], dtype=float)[mask]
        result = self._fit_results[index] if index < len(self._fit_results) else None
        axis_label = self._axis_label(self._series.profile_axis_name, self._series.profile_axis_unit)
        curves = [
            CurveDisplayData(
                x_values,
                y_values,
                self._slice_label(self._series, index),
                axis_label,
            )
        ]
        palette = ("#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2")
        if preview_components is not None:
            contributions = []
            labels = []
            for component in preview_components:
                spec = get_fit_function(component.function_id)
                values = {name: parameter.value for name, parameter in component.parameters.items()}
                contributions.append(spec.evaluate(x_values, values))
                labels.append(component.label or spec.label)
            total = np.sum(contributions, axis=0) if contributions else np.zeros_like(x_values)
            curves.append(
                CurveDisplayData(
                    x_values, total, "Current model preview", axis_label, "#ff7f0e", style="dash"
                )
            )
            for component_index, (label, contribution) in enumerate(zip(labels, contributions)):
                curves.append(
                    CurveDisplayData(
                        x_values,
                        contribution,
                        label,
                        axis_label,
                        palette[component_index % len(palette)],
                        style="dot",
                    )
                )
        elif result is not None:
            result_mask = self._fit_range_mask(result.x)
            curves.append(
                CurveDisplayData(
                    result.x[result_mask],
                    result.y_fit[result_mask],
                    "Total fit",
                    axis_label,
                    "#ff7f0e",
                    style="dash",
                )
            )
            for component_index, component in enumerate(result.components):
                curves.append(
                    CurveDisplayData(
                        result.x[result_mask],
                        component.contribution[result_mask],
                        component.label,
                        axis_label,
                        palette[component_index % len(palette)],
                        style="dot",
                    )
                )
        self.canvas.display_curves(curves)

    @staticmethod
    def _axis_label(name: str, unit: str) -> str:
        return f"{name} ({unit})" if unit else name

    @staticmethod
    def _slice_label(series: ProfileSeries, index: int) -> str:
        unit = f" {series.slice_axis_unit}" if series.slice_axis_unit else ""
        return f"{series.slice_axis_name} = {series.slice_values[index]:.6g}{unit}"
