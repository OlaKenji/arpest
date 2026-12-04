"""Interactive fitting of captured one-dimensional curves."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Iterable, Optional
from uuid import uuid4

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .....operations.fit import FitResult, perform_curve_fit
from .....visualization.analysis_canvas import CurveDisplayData
from ..history import CurveCaptureEntry
from .base import AnalysisModule, AnalysisModuleContext
from .fit_model_editor import FitModelEditor


@dataclass
class _FitHistoryEntry:
    id: str
    label: str
    result: FitResult
    capture_id: str
    fit_range: tuple[float, float]


class FittingModule(AnalysisModule):
    """Fit one selected captured EDC, MDC, or other 1D curve."""

    title = "Fitting"
    wrap_in_scroll = True
    _component_colors = (
        "#d62728", "#2ca02c", "#9467bd", "#8c564b",
        "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    )

    def __init__(self, context: AnalysisModuleContext, parent: Optional[QWidget] = None) -> None:
        super().__init__(context, parent)
        self.canvas = context.canvas
        self._active_curve: CurveCaptureEntry | None = None
        self._fit_histories: dict[str, list[_FitHistoryEntry]] = {}
        self._selected_result_ids: dict[str, str | None] = {}
        self._result_counter = 1
        self._build_ui()
        context.register_curve_selection_callback(self._on_external_curve_selected)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignTop)

        intro = QLabel("Select a captured 1D curve in the capture history, then build a model and fit it.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        controls = QGroupBox("Fit controls")
        controls_layout = QVBoxLayout(controls)
        row = QHBoxLayout()
        row.addWidget(QLabel("Fit range:"))
        self.region_min_spin = self._range_spin()
        self.region_max_spin = self._range_spin()
        row.addWidget(self.region_min_spin)
        row.addWidget(QLabel("to"))
        row.addWidget(self.region_max_spin)
        row.addStretch()
        controls_layout.addLayout(row)
        action_row = QHBoxLayout()
        self.fit_btn = QPushButton("Fit curve")
        self.fit_btn.clicked.connect(self._run_fit)
        action_row.addWidget(self.fit_btn)
        action_row.addStretch()
        controls_layout.addLayout(action_row)
        layout.addWidget(controls)

        model_group = QGroupBox("Fit model components")
        model_layout = QVBoxLayout(model_group)
        self.model_editor = FitModelEditor()
        model_layout.addWidget(self.model_editor)
        layout.addWidget(model_group)

        results_group = QGroupBox("Fit results")
        results_layout = QVBoxLayout(results_group)
        self.results_tree = QTreeWidget()
        self.results_tree.setColumnCount(5)
        self.results_tree.setHeaderLabels(
            ["Result / Component", "Parameter", "Value", "Error", "Actions"]
        )
        self.results_tree.setFixedHeight(150)
        self.results_tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.results_tree.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.results_tree.itemSelectionChanged.connect(self._on_results_selection_changed)
        results_layout.addWidget(self.results_tree)
        self.status_label = QLabel("Select a captured curve.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #555555;")
        results_layout.addWidget(self.status_label)
        layout.addWidget(results_group)
        layout.addStretch()

    @staticmethod
    def _range_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(6)
        spin.setRange(-1e9, 1e9)
        spin.setEnabled(False)
        spin.setFixedWidth(105)
        return spin

    def _on_external_curve_selected(self, entry: CurveCaptureEntry | None) -> None:
        self._active_curve = entry
        enabled = entry is not None and np.asarray(entry.axis_values).size > 0
        self.region_min_spin.setEnabled(enabled)
        self.region_max_spin.setEnabled(enabled)
        if enabled and entry is not None:
            lower = float(np.nanmin(entry.axis_values))
            upper = float(np.nanmax(entry.axis_values))
            self.region_min_spin.setRange(lower, upper)
            self.region_max_spin.setRange(lower, upper)
            self.region_min_spin.setValue(lower)
            self.region_max_spin.setValue(upper)
        self._refresh_results_view()

    def _run_fit(self) -> None:
        if self._active_curve is None:
            QMessageBox.information(self, "No curve", "Select a captured 1D curve first.")
            return
        components = self.model_editor.component_configs()
        if not components:
            QMessageBox.information(self, "Components required", "Add at least one fit component.")
            return
        fit_range = (self.region_min_spin.value(), self.region_max_spin.value())
        try:
            result = perform_curve_fit(
                self._active_curve.axis_values,
                self._active_curve.intensity,
                components,
                fit_range=fit_range,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid fit", str(exc))
            return
        self._store_fit_result(result, fit_range)

    def _store_fit_result(self, result: FitResult, fit_range: tuple[float, float]) -> None:
        if self._active_curve is None:
            return
        description = ", ".join(component.label for component in result.components if component.label)
        label = f"Model #{self._result_counter}" + (f" ({description})" if description else "")
        entry = _FitHistoryEntry(
            id=str(uuid4()),
            label=label,
            result=result,
            capture_id=self._active_curve.id,
            fit_range=fit_range,
        )
        self._fit_histories.setdefault(entry.capture_id, []).insert(0, entry)
        self._selected_result_ids[entry.capture_id] = entry.id
        self._result_counter += 1
        self._refresh_results_view()
        self._activate_entry(entry)

    def _refresh_results_view(self) -> None:
        capture_id = self._active_curve.id if self._active_curve else None
        self.results_tree.blockSignals(True)
        self.results_tree.clear()
        items: dict[str, QTreeWidgetItem] = {}
        for entry in self._fit_histories.get(capture_id or "", []):
            r2 = "n/a" if entry.result.r_squared is None else f"{entry.result.r_squared:.4f}"
            parent = QTreeWidgetItem([entry.label, "R²", r2, "", ""])
            parent.setData(0, Qt.UserRole, entry.id)
            for component in entry.result.components:
                child = QTreeWidgetItem([component.label, "", "", "", ""])
                for name, value in component.parameters.items():
                    error = (component.metadata or {}).get(name, {}).get("error")
                    error_text = "—" if error is None or not np.isfinite(error) else f"{error:.3g}"
                    child.addChild(QTreeWidgetItem(["", name, f"{value:.6g}", error_text, ""]))
                parent.addChild(child)
            self.results_tree.addTopLevelItem(parent)
            remove_btn = QPushButton("Remove")
            remove_btn.setProperty("class", "danger")
            remove_btn.clicked.connect(
                lambda _, cid=entry.capture_id, eid=entry.id: self._remove_fit_entry(cid, eid)
            )
            self.results_tree.setItemWidget(parent, 4, remove_btn)
            items[entry.id] = parent
        self.results_tree.blockSignals(False)

        selected = self._selected_result_ids.get(capture_id or "")
        if selected in items:
            self.results_tree.setCurrentItem(items[selected])
        elif self._active_curve is not None:
            self.status_label.setText("No stored fit results for this curve.")
            self._plot_data_only()
        else:
            self.status_label.setText("Select a captured curve.")

    def _on_results_selection_changed(self) -> None:
        items = self.results_tree.selectedItems()
        if not items or self._active_curve is None:
            return
        item = items[0]
        while item.parent() is not None:
            item = item.parent()
        entry = self._find_entry(self._active_curve.id, item.data(0, Qt.UserRole))
        if entry is not None:
            self._activate_entry(entry)

    def _activate_entry(self, entry: _FitHistoryEntry) -> None:
        self._selected_result_ids[entry.capture_id] = entry.id
        self._apply_fit_range(entry.fit_range)
        self.model_editor.set_from_result(entry.result)
        self._plot_fit_result(entry.result)
        if entry.result.success:
            self.status_label.setText("Fit finished successfully.")
        else:
            self.status_label.setText(
                f"Fit used the current values because optimization failed: {entry.result.message or 'unknown error'}"
            )

    def _plot_data_only(self) -> None:
        if self._active_curve is None:
            return
        self.canvas.display_curves([self._data_curve(self._active_curve)])

    def _plot_fit_result(self, result: FitResult) -> None:
        if self._active_curve is None:
            return
        curves = [self._data_curve(self._active_curve)]
        axis_label = self._axis_label(self._active_curve)
        curves.append(CurveDisplayData(result.x, result.y_fit, "Total fit", axis_label, "#ff7f0e", style="dash"))
        for index, component in enumerate(result.components):
            curves.append(
                CurveDisplayData(
                    result.x,
                    component.contribution,
                    component.label,
                    axis_label,
                    self._component_colors[index % len(self._component_colors)],
                    style="dot",
                )
            )
        self.canvas.display_curves(curves)

    @staticmethod
    def _axis_label(entry: CurveCaptureEntry) -> str:
        return f"{entry.axis_name} ({entry.axis_unit})" if entry.axis_unit else entry.axis_name

    def _data_curve(self, entry: CurveCaptureEntry) -> CurveDisplayData:
        return CurveDisplayData(
            entry.axis_values,
            entry.intensity,
            f"{entry.dataset_label} – {entry.label}",
            self._axis_label(entry),
            "#1f77b4",
        )

    def _find_entry(self, capture_id: str, entry_id: str | None) -> _FitHistoryEntry | None:
        return next(
            (entry for entry in self._fit_histories.get(capture_id, []) if entry.id == entry_id),
            None,
        )

    def _remove_fit_entry(self, capture_id: str, entry_id: str) -> None:
        entries = [entry for entry in self._fit_histories.get(capture_id, []) if entry.id != entry_id]
        if entries:
            self._fit_histories[capture_id] = entries
        else:
            self._fit_histories.pop(capture_id, None)
        if self._selected_result_ids.get(capture_id) == entry_id:
            self._selected_result_ids[capture_id] = entries[0].id if entries else None
        self._refresh_results_view()

    def _apply_fit_range(self, fit_range: tuple[float, float]) -> None:
        if not self.region_min_spin.isEnabled():
            return
        low, high = sorted(fit_range)
        low = min(max(low, self.region_min_spin.minimum()), self.region_min_spin.maximum())
        high = min(max(high, self.region_max_spin.minimum()), self.region_max_spin.maximum())
        self.region_min_spin.setValue(low)
        self.region_max_spin.setValue(high)

    def serialize_state(self) -> dict:
        return {
            "fit_histories": copy.deepcopy(self._fit_histories),
            "selected_result_ids": dict(self._selected_result_ids),
            "result_counter": self._result_counter,
        }

    def apply_state(self, state: dict | None, available_capture_ids: Iterable[str]) -> None:
        available_ids = set(available_capture_ids)
        self._fit_histories.clear()
        self._selected_result_ids.clear()
        self._result_counter = 1
        if state:
            try:
                self._result_counter = max(1, int(state.get("result_counter", 1)))
            except (TypeError, ValueError):
                pass
            for capture_id, entries in (state.get("fit_histories") or {}).items():
                if capture_id not in available_ids:
                    continue
                converted = []
                for entry in entries:
                    if isinstance(entry, _FitHistoryEntry):
                        converted.append(entry)
                    elif isinstance(entry, dict):
                        try:
                            converted.append(_FitHistoryEntry(**entry))
                        except TypeError:
                            pass
                if converted:
                    self._fit_histories[capture_id] = converted
            selected = state.get("selected_result_ids") or {}
            for capture_id, entries in self._fit_histories.items():
                entry_id = selected.get(capture_id)
                self._selected_result_ids[capture_id] = (
                    entry_id if any(entry.id == entry_id for entry in entries) else entries[0].id
                )
        self._refresh_results_view()
