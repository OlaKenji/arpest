"""Reusable fit-model component editor for analysis modules."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .....operations.fit import (
    FitComponentConfig,
    FitParameterConfig,
    FitResult,
    available_fit_functions,
)


@dataclass
class _ParameterRow:
    value: QDoubleSpinBox
    fixed: QCheckBox
    lower: QLineEdit
    upper: QLineEdit


class FitComponentWidget(QGroupBox):
    """Editor for one component in a composite fit model."""

    removed = pyqtSignal(str)

    def __init__(self, spec, index: int) -> None:
        super().__init__(spec.label)
        self.spec = spec
        self.component_id = f"{spec.id}_{index}"
        self._rows: dict[str, _ParameterRow] = {}

        layout = QVBoxLayout()
        layout.setSpacing(6)
        header = QHBoxLayout()
        header.addWidget(QLabel(f"{spec.label} component"))
        remove_btn = QPushButton("Remove")
        remove_btn.setProperty("class", "danger")
        remove_btn.clicked.connect(lambda: self.removed.emit(self.component_id))
        header.addWidget(remove_btn)
        layout.addLayout(header)

        label_row = QHBoxLayout()
        label_row.addWidget(QLabel("Display label:"))
        self.label_edit = QLineEdit(f"{spec.label} #{index}")
        self.label_edit.setMaximumWidth(160)
        label_row.addWidget(self.label_edit)
        layout.addLayout(label_row)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        for parameter in spec.parameters:
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)
            value = QDoubleSpinBox()
            value.setDecimals(6)
            value.setRange(-1e9, 1e9)
            value.setSingleStep(0.1)
            value.setValue(parameter.default)
            value.setFixedWidth(80)
            fixed = QCheckBox("Fix")
            lower = QLineEdit()
            lower.setFixedWidth(60)
            lower.setPlaceholderText(
                "Lower" if parameter.lower is None else str(parameter.lower)
            )
            upper = QLineEdit()
            upper.setFixedWidth(60)
            upper.setPlaceholderText(
                "Upper" if parameter.upper is None else str(parameter.upper)
            )
            row_layout.addWidget(value)
            row_layout.addWidget(fixed)
            row_layout.addWidget(lower)
            row_layout.addWidget(upper)
            self._rows[parameter.name] = _ParameterRow(value, fixed, lower, upper)
            form.addRow(f"{parameter.label}:", row_widget)
        layout.addLayout(form)
        self.setLayout(layout)

    def display_label(self) -> str:
        return self.label_edit.text().strip() or self.spec.label

    @staticmethod
    def _parse_bound(text: str) -> float | None:
        try:
            return float(text.strip()) if text.strip() else None
        except ValueError:
            return None

    def parameter_configs(self) -> dict[str, FitParameterConfig]:
        return {
            parameter.name: FitParameterConfig(
                name=parameter.name,
                value=self._rows[parameter.name].value.value(),
                fixed=self._rows[parameter.name].fixed.isChecked(),
                lower=self._parse_bound(self._rows[parameter.name].lower.text()),
                upper=self._parse_bound(self._rows[parameter.name].upper.text()),
            )
            for parameter in self.spec.parameters
        }

    def set_from_result_component(self, component) -> None:
        self.label_edit.setText(component.label or self.spec.label)
        for name, metadata in (component.metadata or {}).items():
            row = self._rows.get(name)
            if row is None:
                continue
            value = metadata.get("value")
            if value is not None:
                row.value.setValue(float(value))
            row.fixed.setChecked(bool(metadata.get("fixed", False)))
            lower = metadata.get("lower")
            upper = metadata.get("upper")
            row.lower.setText("" if lower is None else str(lower))
            row.upper.setText("" if upper is None else str(upper))


class FitModelEditor(QWidget):
    """Shared composite-model editor used by 1D and profile-series fitting."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.function_specs = available_fit_functions()
        self.function_lookup = {spec.id: spec for spec in self.function_specs}
        self.component_widgets: list[FitComponentWidget] = []
        self._component_counter = 1

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        builder = QHBoxLayout()
        self.component_selector = QComboBox()
        self.component_selector.setMaximumWidth(140)
        for spec in self.function_specs:
            self.component_selector.addItem(spec.label, spec.id)
        builder.addWidget(self.component_selector)
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self.add_selected_component)
        builder.addWidget(add_btn)
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self.clear)
        builder.addWidget(clear_btn)
        layout.addLayout(builder)

        self.components_layout = QVBoxLayout()
        self.components_layout.setSpacing(8)
        container = QWidget()
        container.setLayout(self.components_layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(container)
        scroll.setMinimumHeight(180)
        layout.addWidget(scroll)
        self.setLayout(layout)

    def add_selected_component(self) -> None:
        if not self.function_specs:
            QMessageBox.warning(self, "Unavailable", "No fit functions defined.")
            return
        index = max(0, self.component_selector.currentIndex())
        self._append_component(self.function_specs[index])

    def _append_component(self, spec, component=None) -> FitComponentWidget:
        widget = FitComponentWidget(spec, self._component_counter)
        self._component_counter += 1
        if component is not None:
            if component.component_id:
                widget.component_id = component.component_id
            widget.set_from_result_component(component)
        widget.removed.connect(self._remove_component)
        self.component_widgets.append(widget)
        self.components_layout.addWidget(widget)
        return widget

    def _remove_component(self, component_id: str) -> None:
        for index, widget in enumerate(self.component_widgets):
            if widget.component_id != component_id:
                continue
            self.components_layout.removeWidget(widget)
            widget.setParent(None)
            widget.deleteLater()
            self.component_widgets.pop(index)
            return

    def clear(self) -> None:
        while self.component_widgets:
            widget = self.component_widgets.pop()
            self.components_layout.removeWidget(widget)
            widget.setParent(None)
            widget.deleteLater()
        self._component_counter = 1

    def component_configs(self) -> list[FitComponentConfig]:
        return [
            FitComponentConfig(
                function_id=widget.spec.id,
                parameters=widget.parameter_configs(),
                label=widget.display_label(),
                component_id=widget.component_id,
            )
            for widget in self.component_widgets
        ]

    def set_from_result(self, result: FitResult) -> None:
        self.clear()
        for component in result.components:
            spec = self.function_lookup.get(component.function_id)
            if spec is not None:
                self._append_component(spec, component)
