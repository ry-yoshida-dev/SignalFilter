"""Every packaged preset builds the filter of its folder with the default settings."""

from __future__ import annotations

from dataclasses import MISSING, fields
from importlib.resources import files
from importlib.resources.abc import Traversable

from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from signal_filter import SignalFilter, SignalFilterConfig, SignalFilterMethod

_CONFIG: Traversable = files("signal_filter") / "config"


def _build(preset: Traversable) -> SignalFilterConfig:
    cfg = OmegaConf.create({"filter": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg).build_dataclass(SignalFilterConfig, "filter")


def _presets() -> dict[str, Traversable]:
    presets: dict[str, Traversable] = {}
    pending: list[tuple[str, Traversable]] = [("", _CONFIG)]
    while pending:
        prefix, folder = pending.pop()
        for entry in folder.iterdir():
            if entry.is_dir():
                pending.append((f"{prefix}{entry.name}/", entry))
            elif entry.name.endswith(".yaml"):
                presets[prefix + entry.name.removesuffix(".yaml")] = entry
    return presets


def _preset_name(method: SignalFilterMethod) -> str:
    """Name the preset after the filter's folder under filters/, such as sliding_window/median."""
    module = SignalFilter.type_of(method).__module__.split(".")
    path = [part for part in module[module.index("filters") + 1 :] if part != "methods"]
    if path[-1] == "filter":
        path.pop()
    return "/".join(path)


def test_every_method_has_a_preset_of_its_defaults() -> None:
    presets = _presets()
    for method in SignalFilterMethod:
        config = _build(presets[_preset_name(method)])
        assert config.method is method
        filter_type = SignalFilter.type_of(method)
        required = {
            filter_field.name: config.parameters[filter_field.name]
            for filter_field in fields(filter_type)
            if filter_field.init
            and filter_field.default is MISSING
            and filter_field.default_factory is MISSING
        }
        assert config == SignalFilterConfig(method, required)


def test_every_preset_sets_every_parameter() -> None:
    for preset in _presets().values():
        config = _build(preset)
        filter_type = SignalFilter.type_of(config.method)
        assert set(config.parameters) == {
            filter_field.name for filter_field in fields(filter_type) if filter_field.init
        }


def test_every_preset_is_named_after_its_filter() -> None:
    presets = _presets()
    assert sorted(presets) == sorted(_preset_name(method) for method in SignalFilterMethod)
