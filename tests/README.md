# tests

## Overview

Pytest suite, laid out like `src/signal_filter`. Besides input handling it checks the signal processing: measured gains of sinusoids against `frequency_response`, the ripple and attenuation each design promises, delays, and boundary handling against references built with NumPy alone.

## Components

| Component | Description |
| --------- | ----------- |
| [`conftest.py`](./conftest.py) | Every concrete filter as a parametrized fixture, and test sinusoids |
| [`test_config_presets.py`](./test_config_presets.py) | Every packaged preset builds its filter with the default settings |
| [`filters/`](./filters/README.md) | Every filter family and `SignalFilterConfig` |

## Examples

```bash
uv run pytest
uv run mypy && uv run basedpyright
```
