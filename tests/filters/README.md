# filters

## Overview

Tests for `signal_filter.filters`, laid out like it.

## Components

| Component | Description |
| --------- | ----------- |
| [`test_signal_filter.py`](./test_signal_filter.py) | Shapes, channels, dtypes, and input and parameter validation shared by every filter |
| [`test_signal_filter_config.py`](./test_signal_filter_config.py) | Building filters from a method and parameters section, and describing them as one |
| [`frequency_selective/`](./frequency_selective/README.md) | IIR and FIR filters |
| [`sliding_window/`](./sliding_window/README.md) | Moving average, median, Savitzky-Golay, and Hampel filters |
