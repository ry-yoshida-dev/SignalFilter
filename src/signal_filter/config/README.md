# config

## Overview

YAML presets of every filter, split into the same families as [filters/](../filters/README.md) and named after the filter's file. Each preset names the method and its parameters and builds `SignalFilterConfig`. Parameters with defaults hold them; the band, sampling rate, transition width, notch frequency, and window length have none, so the presets fill them with an example (a 30 Hz lowpass band, 250 Hz sampling, a 50 Hz notch). Enum parameters are written by value, such as `phase: causal`. Copy a preset into an application config and set those values for the signal.

## Components

| Component | Presets |
|-----------|---------|
| [frequency_selective/iir/](./frequency_selective/iir) | `Butterworth`, `ChebyshevType1`, `ChebyshevType2`, `Elliptic`, `Bessel`, `Notch` |
| [frequency_selective/fir/](./frequency_selective/fir) | `WindowFIR`, `KaiserFIR` |
| [sliding_window/](./sliding_window) | `MovingAverage`, `Median`, `SavitzkyGolay`, `Hampel` |

## Examples

```yaml
smoother:
  method: SavitzkyGolay
  parameters:
    window_length: 21
    polynomial_order: 3
```

```python
config = DictConfigHandler(cfg).build_dataclass(SignalFilterConfig, "smoother")
smoothed = config.build_filter().apply(signal)
```
