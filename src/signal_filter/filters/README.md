# filters

## Overview

`SignalFilter` is the abstract filter every class implements. Its two families are abstract subclasses, each in its own package with the types its filters share.

## Components

| Component | Description |
| --------- | ----------- |
| [`signal_filter.py`](./signal_filter.py) | Abstract filter (`SignalFilter`) |
| [`samples.py`](./samples.py) | Private conversion and validation of input signals |
| [`frequency_selective/`](./frequency_selective/README.md) | IIR and FIR filters designed in the frequency domain |
| [`sliding_window/`](./sliding_window/README.md) | Moving average, median, Savitzky-Golay, and Hampel filters |
