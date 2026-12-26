# sliding_window

## Overview

Filters that act on a window centered on each sample. They need no sampling rate, so they suit smoothing and outlier removal where no frequency band is defined.

## Components

| Component | Description |
| --------- | ----------- |
| [`filter.py`](./filter.py) | Abstract filter over a centered window (`SlidingWindowFilter`) |
| [`boundary.py`](./boundary.py) | Values assumed beyond the ends of a signal (`Boundary`) |
| [`methods/`](./methods/README.md) | The filters |
