# frequency_selective

## Overview

Filters that pass or reject frequency bands, split into recursive (IIR) and non-recursive (FIR) designs. Each sub-family implements how its coefficients are run and evaluated; its methods only design them.

## Components

| Component | Description |
| --------- | ----------- |
| [`filter.py`](./filter.py) | Abstract filter designed in the frequency domain (`FrequencySelectiveFilter`) |
| [`band.py`](./band.py) | Frequency band to pass or reject (`Band`) |
| [`band_type.py`](./band_type.py) | Lowpass, highpass, bandpass, or bandstop (`BandType`) |
| [`phase.py`](./phase.py) | Zero-phase or causal application (`Phase`) |
| [`frequency_response.py`](./frequency_response.py) | Complex gain over frequency (`FrequencyResponse`) |
| [`iir/`](./iir/README.md) | Butterworth, Chebyshev type I and II, elliptic, Bessel, and notch designs |
| [`fir/`](./fir/README.md) | Window method and Kaiser method designs |
