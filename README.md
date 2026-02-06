## Results

r = 0.92–0.96 (within-type):
Metric: Alignment Score (A) vs Charge Efficiency (1/Q)
Method: Pearson correlation computed within each waveform type (e.g., gaussian only, decaying_exponential only)
Meaning: When varying amplitude/pulse width within the same waveform shape, higher alignment predicts higher efficiency

r = 0.51 (overall cross-type):
Metric: Same. Alignment Score (A) vs Charge Efficiency (1/Q)
Method: Pearson correlation across all 739 waveforms (6 types pooled)
Meaning: Correlation drops when mixing waveform types, indicating structural differences between types contribute factors beyond alignment

## Setup
```bash
pip install numpy scipy matplotlib
```

## Usage
```bash
cd adjoint_analysis
python run_pipeline.py
```

## Structure - version 0　
```
adjoint_waveform/
├── adjoint_analysis/       # Main pipeline
│   ├── hh_forward.py       — Forward H-H simulation (scipy)
│   ├── hh_jacobian.py      — Analytical Jacobian + validation
│   ├── waveform_library.py — Systematic waveform generation
│   ├── adjoint_solver.py   — Backward adjoint integration
│   ├── alignment_analysis.py — Alignment score computation
│   ├── plot_results.py     — Visualization
│   ├── slow_manifold.py    — GSPT analysis
│   ├── config.py           — Shared parameters
│   └── run_pipeline.py     — Master script
├── cowork_prompt.md         # Task specification
└── hh_bo_model.py           # Reference H-H model (Brian2 + BO)
```

