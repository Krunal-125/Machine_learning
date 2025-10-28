# Airbnb Pricing Analysis

This repository contains a refactored and modular version of the Airbnb pricing analysis that was originally implemented in the Jupyter notebooks. The code now lives in a lightweight Python package that exposes utilities for loading the data, preparing features, and benchmarking a few baseline regression models.

## Features
- Structured data loaders for the weekday/weekend city CSV exports.
- Feature engineering that mirrors the original notebook workflow (column cleanup, categorical encoding, Haversine distance, scaling).
- Baseline models (Linear Regression, Random Forest, K Nearest Neighbours) with metric reporting.
- Command-line interface for running the end-to-end pipeline.

## Getting Started

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install the project in editable mode:**
   ```bash
   pip install -e .
   ```

3. **Run the training pipeline:**
   ```bash
   airbnb-pricing --data-dir data --test-size 0.2
   ```

   Use `--cities` to run a subset of markets or `--reference-lng/--reference-lat` to change the Haversine anchor point. Run `airbnb-pricing --help` for the full list of options.

## Project Layout
- `src/airbnb_pricing/`: Python package with loading, preprocessing, modelling, and CLI helpers.
- `notebooks/`: Original exploratory notebooks retained for reference.
- `data/`: CSV inputs for each city (weekdays/weekends).

## Author
- krunal

