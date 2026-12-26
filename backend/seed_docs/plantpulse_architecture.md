# PlantPulse System Architecture

> **Status Note:** This document describes the **proposed system architecture** for PlantPulse. Individual stages represent planned architectural components unless an implementation detail is explicitly confirmed.

## Proposed Seven-Stage Pipeline

### 1. Energy Data Collection
- **Input data:** Electricity demand measurements (such as kW readings) collected at regular intervals from selected industrial machines.
- **Purpose:** Gather consistent historical and incoming energy consumption data needed for analysis and forecasting.

### 2. Data Preprocessing
- **Input data:** Raw collected machine energy readings.
- **Processing pipeline:** Clean incoming data, check for missing or irregular intervals, align timestamps across selected machines, and prepare structured time-series records.
- **Purpose:** Improve data quality and consistency before extracting analytical features.

### 3. Feature Extraction
- **Input data:** Preprocessed time-series energy readings.
- **Processing pipeline:** Derive relevant time-based and load-related features (such as recent demand patterns, rolling aggregates, or machine-level contributions) suitable for short-term forecasting.
- **Purpose:** Provide informative inputs for the machine learning forecasting model.

### 4. Demand Forecasting Using an ML Model
- **Input data:** Extracted feature vectors from recent and historical demand data.
- **Forecast output:** Short-term predicted electricity demand over a defined forecast horizon.
- **Purpose:** Estimate near-term total and/or machine-level electricity demand so operators can see potential load increases before they occur.

### 5. Peak-Load Condition Analysis
- **Input data:** Short-term demand forecast outputs and configured warning/critical demand thresholds.
- **Processing pipeline:** Compare forecasted demand against defined threshold levels to detect potential warning or critical peak-load conditions.
- **Purpose:** Identify upcoming periods where electricity demand may exceed acceptable operating bands.

### 6. Advisory Generation
- **Input data:** Peak-load condition analysis results and machine-level demand context.
- **Advisory output:** Clear, actionable advisory information highlighting potential peak-load risks for plant operators.
- **Purpose:** Support operator awareness and energy usage planning before peak-load conditions escalate.

### 7. Edge Deployment (Intended Platform: NVIDIA Jetson Orin Nano)
- **Platform:** NVIDIA Jetson Orin Nano (intended edge-computing platform).
- **Edge computing purpose:** Run data preprocessing, short-term demand forecasting, and peak-load advisory generation close to the industrial equipment, reducing reliance on continuous external cloud connectivity and enabling localized monitoring and low-latency responses.

## Architecture Summary

| Stage | Primary Input | Primary Output |
| --- | --- | --- |
| 1. Energy Data Collection | Selected machine power meters | Raw energy readings |
| 2. Data Preprocessing | Raw energy readings | Cleaned, aligned time-series data |
| 3. Feature Extraction | Cleaned time-series data | Structured forecasting features |
| 4. Demand Forecasting (ML) | Forecasting features | Short-term demand forecast |
| 5. Peak-Load Analysis | Demand forecast & thresholds | Warning/critical risk indicators |
| 6. Advisory Generation | Risk indicators & load context | Operator peak-load advisories |
| 7. Edge Deployment | Full inference & advisory pipeline | Local on-site execution on NVIDIA Jetson Orin Nano (intended) |

No production benchmarks, model accuracy figures, or hardware latency measurements are claimed in this proposed architecture document.
