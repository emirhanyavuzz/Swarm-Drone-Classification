# Swarm Drone Anomaly Classification

This project aims to detect and classify anomalous behaviors in a swarm of Unmanned Aerial Vehicles (UAVs) using machine learning classification models. It simulates a 3D drone swarm environment with realistic physics, network telemetry, and various fault scenarios, which are then used as a synthetic dataset for anomaly detection.

## Project Structure

The repository is organized as follows:

- **`/helper_scripts`**: Contains all Python source code.
  - `generate_dataset.py`: The data pipeline for generating the synthetic telemetry. Simulates normal flight patterns and injects 3 types of anomalies: Jamming, Sensor Drift, and Hijacking. Creates `uav_swarm_data.csv`.
  - `classification_models.py`: Main ML pipeline. Aggregates data by drone ID, applies feature scaling, trains multiple models (Random Forest, HistGradientBoosting, SVM, KNN, Decision Tree), and evaluates performance.
  - `analyze_uav.py`: Helper script to analyze and plot individual drone or swarm timeseries to visualize anomalies.
  - `visualize_swarms.py`: Additional visualization utilities.
  - `basic_tests.py`: Simple data validation tests.
- **`/dataset`**: Location where the generated `uav_swarm_data.csv` is saved securely (ignored by git).
- **`/results`**: Where the classification output, evaluation reports, and visualization images (ROC curves, confusion matrices, timeseries plots) are saved.
- **`/environments`**: Dedicated directory for python virtual environments (e.g., `sklearn-env`).
- **`dataset_summary/`**: Folder containing older sample outputs analyzing swarm timeseries.

## Anomaly Types

The generated synthetic dataset labels drones into 4 categories:
1. **Normal (0):** Expected swarm behavior, stable trajectory, normal network latency and RSSI.
2. **Jamming (1):** Simulates Electronic Warfare. Drones experience sudden severe spikes in latency and major drops in signal strength (RSSI), leading to slight scattering.
3. **Sensor Drift (2):** Simulates a technical hardware fault where Pitch and Roll readings gradually drift cumulatively over time, and acceleration occasionally spikes.
4. **Hijacking (3):** Simulates a drone being taken over. The drone slowly and smoothly deviates radially from the swarm centroid on a constant heading, while maintaining "normal" speeds and network signals to avoid detection.

*Note: The generator has been heavily engineered to inject high background variance and "label noise" so that anomalous and normal classes naturally overlap, presenting a realistic challenge for the classification models (targeting an 85-95% accuracy).*

## How to Run

### 1. Set up the Environment
Activate the virtual environment containing `scikit-learn`, `seaborn`, `pandas`, `xgboost`, etc:
```bash
source environments/sklearn-env/bin/activate
# Or install dependencies locally: pip install scikit-learn seaborn xgboost pandas matplotlib
```

### 2. Generate the Dataset
Change directory to the helper scripts and execute the simulation:
```bash
cd helper_scripts
python3 generate_dataset.py
```
This generates ~1500 swarms with highly complex overlapping data distributions and saves the output to `dataset/uav_swarm_data.csv`. *Warning: This file can be very large (~400+ MB)*.

### 3. Train Classification Models
To train the models and output graphic evaluations:
```bash
python3 classification_models.py
```
This will output the classification progress, evaluation times, and final scores. The resulting performance charts (Confusion Matrices, Feature Importance, Model Comparison) and a detailed text report will be stored in the `/results` folder.

## Technologies Used
- **Python 3**
- Data Engineering: `numpy`, `pandas`
- Machine Learning models: `scikit-learn`, `xgboost` (via HistGradientBoosting)
- Data Visualization: `matplotlib`, `seaborn`
