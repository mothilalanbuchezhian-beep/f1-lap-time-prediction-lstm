# F1 Lap Time Prediction and Predictive Maintenance

This project uses synthetic Formula 1 lap and vehicle-condition data to train an LSTM-based model for lap-time trend analysis and pit-stop / maintenance-related prediction.

## Project Overview

The workflow includes:

- Generating synthetic F1 lap data with tire age, tire compound, lap time, opponent lap time, and gap to opponent
- Preprocessing and normalizing time-series features
- Creating sliding-window sequences for LSTM input
- Training an LSTM model for next-lap pit-stop / maintenance prediction
- Evaluating model performance using classification metrics

## Files

- `generated_data.py` - Generates synthetic F1 lap data and saves it as CSV
- `data processing.py` - Prepares normalized time-series sequences for LSTM training
- `lstm.py` - Defines the LSTM model structure
- `combined.py` - End-to-end script for data generation, preprocessing, model training, and evaluation
- `generated_f1_data.csv` - Generated sample dataset
- `steps to follow.docx` - Project notes / workflow document

## Technologies Used

- Python
- NumPy
- Pandas
- scikit-learn
- TensorFlow / Keras
- LSTM neural networks
- Time-series data analysis

## How to Run

Install the required Python packages:

```bash
pip install numpy pandas scikit-learn tensorflow
```

Run the complete workflow:

```bash
python combined.py
```

Alternatively, run the scripts step by step:

```bash
python generated_data.py
python "data processing.py"
```

## Author

Mothilal Anbuchezhian
