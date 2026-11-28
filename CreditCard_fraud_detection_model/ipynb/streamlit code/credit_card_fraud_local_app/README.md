# FraudGuard — Local Credit Card Fraud Detection

A local Streamlit frontend for the ANN in `creditCard_fraud_detection_model.ipynb`.
It does not require hosting, a domain, or an external API.

## 1. Project files

- `app.py` — Streamlit interface, training pipeline, inference and dashboard
- `requirements.txt` — Python dependencies
- `artifacts/` — trained model, scaler and feature metadata are saved here
- `data/` — optional place to keep the source CSV

## 2. Setup (Windows / Anaconda)

Open Anaconda Prompt in this folder:

```bash
conda create -n fraudguard python=3.10 -y
conda activate fraudguard
python -m pip install --upgrade pip
pip install -r requirements.txt
```

TensorFlow installation depends on your Windows/Python setup. If you already have a working TensorFlow environment, activate it and install the other requirements there instead.

## 3. Run

```bash
streamlit run app.py
```

Streamlit opens the app in your browser, usually at `http://localhost:8501`.
This address is only on your own computer; the app is not hosted publicly.

## 4. Train the model

1. In the left sidebar, upload the same `credit_card_fraud_2026.csv` dataset used by your notebook.
2. Click **Train / refresh model**.
3. Wait for training to finish. It uses the notebook's exact model architecture, compile settings, train/test split, preprocessing order, 50 epochs and batch size 32.
4. Model files are saved under `artifacts/`.

Required columns: `is_fraud` and `transaction_id`. The target must contain binary values 0 and 1.

## 5. Notebook preprocessing reproduced

- `categorical_columns = df.select_dtypes(include="object").columns`
- `x = df.drop(columns=["is_fraud", "transaction_id"])`
- `y = df["is_fraud"]`
- `pd.get_dummies(..., drop_first=True, dtype=int)`
- Convert boolean columns to integer
- `train_test_split(test_size=0.2, random_state=42)`
- Fit `StandardScaler` on training features and transform test/inference features
- ANN: Dense(64, relu), Dense(32, relu), Dense(1, sigmoid)
- Adam(learning_rate=0.001), binary_crossentropy, accuracy
- `epochs=50`, `batch_size=32`, `validation_split=0.2`
- Prediction threshold `>= 0.5`

## Important inference note

The notebook uses `get_dummies` on the full dataset before splitting. For a single new record, this app creates dummy columns and reindexes them to the training feature list, filling unseen/missing dummy columns with zero. This is the practical inference equivalent for the notebook's feature layout.

The app expects the original input fields (excluding `transaction_id` and `is_fraud`). Numeric fields are entered as numbers and object fields as dropdowns based on the uploaded training CSV.

## 6. Limitations

- Prediction history is held in Streamlit session memory and resets when the app session ends.
- Dashboard dataset counts are descriptive dataset statistics, not live bank transactions.
- This is an educational project, not a production fraud detection service. Accuracy alone is not enough for imbalanced fraud datasets; inspect precision, recall, F1-score and confusion matrix too.
