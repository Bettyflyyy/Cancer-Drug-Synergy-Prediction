
# Cancer Drug Synergy Prediction
# Artificial Neural Network Comparison

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error


# Step 1: Data Understanding

# Configure pandas display settings
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# Load dataset
df = pd.read_csv(
    "summary_table_v1.4.csv",
    low_memory=False
)

# Display dataset dimensions
print("Dataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display first five rows
print("\nFirst Five Rows:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
df.info()


# Step 2: Data Quality Assessment

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Calculate missing values percentage
missing_percentage = df.isnull().mean() * 100

print("\nMissing Values Percentage:")
print(missing_percentage.round(2))

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Display descriptive statistics
print("\nDescriptive Statistics:")
print(df.describe().T)


# Step 3: Data Cleaning and Feature Selection

# Keep drug combination records
df_combo = df.dropna(
    subset=["drug_col", "conc_c_unit"]
).copy()

print("\nCombination Dataset Shape:")
print(df_combo.shape)

# Select input features
X = df_combo[
    ["drug_row", "drug_col", "cell_line_name"]
]

# Select target variable
y = df_combo["synergy_zip"]

# Count unique categories
print("\nUnique Categories:")
print(X.nunique())

# Display input and target shapes
print("\nInput Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)


# Step 4: Data Splitting

# Create an independent copy
X = X.copy()

# Standardize the order of drug pairs
drug_pairs = np.sort(
    X[["drug_row", "drug_col"]].to_numpy(dtype=object),
    axis=1
)

X[["drug_row", "drug_col"]] = drug_pairs

# Create group identifiers
groups = pd.factorize(
    pd.MultiIndex.from_frame(
        X[["drug_row", "drug_col"]]
    )
)[0]

# Split training and temporary sets
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, temp_idx = next(
    splitter.split(X, y, groups=groups)
)

# Split temporary set
splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_relative, test_relative = next(
    splitter2.split(
        X.iloc[temp_idx],
        y.iloc[temp_idx],
        groups=groups[temp_idx]
    )
)

# Convert relative indices
val_idx = temp_idx[val_relative]
test_idx = temp_idx[test_relative]

# Create final input sets
X_train = X.iloc[train_idx]
X_val = X.iloc[val_idx]
X_test = X.iloc[test_idx]

# Create final target sets
y_train = y.iloc[train_idx]
y_val = y.iloc[val_idx]
y_test = y.iloc[test_idx]

# Check for overlapping drug pairs
assert not set(groups[train_idx]) & set(groups[val_idx])
assert not set(groups[train_idx]) & set(groups[test_idx])
assert not set(groups[val_idx]) & set(groups[test_idx])

print("\nGroup Overlap Check: Passed")

# Display splitting results
print("\nData Splitting Results:")

print("Training Set:", X_train.shape)
print("Validation Set:", X_val.shape)
print("Test Set:", X_test.shape)

print("\nTarget Dimensions:")

print("Training Target:", y_train.shape)
print("Validation Target:", y_val.shape)
print("Test Target:", y_test.shape)


# Step 5: One-Hot Encoding

# Initialize encoder
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True,
    dtype=np.float32
)

# Fit encoder on training data
X_train_encoded = encoder.fit_transform(X_train)

# Transform validation and testing data
X_val_encoded = encoder.transform(X_val)
X_test_encoded = encoder.transform(X_test)

# Display encoded dataset shapes
print("\nEncoded Training Shape:",
      X_train_encoded.shape)

print("Encoded Validation Shape:",
      X_val_encoded.shape)

print("Encoded Test Shape:",
      X_test_encoded.shape)

# Display encoded feature names
feature_names = encoder.get_feature_names_out()

print("\nNumber of Encoded Features:",
      len(feature_names))

print("First 10 Features:")
print(feature_names[:10])


# Step 6: Neural Network Training

# Define three neural network architectures
architectures = {
    "Model A": (32,),
    "Model B": (64, 32),
    "Model C": (128, 64, 32)
}

# Initialize storage
trained_models = {}
history = {}
results = []

# Set number of epochs
epochs = 15

# Calculate baseline RMSE
baseline_pred = np.full(
    len(y_val),
    y_train.mean()
)

baseline_rmse = root_mean_squared_error(
    y_val,
    baseline_pred
)

print("\nBaseline RMSE:",
      round(baseline_rmse, 4))

# Train each architecture
for name, layers in architectures.items():

    print(f"\nTraining {name}...")

    # Initialize neural network
    model = MLPRegressor(
        hidden_layer_sizes=layers,
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        batch_size=1024,
        random_state=42
    )

    # Initialize validation history
    history[name] = []

    # Training loop
    for epoch in range(epochs):

        # Train one epoch
        model.partial_fit(
            X_train_encoded,
            y_train
        )

        # Predict validation data
        y_val_pred = model.predict(
            X_val_encoded
        )

        # Calculate validation RMSE
        rmse = root_mean_squared_error(
            y_val,
            y_val_pred
        )

        # Store RMSE
        history[name].append(rmse)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Validation RMSE: {rmse:.4f}",
            flush=True
        )

    # Store trained model
    trained_models[name] = model

    # Store final validation results
    results.append({
        "Model": name,
        "Architecture": str(layers),
        "Validation RMSE": rmse
    })

# Convert results to DataFrame
results_df = pd.DataFrame(results)

print("\nFinal Validation Results:")
print(results_df)


# Step 7: Model Comparison and Visualization

# Sort models based on validation RMSE
results_df = results_df.sort_values(
    by="Validation RMSE",
    ascending=True
).reset_index(drop=True)

print("\nModel Comparison:")
print(results_df)

# Figure 1: Neural Network Learning Curves

plt.figure(figsize=(10, 6))

for name, rmse_values in history.items():

    plt.plot(
        range(1, epochs + 1),
        rmse_values,
        marker="o",
        linewidth=2,
        label=name
    )

# Add baseline reference
plt.axhline(
    y=baseline_rmse,
    color="gray",
    linestyle="--",
    label="Baseline"
)

plt.xlabel("Epoch")
plt.ylabel("Validation RMSE")
plt.title("Neural Network Learning Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Save learning curves
plt.savefig(
    "Learning_Curves.png",
    dpi=300
)

plt.close()


# Figure 2: RMSE Comparison

plt.figure(figsize=(8, 6))

bars = plt.bar(
    results_df["Model"],
    results_df["Validation RMSE"],
    color=[
        "#16a34a",
        "#2563eb",
        "#94a3b8"
    ]
)

# Display values above bars
plt.bar_label(
    bars,
    fmt="%.4f",
    padding=3
)

# Add baseline reference
plt.axhline(
    y=baseline_rmse,
    color="gray",
    linestyle="--",
    label="Baseline"
)

plt.xlabel("Neural Network Model")
plt.ylabel("Validation RMSE")
plt.title("Comparison of Neural Network Architectures")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# Save comparison chart
plt.savefig(
    "RMSE_Comparison.png",
    dpi=300
)

plt.close()


# Save model comparison
results_df.to_csv(
    "Model_Comparison.csv",
    index=False
)

# Select best model based on validation RMSE
best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

print(
    "Best Validation RMSE:",
    round(
        results_df.iloc[0]["Validation RMSE"],
        4
    )
)

print("\nAll steps completed successfully.")

# Step 8: Final Test Evaluation

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
import joblib

# Store final test results
test_results = []

# Evaluate baseline model
baseline_test_pred = np.full(
    len(y_test),
    y_train.mean()
)

test_results.append({
    "Model": "Baseline",
    "Validation RMSE": baseline_rmse,
    "Test RMSE": root_mean_squared_error(
        y_test, baseline_test_pred
    ),
    "Test MAE": mean_absolute_error(
        y_test, baseline_test_pred
    ),
    "Test R2": r2_score(
        y_test, baseline_test_pred
    )
})

# Evaluate each trained neural network
for name, model in trained_models.items():

    # Predict unseen test data
    y_test_pred = model.predict(X_test_encoded)

    # Calculate evaluation metrics
    test_rmse = root_mean_squared_error(
        y_test, y_test_pred
    )

    test_mae = mean_absolute_error(
        y_test, y_test_pred
    )

    test_r2 = r2_score(
        y_test, y_test_pred
    )

    # Store evaluation results
    test_results.append({
        "Model": name,
        "Validation RMSE": history[name][-1],
        "Test RMSE": test_rmse,
        "Test MAE": test_mae,
        "Test R2": test_r2
    })

# Convert results to DataFrame
test_results_df = pd.DataFrame(test_results)

# Display final results
print("\nFinal Test Evaluation:")
print(test_results_df.round(4))

# Display previously selected best model
print("\nSelected Model:", best_model_name)

# Save final results
test_results_df.to_csv(
    "Final_Test_Results.csv",
    index=False
)

# Save trained models
joblib.dump(
    trained_models,
    "Trained_Models.joblib"
)

# Save fitted encoder
joblib.dump(
    encoder,
    "OneHotEncoder.joblib"
)

print("\nModels and encoder saved successfully.")
