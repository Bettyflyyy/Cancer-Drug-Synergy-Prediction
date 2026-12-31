import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load final evaluation results
df = pd.read_csv("Final_Test_Results.csv")

# Create horizontal positions
x = np.arange(len(df))

# Set bar width
width = 0.35

# Create figure
plt.figure(figsize=(10, 6))

# Plot validation RMSE
bars1 = plt.bar(
    x - width / 2,
    df["Validation RMSE"],
    width,
    label="Validation RMSE",
    color="#64748b"
)

# Plot test RMSE
bars2 = plt.bar(
    x + width / 2,
    df["Test RMSE"],
    width,
    label="Test RMSE",
    color="#2563eb"
)

# Display numerical values
plt.bar_label(bars1, fmt="%.3f", padding=3)
plt.bar_label(bars2, fmt="%.3f", padding=3)

# Set horizontal axis labels
plt.xticks(x, df["Model"])

# Customize chart
plt.xlabel("Model")
plt.ylabel("RMSE")
plt.title("Validation and Test RMSE Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.ylim(0, 10.5)
plt.tight_layout()

# Save figure
plt.savefig(
    "Final_RMSE_Comparison.png",
    dpi=300
)

plt.show()
