import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set your data folder path (update as needed)
data_folder = r"D:\download\Cyclone_Impact_Analysis_And_Prediction\cyclone_path"

# Load the preprocessed dataset for all regions
df_all = pd.read_csv(os.path.join(data_folder, "preprocessed_all_dataset.csv"))
print("✅ Preprocessed data loaded successfully!")
print("Columns in dataset:", df_all.columns)

# Print Summary Statistics
print("\n🔍 Summary Statistics:")
print(df_all.describe())

# Scatter Plot of Cyclone Paths (Longitude vs. Latitude)
plt.figure(figsize=(10, 6))
plt.scatter(df_all['LON'], df_all['LAT'], color='blue', alpha=0.5, label='Cyclone Path')
plt.xlabel('Longitude')  # X-axis label
plt.ylabel('Latitude')   # Y-axis label
plt.title('Cyclone Path Scatter Plot (Preprocessed Data)')
plt.legend()
plt.grid(True)
plt.show()

# Histograms for each feature with axis labels
fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(12, 8))
fig.suptitle("Histograms of Preprocessed Data Features", fontsize=14)
axes = axes.flatten()

for i, col in enumerate(df_all.columns[:6]):  # Adjust based on number of features
    axes[i].hist(df_all[col], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[i].set_title(col)  
    axes[i].set_xlabel(col)  # X-axis label
    axes[i].set_ylabel("Frequency")  # Y-axis label
    axes[i].grid(True) 

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Boxplots for each feature with axis labels
fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(12, 8))
fig.suptitle("Boxplots of Preprocessed Data Features", fontsize=14)
axes = axes.flatten()

for i, col in enumerate(df_all.columns[:6]):  # Adjust based on number of features
    sns.boxplot(x=df_all[col], ax=axes[i], color='lightblue')
    axes[i].set_title(col)  
    axes[i].set_xlabel(col)  # X-axis label
    axes[i].set_ylabel("Value")  # Y-axis label

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df_all.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap of Preprocessed Data")
plt.xlabel("Features")  # X-axis label
plt.ylabel("Features")  # Y-axis label
plt.show()
