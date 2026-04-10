# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("titanic.csv")

# Display first 5 rows
print(df.head())

# Basic info
print(df.info())

# Summary statistics
print(df.describe())

# Check missing values
print(df.isnull().sum())

# -------------------------------
# HISTOGRAMS
# -------------------------------
df.hist(figsize=(10,8))
plt.show()

# -------------------------------
# BOXPLOTS
# -------------------------------
plt.figure(figsize=(8,6))
sns.boxplot(x=df['Age'])
plt.show()

plt.figure(figsize=(8,6))
sns.boxplot(x=df['Fare'])
plt.show()

# -------------------------------
# CORRELATION MATRIX
# -------------------------------
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.show()

# -------------------------------
# PAIRPLOT
# -------------------------------
sns.pairplot(df.select_dtypes(include=['number']))
plt.show()

# -------------------------------
# SURVIVAL ANALYSIS
# -------------------------------
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.show()

sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.show()

sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Passenger Class")
plt.show()