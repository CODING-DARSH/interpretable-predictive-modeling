import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_excel("../data/raw/RE_Combined_Data.xlsx")

print(df.shape)
print(df.info())
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

plt.figure(figsize=(8,6))
sns.histplot(df['PRICE'], bins=50)
plt.title("Price Distribution")
plt.savefig("../analysis/plot_name.png")
plt.close()

plt.figure(figsize=(8,6))
sns.scatterplot(x=df['CARPET_SQFT'], y=df['PRICE'])
plt.title("Area vs Price")
plt.savefig("../analysis/plot_name.png")
plt.close()

corr = df.corr(numeric_only=True)

plt.figure(figsize=(12,10))
sns.heatmap(corr, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.savefig("../analysis/plot_name.png")
plt.close()