import pandas as pd
from scipy.stats import ttest_ind
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("../data/processed/clean_data.csv")

furnished = df[df["FURNISH"]=="Furnished"]["PRICE"]
unfurnished = df[df["FURNISH"]=="Unfurnished"]["PRICE"]

t_stat, p_value = ttest_ind(furnished, unfurnished)

print("T-stat:", t_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Reject null hypothesis")
else:
    print("Fail to reject null hypothesis")

sns.boxplot(x="FURNISH", y="PRICE", data=df)
plt.show()