import pandas as pd
from scipy.stats import ttest_ind
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("../data/processed/clean_data.csv")
df = df[df["FURNISH"] != "Unknown"]
furnished = df[df["FURNISH"]=="Semifurnished"]["PRICE"]
unfurnished = df[df["FURNISH"]=="Unfurnished"]["PRICE"]

t_stat, p_value = ttest_ind(furnished, unfurnished,equal_var=False)

print("T-stat:", t_stat)
print("P-value:", p_value)
print("n1:", len(furnished))
print("n2:", len(unfurnished))

print("mean1:", furnished.mean())
print("mean2:", unfurnished.mean())

print("var1:", furnished.var())
print("var2:", unfurnished.var())
if p_value < 0.05:
    print("Reject null hypothesis")
else:
    print("Fail to reject null hypothesis")

sns.boxplot(x="FURNISH", y="PRICE", data=df)
plt.show()