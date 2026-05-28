from sklearn import datasets
iris = datasets.load_iris()

import pandas as pd
import numpy as np

data = { "weight": [4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14, 4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69, 6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26], "group": ["ctrl"] * 10 + ["trt1"] * 10 + ["trt2"] * 10}
PlantGrowth = pd.DataFrame(data)

#Convert Iris to a df
df = pd.DataFrame(iris.data, columns=iris.feature_names)

#Load matplot 
import matplotlib.pyplot as plt

#1a Make Histogram of Sepal Width
plt.hist(df["sepal width (cm)"], bins=10)
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.title("Histogram of Sepal Width")
plt.show()

#1c Run Summary Statistics 
df["sepal width (cm)"].describe()

#Quantiles for 73%
quantiles = np.percentile(df['sepal width (cm)'], [25, 50, 73])
print(f"Quantiles: {quantiles}")

#1e Make Scatterplots of each pair of numerical variables
plt.figure(figsize=(10, 8))

plt.subplot(2, 3, 1)
plt.scatter(df['sepal length (cm)'], df['sepal width (cm)'])
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.title('Sepal Length vs Sepal Width')

plt.subplot(2, 3, 2)
plt.scatter(df['sepal length (cm)'], df['petal length (cm)'])
plt.xlabel('Sepal Length')
plt.ylabel('Petal Length')
plt.title('Sepal Length vs Petal Length')

plt.subplot(2, 3, 3)
plt.scatter(df['sepal length (cm)'], df['petal width (cm)'])
plt.xlabel('Sepal Length')
plt.ylabel('Petal Width')
plt.title('Sepal Length vs Petal Width')

plt.subplot(2, 3, 4)
plt.scatter(df['sepal width (cm)'], df['petal length (cm)'])
plt.xlabel('Sepal Width')
plt.ylabel('Petal Length')
plt.title('Sepal Width vs Petal Length')

plt.subplot(2, 3, 5)
plt.scatter(df['sepal width (cm)'], df['petal width (cm)'])
plt.xlabel('Sepal Width')
plt.ylabel('Petal Width')
plt.title('Sepal Width vs Petal Width')

plt.subplot(2, 3, 6)
plt.scatter(df['petal length (cm)'], df['petal width (cm)'])
plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.title('Petal Length vs Petal Width')

plt.tight_layout()
plt.show()
 
 #2a Make a histogram 
plt.hist(PlantGrowth["weight"], bins=[3.3, 3.6, 3.9, 4.2, 4.5, 4.8, 5.1, 5.4, 5.7, 6.0])
plt.xlabel("Weight")
plt.ylabel("Frequency")
plt.title("Histogram of Weight")
plt.show()

#2b Make boxplots
PlantGrowth.boxplot(column='weight', by='group')

plt.title('Weight by Group')
plt.suptitle('')
plt.xlabel('Group')
plt.ylabel('Weight')
plt.show()

#2d Find Exact % of trt1 wieghts that are below the min trt2 weight

#Find smallest weight in trt2 
minTrt2 = PlantGrowth[PlantGrowth["group"] == "trt2"]["weight"].min()

#Pulls only weights from trt1 group 
trt1Weights = PlantGrowth[PlantGrowth["group"] == "trt1"]["weight"]

#Counts how many trt1 weights are below the min trt2 weight 
countBelow = (trt1Weights < minTrt2).sum()

#Counts how many total values are in trt1
totalTrt1 = len(trt1Weights)

#Converts count to a percentage
percentBelow = countBelow / totalTrt1 * 100

print(percentBelow)

#2e Make barplot of plants weight > 5.5 only

above = PlantGrowth[PlantGrowth["weight"] > 5.5]

counts  = above["group"].value_counts()

colors = ["Blue", "Green", "Red"]

plt.bar(counts.index, counts.values, color=colors)

plt.xlabel("Group")
plt.ylabel("Number of Plants")
plt.title("Plants with Weight Above 5.5 by Group")

plt.show()