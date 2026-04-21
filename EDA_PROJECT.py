import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

df = pd.read_csv("air_quality_data.csv")

print(df.columns)
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

df.columns = df.columns.str.lower()
df.drop_duplicates(inplace=True)
df = df.ffill()

# DATE FIX
df['date'] = pd.to_datetime(df['last_update'], dayfirst=True, errors='coerce')
df = df.dropna(subset=['date'])

df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month

# CLEAN DATA
df = df.dropna(subset=['pollutant_avg', 'pollutant_id', 'city'])

# LIMIT POLLUTANTS
top_pollutants = df['pollutant_id'].value_counts().head(5).index
df = df[df['pollutant_id'].isin(top_pollutants)]

# FEATURE ENGINEERING
df['value_log'] = np.log1p(df['pollutant_avg'])

bins = [0, 50, 100, 200, 300, 500, np.inf]
labels = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe']
df['pollution_level'] = pd.cut(df['pollutant_avg'], bins=bins, labels=labels)

# ---------------- PLOTS ----------------

# 1 Distribution
plt.figure()
sns.histplot(df['pollutant_avg'], bins=60, kde=True)
plt.title("Pollutant Value Distribution")
plt.show()

# 2 Log Distribution
plt.figure()
sns.histplot(df['value_log'], bins=60, kde=True)
plt.title("Log Distribution")
plt.show()

# 3 Pollution Categories
plt.figure()
sns.countplot(x='pollution_level', data=df, order=labels)
plt.xticks(rotation=45)
plt.title("Pollution Categories")
plt.show()

# 4 Top Polluted Cities
plt.figure()
top_cities = df.groupby('city')['pollutant_avg'].mean().sort_values(ascending=False).head(10)
top_cities.plot(kind='bar')
plt.xticks(rotation=45)
plt.title("Top Polluted Cities")
plt.show()

# 5 Pollutant Comparison
plt.figure(figsize=(10,5))
sns.boxplot(x='pollutant_id', y='pollutant_avg', data=df)
plt.xticks(rotation=45)
plt.title("Pollutant Comparison")
plt.show()

# 6 Pollutant Frequency
plt.figure()
df['pollutant_id'].value_counts().plot(kind='bar')
plt.xticks(rotation=45)
plt.title("Pollutant Frequency")
plt.show()

# 7 Heatmap (clean)
pivot_df = df.pivot_table(values='pollutant_avg', index='month', columns='pollutant_id')

plt.figure(figsize=(10,6))
sns.heatmap(pivot_df, cmap='coolwarm')
plt.title("Pollutant Heatmap")
plt.show()

# 8 City Pollution Categories
plt.figure(figsize=(10,6))
sns.countplot(y='city', hue='pollution_level', data=df,
              order=df['city'].value_counts().head(10).index)
plt.title("City Pollution Categories")
plt.show()

# 9 Outlier Detection
plt.figure()
sns.boxplot(x=df['pollutant_avg'])
plt.title("Outliers")
plt.show()

# 10 Pairplot
sample_df = df.sample(min(1000, len(df)))
sns.pairplot(sample_df[['pollutant_avg', 'year', 'month']].dropna())
plt.show()

print("EDA COMPLETED")
