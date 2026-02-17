import pandas as pd

# Load dataset
df = pd.read_csv("water_consumed.csv")

# Convert Date to day number
df['Date'] = pd.to_datetime(df['Date'])
df['Day'] = df['Date'].dt.day

# Drop unused columns
df = df.drop(['Person_ID', 'Date'], axis=1)

# Convert categorical columns to numeric
df = pd.get_dummies(df, columns=['Gender', 'City', 'Activity_Level'], drop_first=True)

# Save cleaned data
df.to_csv("cleaned_water_data.csv", index=False)

print("Data preprocessing completed")
print(df.head())
