import pandas as pd
import os

# Load your cleaned dataset
data_path = os.path.join('data', 'Cleaned_Train.csv')
df = pd.read_csv(data_path)

# Separate features and target
X = df.drop(columns=['Item_Outlet_Sales'])
y = df['Item_Outlet_Sales']

# Save them
X.to_csv(os.path.join('data', 'final_X.csv'), index=False)
y.to_csv(os.path.join('data', 'final_y.csv'), index=False)

print("X and y saved to data/final_X.csv and data/final_y.csv")
