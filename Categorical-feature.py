import pandas as pd
from sklearn.model_selection import train_test_split
data = pd.read_excel(r'D:\Data-Science+Machine-Learning\Practice-3(NLP)\final_project (1).ods',engine='odf')
print(data['title'].unique())
print('-----------------------------------------')
print(data['description'].unique())
print('-----------------------------------------')
print(data['location'].unique())
print('-----------------------------------------')
print(data['function'].unique())
print('-----------------------------------------')
print(data['industry'].unique())
print('-----------------------------------------')
print(data['career_level'].unique())