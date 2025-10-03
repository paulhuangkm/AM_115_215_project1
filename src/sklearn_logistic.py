import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

feature = 'polynomial'
# feature = 'fourier'

data = pd.read_csv('data/data.csv')
data = data[data.columns[~data.columns.str.endswith('_id')]]
train_data = data[data['year'].isin(range(2006, 2021))]
test_data = data[data['year'].isin(range(2021, 2025))]

train_teamA = train_data[train_data.columns[train_data.columns.str.startswith('teamA') & ~train_data.columns.str.endswith('won')]]
train_teamB = train_data[train_data.columns[train_data.columns.str.startswith('teamB')]]
y_train = train_data[['teamA_won']].to_numpy(dtype=np.float32).squeeze()

test_teamA = test_data[test_data.columns[test_data.columns.str.startswith('teamA') & ~test_data.columns.str.endswith('won')]]
test_teamB = test_data[test_data.columns[test_data.columns.str.startswith('teamB')]]
y_test = test_data[['teamA_won']].to_numpy(dtype=np.float32).squeeze()

def fourier_features(df, degree=5):
    dfs = [df]
    for i in range(degree):
        dfs.append(np.sin(df * (i + 1)))
        dfs[-1] = dfs[-1].rename(columns={key: key+f'_sin{i+1}' for key in df})
        dfs.append(np.cos(df * (i + 1)))
        dfs[-1] = dfs[-1].rename(columns={key: key+f'_cos{i+1}' for key in df})
    return pd.concat(dfs, axis=1)

def polynomial_features(df, degree=5):
    dfs = [df]
    for i in range(degree):
        dfs.append(df ** (i+1))
        dfs[-1] = dfs[-1].rename(columns={key: key+f'_{i+1}' for key in df})
    return pd.concat(dfs, axis=1)
if feature == 'polynomial':
    feature = polynomial_features
elif feature == 'fourier':
    feature = fourier_features
for d in range(16, 17):
    train_teamA_feature, train_teamB_feature, test_teamA_feature, test_teamB_feature = feature(train_teamA, degree=d), feature(train_teamB, degree=d), feature(test_teamA, degree=d), feature(test_teamB, degree=d) 
    X_train = (train_teamA_feature.to_numpy(dtype=np.float32) - train_teamB_feature.to_numpy(dtype=np.float32))
    X_test = (test_teamA_feature.to_numpy(dtype=np.float32) - test_teamB_feature.to_numpy(dtype=np.float32))

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(random_state=42, max_iter=100000)
    model.fit(X_train_scaled, y_train)

    y_train_pred = model.predict(X_train_scaled)
    print(d)
    print(f"Accuracy: {accuracy_score(y_train, y_train_pred):.2f}\n")

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.2f}\n")
    print('=' * 50)
    coefficients = model.coef_[0]

    feature_importance = pd.DataFrame({'Feature': train_teamA_feature.columns, 'Importance': abs(coefficients)})
    feature_importance = feature_importance.sort_values('Importance', ascending=True).head(20)
    feature_importance.plot(x='Feature', y='Importance', kind='barh', figsize=(10, 6))

    plt.tight_layout()
    plt.savefig('importance.png')