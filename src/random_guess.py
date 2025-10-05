import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
from tqdm import trange

playoff_data = pd.read_csv('data/data.csv')
playoff_data = playoff_data[playoff_data.columns[playoff_data.columns.str.startswith('year') | playoff_data.columns.str.startswith('team') & (playoff_data.columns.str.endswith('_id') | playoff_data.columns.str.endswith('_won'))]]

SEEDS=[777, 42, 0, 1, 2]
#define logistic function (utility)
def logistic(x):
    return 1 / (1 + 10**-x)
#given two ELO scores, compute P(A wins over B)
def expected_game_score(team_a_elo, team_b_elo, S=400):
    return logistic((team_a_elo - team_b_elo)/S)
for SEED in SEEDS:
    all_preds = []
    all_targets = []
    print('=' * 100)
    print(f'{SEED=}')
    print('=' * 50)
    np.random.seed(SEED)
    for year in range(2021, 2025):
        test_data = playoff_data[playoff_data['year'] == year]

        print(f'Experiment for year {year}')
        
        cur_preds = []
        cur_targets = []
        for index, dp in test_data.iterrows():
            teamA_id, teamB_id, teamA_won = dp['teamA_id'], dp['teamB_id'], dp['teamA_won']
            pred = np.random.rand() > 0.5
            cur_preds.append(pred)
            cur_targets.append(teamA_won)
        accuracy = accuracy_score(cur_targets, cur_preds)
        conf_matrix = confusion_matrix(cur_targets, cur_preds)
        classification_rep = classification_report(cur_targets, cur_preds, digits=4)
        print(f'Year {year}:')
        print(f"Accuracy: {accuracy}\n")
        print("Confusion Matrix:")
        print(conf_matrix)
        print("\nClassification Report:")
        print(classification_rep)
        print('=' * 50)
        all_preds.extend(cur_preds)
        all_targets.extend(cur_targets)

    accuracy = accuracy_score(all_targets, all_preds)
    conf_matrix = confusion_matrix(all_targets, all_preds)
    classification_rep = classification_report(all_targets, all_preds, digits=4)
    print(f'Total:')
    print(f"Accuracy: {accuracy}\n")
    print("Confusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    print(classification_rep)
    print('=' * 50)