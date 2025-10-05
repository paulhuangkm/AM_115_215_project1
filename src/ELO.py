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

regular_data = pd.read_csv('data/data_regular.csv')
regular_data = regular_data[regular_data.columns[regular_data.columns.str.startswith('year') | regular_data.columns.str.startswith('team') & (regular_data.columns.str.endswith('_id') | regular_data.columns.str.endswith('_won'))]]

max_id = max(playoff_data.max()['teamA_id'], playoff_data.max()['teamB_id'], regular_data.max()['teamA_id'], regular_data.max()['teamB_id']) + 1
n_epoch = 20
init_ELO = 0.
K = 20
SEED=2
#define logistic function (utility)
def logistic(x):
    return 1 / (1 + 10**-x)
#given two ELO scores, compute P(A wins over B)
def expected_game_score(team_a_elo, team_b_elo, S=400):
    return logistic((team_a_elo - team_b_elo)/S)
total_acc = 0.
all_preds = []
all_targets = []
print('=' * 50)
for year in range(2021, 2025):
    train_data = regular_data[regular_data['year'] == year]
    test_data = playoff_data[playoff_data['year'] == year]
    ELO_scores = [None for _ in range(max_id)]

    print(f'Experiment for year {year}')
    for e in trange(n_epoch):
        train_data = train_data.sample(frac=1, random_state=SEED)
        for index, dp in train_data.iterrows():
            teamA_id, teamB_id, teamA_won = dp['teamA_id'], dp['teamB_id'], dp['teamA_won']
            if ELO_scores[teamA_id] is None:
                ELO_scores[teamA_id] = init_ELO
            if ELO_scores[teamB_id] is None:
                ELO_scores[teamB_id] = init_ELO
            
                
            p_AB = expected_game_score(ELO_scores[teamA_id], ELO_scores[teamB_id])
            p_BA = expected_game_score(ELO_scores[teamB_id], ELO_scores[teamA_id]) #should be 1 - p_AB

            ELO_scores[teamA_id] += K * (teamA_won - p_AB)
            ELO_scores[teamB_id] += K * ((1 - teamA_won) - p_BA)

    cur_preds = []
    cur_targets = []
    for index, dp in test_data.iterrows():
        teamA_id, teamB_id, teamA_won = dp['teamA_id'], dp['teamB_id'], dp['teamA_won']
        pred = ELO_scores[teamA_id] > ELO_scores[teamB_id]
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