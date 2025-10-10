import argparse
from tqdm import tqdm, trange
from pprint import pprint
import os

import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd

from dataset import NHLDatset
from models import Stat2ELO, OrdinaryLogistic
from utils import process_years
from test import test_monte_carlo

def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_dataset = NHLDatset(args.train_years, args.data_path)
    test_dataset = NHLDatset(args.test_years, args.data_path)

    train_dataloader = DataLoader(
        train_dataset, batch_size=min(args.bs, len(train_dataset)), shuffle=True, drop_last=True, num_workers=8
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=len(test_dataset), shuffle=False, num_workers=8
    )

    model = Stat2ELO(args.input_dim, args.num_layers, args.hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(len(train_dataset) // min(args.bs, len(train_dataset)) * args.n_epoch))
    loss_fn = nn.BCELoss()

    model.to(device)

    print('Start training')
    train_losses   = []
    train_accuracy = []
    test_losses    = []
    test_accuracy  = []
    for i in range(args.n_epoch):
        pbar_train = tqdm(train_dataloader, miniters=1)
        train_losses.append([])
        train_accuracy.append([])
        model.train()
        for (teamA_stats, teamB_stats, teamA_won) in pbar_train:
            teamA_stats, teamB_stats, teamA_won = teamA_stats.to(device), teamB_stats.to(device), teamA_won.to(device)
            if np.random.rand() < 0.5:
                preds  = model.probs(teamA_stats, teamB_stats)
                target = teamA_won
            else:
                preds  = model.probs(teamB_stats, teamA_stats)
                target = 1 - teamA_won
            loss = loss_fn(preds, target)

            (loss + (args.regular_weight * sum(p.abs().sum() for p in model.parameters()) if args.regularize else 0)).backward()
            optimizer.step()
            lr_scheduler.step()
            model.zero_grad()

            train_losses[-1].append(loss.item())
            train_accuracy[-1].append((((preds >= 0.5) == target).sum() / target.shape[0]).item())
        print(f'[Epoch {i+1}/{args.n_epoch}]: Training loss = {sum(train_losses[-1]) / len(train_losses[-1]):.04f}, Training accuracy = {sum(train_accuracy[-1]) / len(train_accuracy[-1]):.03f}')

        model.eval()
        pbar_test = tqdm(test_dataloader, miniters=1)
        test_losses.append([])
        test_accuracy.append([])
        for (teamA_stats, teamB_stats, teamA_won) in pbar_test:
            teamA_stats, teamB_stats, teamA_won = teamA_stats.to(device), teamB_stats.to(device), teamA_won.to(device)
            if np.random.rand() < 0.5:
                preds  = model.probs(teamA_stats, teamB_stats)
                target = teamA_won
            else:
                preds  = model.probs(teamB_stats, teamA_stats)
                target = 1 - teamA_won
            loss = loss_fn(preds, target)

            test_losses[-1].append(loss.item())
            test_accuracy[-1].append((((preds >= 0.5) == target).sum() / target.shape[0]).item())
        print(f'[Epoch {i+1}/{args.n_epoch}]: Testing loss = {sum(test_losses[-1]) / len(test_losses[-1]):.04f}, Testing accuracy = {sum(test_accuracy[-1]) / len(test_accuracy[-1]):.03f}')

    torch.save(model.state_dict(), args.save_model_path)

def test(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = Stat2ELO(args.input_dim, args.num_layers, args.hidden_dim)
    model.load_state_dict(torch.load(args.save_model_path, weights_only=True))
    model.to(device)
    all_preds = []
    all_targets = []
    all_log_likelihoods = []
    model.eval()
    print('=' * 50)
    for year in args.test_years:
        test_dataset = NHLDatset([year], args.data_path)

        test_dataloader = DataLoader(
            test_dataset, batch_size=args.bs, shuffle=False, num_workers=8
        )
        pbar_test = tqdm(test_dataloader, miniters=1)
        cur_preds = []
        cur_probs = []
        cur_targets = []
        cur_log_likelihood = 0.
        for (teamA_stats, teamB_stats, teamA_won) in pbar_test:
            teamA_stats, teamB_stats, teamA_won = teamA_stats.to(device), teamB_stats.to(device), teamA_won.to(device)
            if np.random.rand() < 0.5:
                preds  = model.probs(teamA_stats, teamB_stats)
                target = teamA_won
            else:
                preds  = model.probs(teamB_stats, teamA_stats)
                target = 1 - teamA_won
            cur_probs.extend(preds.tolist())
            if args.monte_carlo_eval:
                cur_preds.extend((preds > np.random.rand()).tolist())
            else:
                cur_preds.extend((preds > 0.5).tolist())
            cur_targets.extend(target.tolist())
        for prob, pred, target in zip(cur_probs, cur_preds, cur_targets):
            if pred == target:
                cur_log_likelihood += np.log(prob)
            else:
                cur_log_likelihood += np.log(1 - prob)
        accuracy = accuracy_score(cur_targets, cur_preds)
        conf_matrix = confusion_matrix(cur_targets, cur_preds)
        classification_rep = classification_report(cur_targets, cur_preds, digits=4)
        print(f'Year {year}:')
        print(f"Accuracy: {accuracy}\n")
        print("Confusion Matrix:")
        print(conf_matrix)
        print("\nClassification Report:")
        print(classification_rep)
        print("\nLog-likelihood:")
        print(cur_log_likelihood)
        print('=' * 50)
        all_preds.extend(cur_preds)
        all_targets.extend(cur_targets)
        all_log_likelihoods.append(cur_log_likelihood)
    
    accuracy = accuracy_score(all_targets, all_preds)
    conf_matrix = confusion_matrix(all_targets, all_preds)
    classification_rep = classification_report(all_targets, all_preds, digits=4)
    print(f'Total:')
    print(f"Accuracy: {accuracy}\n")
    print("Confusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    print(classification_rep)
    print("\nLog-likelihood:")
    print(sum(all_log_likelihoods) / len(all_log_likelihoods))
    print('=' * 50)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='data/data.csv', help='Path to the data file.')
    parser.add_argument('--save_model_path', type=str, default='model/model.pth', help='Path to the save the model parameters.')
    parser.add_argument('--regularize', action='store_true', help='Specify to apply L1 regularization.')
    parser.add_argument('--no_train', action='store_true', help='Specify to not run training.')
    parser.add_argument('--no_test', action='store_true', help='Specify to not run training.')

    # Train/test split
    parser.add_argument('--train_years', type=str, default='2006-2020', help='Range of years separated by comma (use dash for ranged). For example, "python main.py --train_years 2006,2007,2015-2019"')
    parser.add_argument('--test_years', type=str, default='2021-2024', help='Range of years separated by comma (use dash for ranged). For example, "python main.py --train_years 2006,2007,2015-2019"')

    # Model hyper-parameters
    parser.add_argument('--input_dim', type=int, default=18, help='Number of dimensions for model input. If there are $k$ stats for both teams, then the value should be $k$.')
    parser.add_argument('--num_layers', type=int, default=1, help='Number of layers for the model.')
    parser.add_argument('--hidden_dim', type=int, default=32, help='Dimension for hidden layers.')

    # Training hyper-parameters
    parser.add_argument('--n_epoch', type=int, default=20, help='Number of epochs to train the model.')
    parser.add_argument('--lr', type=float, default=1e-2, help='Learning rate for training.')
    parser.add_argument('--bs', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--regular_weight', type=float, default=1e-2, help='Weight for L1 regularization.')

    # Evaluation
    parser.add_argument('--monte_carlo_eval', action='store_true', help='Specify to use monte carlo for evaluation.')

    args = parser.parse_args()
    args.train_years = process_years(args.train_years)
    args.test_years = process_years(args.test_years)
    
    if not args.no_train:
        train(args)
    if not args.no_test:
        test(args)
