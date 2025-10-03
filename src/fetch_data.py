from nhlpy import NHLClient
import numpy as np
from tqdm import tqdm
import pandas as pd
import argparse
from itertools import chain

from utils import process_years
from game_ids import playoff_game_ids, regular_game_ids

def clean_dicts(dicts):
    for d in dicts:
        for key, value in d.items():
            if d[key] is None:
                value = 0
            d[key] = value
    return dicts

def year2season(year):
    return int(f'{year}{year+1}')

def process_stats_single_year(year, api_client, team_stats, stat_names, rng, game_ids):
    season = year2season(year)
    team_A_stats_list     = []
    team_B_stats_list     = []
    extra_info       = []
    for game_id in tqdm(game_ids[season]):
        game_stat = api_client.game_center.boxscore(game_id)

        # Randomly select one of 'awayTeam' or 'homeTeam' as team A
        # This is to prevent the fact that home team  might have some advantage from affecting the model
        team_A    = 'awayTeam' if rng.random() < 0.5 else 'homeTeam'
        team_B    = 'homeTeam' if team_A == 'awayTeam' else 'awayTeam'
        
        # Get team stats
        team_A_id        = game_stat[team_A]['id']
        team_B_id        = game_stat[team_B]['id']
        team_A_raw_stats = team_stats[year][team_A_id]
        team_B_raw_stats = team_stats[year][team_B_id]

        # Processed stats
        team_A_stats     = []
        team_B_stats     = []
        for stat_name in stat_names:
            if stat_name in team_A_raw_stats:
                team_A_stats.append(team_A_raw_stats[stat_name])
                team_B_stats.append(team_B_raw_stats[stat_name])
            else:
                if stat_name == "goalsDifferential":
                    team_A_stats.append(team_A_raw_stats['goalsForPerGame'] - team_A_raw_stats['goalsAgainstPerGame'])
                    team_B_stats.append(team_B_raw_stats['goalsForPerGame'] - team_B_raw_stats['goalsAgainstPerGame'])
                elif stat_name == "winRate":
                    team_A_stats.append(team_A_raw_stats['wins'] / team_A_raw_stats['gamesPlayed'])
                    team_B_stats.append(team_B_raw_stats['wins'] / team_B_raw_stats['gamesPlayed'])
                elif stat_name == "winRegulationRate":
                    team_A_stats.append(team_A_raw_stats['winsInRegulation'] / team_A_raw_stats['gamesPlayed'])
                    team_B_stats.append(team_B_raw_stats['winsInRegulation'] / team_B_raw_stats['gamesPlayed'])
                elif stat_name == "winOTRate":
                    team_A_stats.append((team_A_raw_stats['wins'] - team_A_raw_stats['winsInShootout'] - team_A_raw_stats['winsInRegulation']) / team_A_raw_stats['gamesPlayed'])
                    team_B_stats.append((team_B_raw_stats['wins'] - team_B_raw_stats['winsInShootout'] - team_B_raw_stats['winsInRegulation']) / team_B_raw_stats['gamesPlayed'])
                elif stat_name == "winShootoutRate":
                    team_A_stats.append(team_A_raw_stats['winsInShootout'] / team_A_raw_stats['gamesPlayed'])
                    team_B_stats.append(team_B_raw_stats['winsInShootout'] / team_B_raw_stats['gamesPlayed'])
                elif stat_name == "loseRate":
                    team_A_stats.append(team_A_raw_stats['losses'] / team_A_raw_stats['gamesPlayed'])
                    team_B_stats.append(team_B_raw_stats['losses'] / team_B_raw_stats['gamesPlayed'])
                elif stat_name == "loseOTRate":
                    team_A_stats.append(team_A_raw_stats['otLosses'] / team_A_raw_stats['gamesPlayed'])
                    team_B_stats.append(team_B_raw_stats['otLosses'] / team_B_raw_stats['gamesPlayed'])
                elif stat_name == "shootPct":
                    team_A_stats.append(team_A_raw_stats['goalsForPerGame'] / team_A_raw_stats['shotsForPerGame'])
                    team_B_stats.append(team_B_raw_stats['goalsForPerGame'] / team_B_raw_stats['shotsForPerGame'])
                elif stat_name == "oppShootPct":
                    team_A_stats.append(team_A_raw_stats['goalsAgainstPerGame'] / team_A_raw_stats['shotsAgainstPerGame'])
                    team_B_stats.append(team_B_raw_stats['goalsAgainstPerGame'] / team_B_raw_stats['shotsAgainstPerGame'])
                else:
                    raise NotImplementedError(f'Method for stat named {stat_name} is not implemented.')

        team_A_stats_list.append(team_A_stats)
        team_B_stats_list.append(team_B_stats)
        
        # [team_A_won, year, game_id, team_A_id, team_B_id]
        extra_info.append([int(game_stat[team_A]['score'] > game_stat[team_B]['score']), year, game_id, team_A_id, team_B_id])
        assert game_stat[team_A]['score'] != game_stat[team_B]['score'], 'Tie found (There shouldn\'t be a tie)'
    return team_A_stats_list, team_B_stats_list, extra_info

def fetch_data(
    years: list[int] = list(range(2006, 2025)), # Years to consider
    result_type: int = 1, # 1: playoff games, 2: regular season games, 3: both
    stat_names: list[str] = [
        "faceoffWinPct", "goalsDifferential", "penaltyKillNetPct", "penaltyKillPct",
        "pointPct", "points", "powerPlayNetPct", "powerPlayPct", "shotsAgainstPerGame",
        "shotsForPerGame", "winRate", "winRegulationRate", "winOTRate", "winShootoutRate",
        "loseRate", "loseOTRate", "shootPct", "oppShootPct"
    ], # Names of stats for API calls & calculations
    rng = np.random.default_rng(777), # rng for random numbers)
):
    api_client          = NHLClient()
    team_A_stats        = [] # Elements: stats (of team A)
    team_B_stats        = [] # Elements: stats (of team B)
    extra_info          = [] # Elements: [team_A_won, year, game_id, team_A_id, team_B_id]

    if args.result_type == 1:
        game_ids = playoff_game_ids
    elif args.result_type == 2:
        game_ids = regular_game_ids
    elif args.result_type == 2:
        game_ids = {}
        for key in playoff_game_ids:
            game_ids = playoff_game_ids[key] + regular_game_ids[key]
    else:
        raise NotImplementedError
    # Get regular season stats
    team_stats   = {year: {ele["teamId"]: ele for ele in clean_dicts(api_client.stats.team_summary(year2season(year), year2season(year), game_type_id=2))} for year in years}
    for year in years:
        print(f'Fetching data from year {year}')
        data = process_stats_single_year(year, api_client, team_stats, stat_names, rng, game_ids)
        team_A_stats += data[0]
        team_B_stats += data[1]
        extra_info += data[2]
    
    team_A_dataframe = pd.DataFrame(team_A_stats, columns=['teamA_' + stat for stat in stat_names])
    team_B_dataframe = pd.DataFrame(team_B_stats, columns=['teamB_' + stat for stat in stat_names])
    extra_info_dataframe = pd.DataFrame(extra_info, columns=['teamA_won', 'year', 'game_id', 'teamA_id', 'teamB_id'])

    return pd.concat([team_A_dataframe, team_B_dataframe, extra_info_dataframe], axis=1)
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--years', type=str, default='2006-2024', help='Range of years separated by comma (use dash for ranged). For example, "python fetch_data.py --years 2006,2007,2015-2019"')
    parser.add_argument('--result_type', type=int, default=1, choices=range(1,4), help='1) Playoffs; 2) Regular Season; 3) Both')
    parser.add_argument('--stat_names', nargs='+', type=str, default=[
        "faceoffWinPct", "goalsDifferential", "penaltyKillNetPct", "penaltyKillPct",
        "pointPct", "points", "powerPlayNetPct", "powerPlayPct", "shotsAgainstPerGame",
        "shotsForPerGame", "winRate", "winRegulationRate", "winOTRate", "winShootoutRate",
        "loseRate", "loseOTRate", "shootPct", "oppShootPct"
    ], help='Name for stats to use, check function fetch_data() in fetch_data.py for more info')
    parser.add_argument('--seed', type=int, default=777, help='Random seed')
    parser.add_argument('--save_path', type=str, default='data/data.csv', help='Path to save the data')
    args = parser.parse_args()

    args.years = process_years(args.years)

    dataset = fetch_data(
        years=args.years,
        stat_names=args.stat_names,
        rng=np.random.default_rng(args.seed)
    )
    dataset.to_csv(args.save_path, index=False)
