from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class NHLDatset(Dataset):
    def __init__(
        self,
        years: list[int], # list of years
        csv_path: str = './data/data.csv', # Path to file containing data
    ):
        df = pd.read_csv(csv_path)
        df = df[df['year'].isin(years)]
        df = df[df.columns[~df.columns.str.endswith('_id')]]

        self.team_A     = df[df.columns[df.columns.str.startswith('teamA') & ~df.columns.str.endswith('won')]].to_numpy(dtype=np.float32)
        self.team_B     = df[df.columns[df.columns.str.startswith('teamB')]].to_numpy(dtype=np.float32)
        self.team_A_won = df[['teamA_won']].to_numpy(dtype=np.float32)
        assert not np.isnan(self.team_A).any() and not np.isnan(self.team_B).any() and not np.isnan(self.team_A_won).any(), \
                'NaN found'

    def __len__(self):
        assert len(self.team_A) == len(self.team_B) == len(self.team_A_won), 'Inconsistent length'
        return len(self.team_A)
    
    def __getitem__(self, idx):
        return self.team_A[idx], self.team_B[idx], self.team_A_won[idx][0]

# for testing only
if __name__ == '__main__':
    dataset = NHLDatset(list(range(2006, 2025)))
    print(len(dataset))
    for i in range(len(dataset)):
        print(dataset[i])
