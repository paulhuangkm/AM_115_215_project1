import torch
from torch import nn
import math

class Stat2ELO(nn.Module):

    def __init__(self, input_dim=18, num_layers=1, hidden_dim=32):
        super(Stat2ELO, self).__init__()
        if num_layers == 1:
            self.layers = nn.ModuleList([nn.Linear(input_dim, 1)])
        else:
            self.layers = [nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())]
            for _ in range(num_layers - 2):
                self.layers.append(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU()))
            self.layers.append(nn.Linear(hidden_dim, 1))
            self.layers = nn.ModuleList(self.layers)

    def load_checkpoint(self, path):
        model.load_state_dict(torch.load(path, weights_only=True))

    # Predict scores for a single team
    def forward(self, x):
        for l in self.layers:
            residual = x
            x = l(x)
            if x.shape == residual.shape:
                x = (x + residual) / math.sqrt(2)
        return x

    # Predict probability of A winning against B
    def probs(self, a, b):
        return (1 / (1 + torch.exp(self(b) - self(a)))).squeeze(-1)
    
class OrdinaryLogistic(nn.Module):


    def __init__(self, input_dim=18, num_layers=1, hidden_dim=32):
        super(OrdinaryLogistic, self).__init__()
        if num_layers == 1:
            self.layers = nn.ModuleList([nn.Linear(input_dim * 2, 1), nn.Sigmoid()])
        else:
            self.layers = [nn.Sequential(nn.Linear(input_dim * 2, hidden_dim), nn.ReLU())]
            for _ in range(num_layers - 2):
                self.layers.append(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU()))
            self.layers.append(nn.Linear(hidden_dim, 1))
            self.layers = nn.ModuleList(self.layers)

    # Predict scores for a single team
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x
    
    # Predict probability of A winning against B
    def probs(self, a, b):
        return self(torch.cat([a, b], dim=1)).squeeze(-1)

if __name__ == '__main__':
    model = Stat2ELO(18, 1)
    output = model(torch.randn(10, 18))
    print(output.shape)
    print(output)
    output = model.probs(torch.randn(10, 18), torch.randn(10, 18))
    print(output.shape)
    print(output)

    model = Stat2ELO(18, 4, 4)
    output = model(torch.randn(4, 18))
    print(output.shape)
    print(output)
    output = model.probs(torch.randn(4, 18), torch.randn(4, 18))
    print(output.shape)
    print(output)
