import pandas as pd

fns = [
    'data/data_regular_2006.csv',
    'data/data_regular_2007.csv',
    'data/data_regular_2008.csv',
    'data/data_regular_2009.csv',
    'data/data_regular_2010.csv',
    'data/data_regular_2011.csv',
    'data/data_regular_2012.csv',
    'data/data_regular_2013.csv',
    'data/data_regular_2014.csv',
    'data/data_regular_2015.csv',
    'data/data_regular_2016.csv',
    'data/data_regular_2017.csv',
    'data/data_regular_2018.csv',
    'data/data_regular_2019.csv',
    'data/data_regular_2020.csv',
    'data/data_regular_2021.csv',
    'data/data_regular_2022.csv',
    'data/data_regular_2023.csv',
    'data/data_regular_2024.csv'
]
dfs = [pd.read_csv(fn) for fn in fns]
df = pd.concat(dfs)
# print(df.isnull().any())
df.to_csv('data/data_regular.csv', index=False)