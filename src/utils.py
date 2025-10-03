from itertools import chain
def process_years(years):
    years = years.split(',')
    try:
        for i, y in enumerate(years):
            if '-' in y:
                start, end = years[i].split('-')
                years[i] = list(range(int(start), int(end)+1))
            else:
                years[i] = [int(years[i])]
    except:
        print('Invalid years')
        exit(0)
    return list(chain.from_iterable(years))