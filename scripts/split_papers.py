import json
import os
import argparse

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(THIS_DIR, '..', 'data')
DATA_DIR = os.path.abspath(DATA_DIR)


# Split the dataset into 2 categories: with and without rebuttals
def split_dataset(split_name):
    file_name = f'REVIEWS_{split_name}_with_rebuttals.json'
    data_path = os.path.join(DATA_DIR, file_name)

    with open(data_path, 'r') as f:
        data = json.load(f)

    papers_without_rebuttals = []
    papers_with_rebuttals = []

    for paper in data:
        reviews = paper['reviews']
        rebuttal_found = 0
        for review in reviews:
            if len(review['rebuttals']) > 0:
                rebuttal_found = 1

        if not rebuttal_found:
            papers_without_rebuttals.append(paper)
        else:
            papers_with_rebuttals.append(paper)

    print('With Rebuttals: ', len(papers_with_rebuttals))
    print('Without Rebuttals: ', len(papers_without_rebuttals))

    store_path = f'./data/{split_name}'
    if not os.path.exists(store_path):
        os.makedirs(store_path)

    with_rebuttals_path = f'{store_path}/papers_with_rebuttals.json'
    without_rebuttals_path = f'{store_path}/papers_without_rebuttals.json'

    with open(with_rebuttals_path, 'w') as f:
        json.dump(papers_with_rebuttals, f)
    print(f'Saved to {with_rebuttals_path}')

    with open(without_rebuttals_path, 'w') as f:
        json.dump(papers_without_rebuttals, f)
    print(f'Saved to {without_rebuttals_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="train")
    args = parser.parse_args()

    split_name = args.split
    split_dataset(split_name)

