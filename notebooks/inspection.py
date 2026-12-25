import pandas as pd

train = pd.read_csv("dataset/combined_train.csv")

samples = train[train["intent"] == "general_quirky"]

for sentence in samples["sentence"].head(10):
    print(sentence)

    samples = train[train["intent"] == "general_quirky"]

print("Total general_quirky samples:", len(samples))