import pandas as pd

# Read Tamil dataset
ta = pd.read_json("dataset/raw/1.0/data/ta-IN.jsonl", lines=True)

# Read English dataset
en = pd.read_json("dataset/raw/1.0/data/en-US.jsonl", lines=True)

# Select training data
ta_train = ta[ta["partition"] == "train"]
en_train = en[en["partition"] == "train"]

# Combine both languages
combined = pd.concat([ta_train, en_train], ignore_index=True)

print("Total training samples:", len(combined))
print("Total intent classes:", combined["intent"].nunique())
#input x =utt ,output y=intent

X = combined["utt"]
y = combined["intent"]


#store in csv format x,y

data = pd.DataFrame({
    "sentence": X,
    "intent": y
})

data.to_csv(
    "dataset/combined_train.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Dataset saved successfully!")



#valitation and test data to csv
# Select validation data
ta_val = ta[ta["partition"] == "dev"]
en_val = en[en["partition"] == "dev"]

# Combine validation data
val = pd.concat([ta_val, en_val], ignore_index=True)

# Select test data
ta_test = ta[ta["partition"] == "test"]
en_test = en[en["partition"] == "test"]

# Combine test data
test = pd.concat([ta_test, en_test], ignore_index=True)

# Save validation and test datasets
val[["utt", "intent"]].rename(
    columns={"utt": "sentence"}
).to_csv("dataset/combined_validation.csv", index=False, encoding="utf-8-sig")

test[["utt", "intent"]].rename(
    columns={"utt": "sentence"}
).to_csv("dataset/combined_test.csv", index=False, encoding="utf-8-sig")

print("Validation samples:", len(val))
print("Test samples:", len(test))
print("Validation and test datasets saved!")


