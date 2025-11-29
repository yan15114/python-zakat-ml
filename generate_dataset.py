import pandas as pd
import numpy as np

np.random.seed(42)

data = []

for _ in range(200):
    pendapatan = np.random.randint(100000, 5000000)
    tanggungan = np.random.randint(0, 8)
    rumah = np.random.randint(1, 4)
    pekerjaan = np.random.randint(0, 2)

    score = 0
    if pendapatan < 1500000: score += 2
    elif pendapatan < 3000000: score += 1

    if tanggungan >= 5: score += 2
    elif tanggungan >= 3: score += 1

    if rumah == 1: score += 2
    elif rumah == 2: score += 1

    if pekerjaan == 0: score += 1

    label = 1 if score >= 3 else 0

    data.append([pendapatan, tanggungan, rumah, pekerjaan, label])

df = pd.DataFrame(data, columns=["pendapatan", "tanggungan", "rumah", "pekerjaan", "label"])
df.to_csv("mustahik_dummy.csv", index=False)
print("Dataset saved: mustahik_dummy.csv")
