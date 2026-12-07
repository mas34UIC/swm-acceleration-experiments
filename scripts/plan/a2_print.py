import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


'''
a3_list = {
    "admitted": [],
    "complete": [],
    "bcost": [],
    "cost": [],
    "var": [],
    "mean": [],
    "gamma": [],
    "var_aa": [],
    "mean_aa": [],
    "gamma_aa": [],
    "action": [],
    "stale": [],
    "kl": []
}
'''

data_path = Path(__file__).with_name("a2_list.json")
with data_path.open("r") as f:
    a2_list = json.load(f)
smean_true = 0.0
smean_false = 0.0
sp50_true = 0.0
sp50_false = 0.0
smax_true = 0.0
smax_false = 0.0
klmean_true = 0.0
klmean_false = 0.0
klp95_true = 0.0
klp95_false = 0.0
true_count = 0
false_count = 0
for i in range(len(a2_list["episode_success"])):
    if a2_list["episode_success"][i]:
        true_count += 1
        smean_true += a2_list["staleness_mean"][i]
        sp50_true += a2_list["staleness_p50"][i]
        smax_true += a2_list["staleness_max"][i]
        klmean_true += a2_list["kl_per_dimension_mean"][i]
        klp95_true += a2_list["kl_per_dimension_mean"][i]
    else:
        false_count += 1
        smean_false += a2_list["staleness_mean"][i]
        sp50_false += a2_list["staleness_p50"][i]
        smax_false += a2_list["staleness_max"][i]
        klmean_false += a2_list["kl_per_dimension_mean"][i]
        klp95_false += a2_list["kl_per_dimension_mean"][i]

print("True:")
print(f"     staleness mean: {smean_true / true_count}")
print(f"     staleness p50 : {sp50_true / true_count}")
print(f"     staleness max : {smax_true / true_count}")
print(f"     kl mean       : {klmean_true / true_count}")
print(f"     kl p95        : {klp95_true / true_count}")

print("\nFalse:")
print(f"     staleness mean: {smean_false / false_count}")
print(f"     staleness p50 : {sp50_false / false_count}")
print(f"     staleness max : {smax_false / false_count}")
print(f"     kl mean       : {klmean_false / false_count}")
print(f"     kl p95        : {klp95_false / false_count}")

