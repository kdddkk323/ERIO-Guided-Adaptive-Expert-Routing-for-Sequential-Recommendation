import numpy as np
a = np.load("/home/cy/data/wematr4rec/processed/ml-1m.npz", allow_pickle=True)
t = np.load("/home/cy/data/wematr4rec/processed/ml-1m-ts.npz", allow_pickle=True)
s = [len(x) for x in a["train_seqs"]]
ts = [len(x) for x in t["train_times"]]
print("n_users", len(s), len(ts))
print("mismatches", sum(1 for i in range(len(s)) if s[i] != ts[i]))
for i in range(len(s)):
    if s[i] != ts[i]:
        print("user", i, "seq_len", s[i], "time_len", ts[i])
        break
print("first lens", s[:3], ts[:3])
print("valid_times type", type(t["valid_times"][0]))
