import math, random
import pandas as pd
import re
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader


if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device('cpu')
    print("Using CPU")


# BART simulator
COLORS = ["yellow","orange","red"]
COLOR2IDX = {c:i for i,c in enumerate(COLORS)}

rng = np.random.default_rng(0)

def simulate_bart_agent(n_trials=200):



    alpha = rng.uniform(0.0, 0.5)
    beta  = rng.uniform(1.0, 5.0)


    pop_prob = {"yellow":0.10, "orange":0.20, "red":0.35}

    V = 0.0

    colors, actions, rewards, rves, rpes = [], [], [], [], []

    for t in range(n_trials):
        color = rng.choice(COLORS)
        # simple “value → action” mapping: P(bank) = sigmoid(beta * V)
        # center around 0.5 to induce variety
        p_bank = 1/(1+math.exp(-beta*(V-0.5)))
        # 1=bank, 0=inflate
        action = 1 if rng.random() < p_bank else 0


        if action==0:  # inflate: risk of pop
            popped = rng.random() < pop_prob[color]
            reward = 0.0 if popped else rng.uniform(0.4, 1.0)
        else:
            reward = max(0.2, min(1.0, V + rng.normal(0,0.05)))

        # TD update
        rpe = reward - V
        V   = V + alpha * rpe

        colors.append(COLOR2IDX[color]); actions.append(action)
        rewards.append(reward); rves.append(V); rpes.append(rpe)

    obs = {
        "color": np.array(colors, np.int64),
        "action": np.array(actions, np.int64),
        "reward": np.array(rewards, np.float32),
    }
    lat = {
        "rve": np.array(rves, np.float32),
        "rpe": np.array(rpes, np.float32),
    }
    pars = {"alpha":alpha, "beta":beta}
    return obs, lat, pars

def simulate_population(n_agents=5000, n_trials=200):
    obs_list, lat_list = [], []
    for _ in range(n_agents):
        obs, lat, _ = simulate_bart_agent(n_trials)
        obs_list.append(obs); lat_list.append(lat)
    return obs_list, lat_list



class BartSeqDataset(Dataset):
    def __init__(self, obs_list, lat_list):
        self.obs = obs_list       # all observed trial-level sequences (colors, actions, rewards)
        self.lat = lat_list       # the paired latent sequences (RVE, RPE)

    def __len__(self):   # number of agents
        return len(self.obs)

    def __getitem__(self, i):
        # o (observable): {"color": array, "action": array, "reward": array}
        # z (latent): {"rve": array, "rpe": array}
        o, z = self.obs[i], self.lat[i]

        T = len(o["color"])           # number of trails for the agent
        color_oh = np.eye(len(COLORS), dtype=np.float32)[o["color"]]         # (T,3), number of colors = 3
        # whether the agent banked or inflated (0/1)
        action_f = o["action"].astype(np.float32)[:,None]          # (T,1), 0=inflate, 1=bank
        # the reward received on that trial
        reward_f = o["reward"][:,None]          # (T,1)
        x = np.concatenate([color_oh, action_f, reward_f], axis=1)        # (T,5), [yellow, orange, red, action, reward]
        y = np.stack([z["rve"], z["rpe"]], axis=1)       # (T,2), [RVE, RPE]
        # input features (T,5), target values (T,2)
        return torch.tensor(x), torch.tensor(y)


# pad to the longest in a batch, since agents might have different sequence lengths
def collate_padded(batch):

    xs, ys = zip(*batch)
    # number of trials for each agent in batch
    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.int64)
    # maximum sequence length in this batch
    maxT = max(l.item() for l in lengths)
    x_pad = torch.zeros(len(xs), maxT, xs[0].shape[1], dtype=torch.float32)     # input tensor
    y_pad = torch.zeros(len(xs), maxT, ys[0].shape[1], dtype=torch.float32)     # target tensor
    mask  = torch.zeros(len(xs), maxT, dtype=torch.bool)       # Builds a mask, True for real steps, False for padding
    
    for i,(x,y) in enumerate(zip(xs,ys)):
        T = x.shape[0]
        x_pad[i,:T] = x; y_pad[i,:T] = y; mask[i,:T] = True
    return x_pad.to(DEVICE), y_pad.to(DEVICE), mask.to(DEVICE), lengths.to(DEVICE)


class LaseNetSimilar(nn.Module):
    # per-trail feature size; size of the GRU's hidden state per direction (bidirectional); how many values per trail to predict (RVE, RPE)
    def __init__(self, input_dim = 5, hidden = 64, out_dim = 2):
        super().__init__()
        self.bigru = nn.GRU(input_dim, hidden, batch_first=True, bidirectional=True)  # bidirectional GRU
        self.head = nn.Linear(2 * hidden, out_dim)  # predicts [RVE, RPE]

    def forward(self, x, lengths):
        # x: a padded batch of sequences, shape (B, T_max, input_dim); lengths: the true lengths for each sequence, shape (B,) (int64).
        # pack for efficiency (optional, safe to skip in prototype)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.bigru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True)
        yhat = self.head(h)
        return yhat





# training

def train_model(train_loader, val_loader, epochs=10, lr=1e-3, save_path="lasenet_similar.pt"):
    net = LaseNetSimilar().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    mse = nn.MSELoss(reduction='none')
    best_val = float('inf')

    for ep in range(1, epochs+1):
        # Puts the model in training mode
        net.train()
        tr_loss = 0.0
        # x: input sequences, y: true latent sequences, lengths: true sequence lengths

        for x,y,mask,lengths in train_loader:
            opt.zero_grad() # Clear old gradients from the previous batch
            yhat = net(x, lengths) # yhat has shape (B, T, out_dim)
            loss = mse(yhat, y).mean(dim=-1)  # (B,T)
            loss = (loss*mask.float()).sum()/mask.float().sum()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tr_loss += loss.item()
        # val
        net.eval()
        with torch.no_grad():
            val_loss = 0.0
            for x,y,mask,lengths in val_loader:
                yhat = net(x, lengths)
                loss = mse(yhat, y).mean(dim=-1)
                loss = (loss*mask.float()).sum()/mask.float().sum()
                val_loss += loss.item()
        print(f"Epoch {ep:02d} | train {tr_loss/len(train_loader):.4f} | val {val_loss/len(val_loader):.4f}")
        if val_loss < best_val:
            best_val = val_loss
           # torch.save(net.state_dict(), "lasenet_similar.pt")

    return net

obs_list, lat_list = simulate_population(n_agents=5000, n_trials=200)

idx = np.arange(len(obs_list))
np.random.shuffle(idx)
train_idx, val_idx = idx[:4000], idx[4000:]

train_ds = BartSeqDataset([obs_list[i] for i in train_idx],
                          [lat_list[i] for i in train_idx])
val_ds   = BartSeqDataset([obs_list[i] for i in val_idx],
                          [lat_list[i] for i in val_idx])

# define loaders
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  collate_fn=collate_padded)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, collate_fn=collate_padded)

# train and save
net = train_model(train_loader, val_loader, epochs=12, lr=1e-3, save_path="lasenet_similar.pt")


torch.save(net.state_dict(), "lasenet_similar.pt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

net = LaseNetSimilar(input_dim=5, hidden=64, out_dim=2).to(DEVICE)
net.load_state_dict(torch.load("lasenet_similar.pt", map_location=DEVICE))
net.eval()

PATH = "task_data_02_06_2025_19_24_29.xlsx"

COLORS = ["yellow", "orange", "red"]
COLOR2IDX = {c:i for i,c in enumerate(COLORS)}

def normalize_balloon_type_3(s: str) -> str:
    s = str(s).lower().strip()
    if "yellow" in s: return "yellow"
    if "orange" in s: return "orange"
    if "red" in s:    return "red"
    if "gray" in s:   return "gray"
    raise ValueError(f"Unknown balloonType: {s}")

def build_x_real_3colors(path=PATH):
    df = pd.read_excel(path)

    # Drop gray trials so input matches 3-color training
    df["bt_norm"] = df["balloonType"].apply(normalize_balloon_type_3)
    df = df[df["bt_norm"].isin(COLORS)].copy()

    # 1) color one-hot (T,3)
    color_idx = df["bt_norm"].map(COLOR2IDX).to_numpy()
    color_oh  = np.eye(3, dtype=np.float32)[color_idx]

    # 2) action (banked=1, popped=0)  (T,1)
    outcome = df["outcome"].astype(str).str.lower().str.strip()
    action  = (outcome == "banked").astype(np.float32).to_numpy()[:, None]

    # 3) reward (T,1) — scale to 0–1 (recommended)
    reward = df["total reward"].astype(np.float32).to_numpy()
    rmax = np.nanmax(reward)
    reward = (reward / rmax) if (rmax and rmax > 0) else reward
    reward = reward[:, None].astype(np.float32)

    # final X: (T,5)
    x = np.concatenate([color_oh, action, reward], axis=1).astype(np.float32)

    return df, x

df_real, x_real = build_x_real_3colors()
print("Real trials used:", len(df_real), "X shape:", x_real.shape)

x_t = torch.tensor(x_real)[None, ...].to(DEVICE)
lengths = torch.tensor([x_real.shape[0]], dtype=torch.int64)

with torch.no_grad():
    yhat = net(x_t, lengths)[0, :x_real.shape[0]].cpu().numpy()

# If out_dim=2 trained as reward-latents:
RVE_hat = yhat[:, 0]
RPE_hat = yhat[:, 1]

print(RVE_hat[:5], RPE_hat[:5])







bank = (df_real["outcome"].astype(str).str.lower().str.strip() == "banked").astype(int).to_numpy()
infl = df_real["inflationTime(ms)"].astype(float).to_numpy()

rpe_t = RPE_hat[:-1]
bank_t1 = bank[1:]
infl_t1 = infl[1:]

print("corr(RPE_t, bank_t+1):", np.corrcoef(rpe_t, bank_t1)[0,1])
print("corr(RPE_t, inflation_t+1):", np.corrcoef(rpe_t, infl_t1)[0,1])


# positive vs negative PE split
neg_mask = rpe_t < 0
pos_mask = rpe_t >= 0

print("Bank(t+1) after negative PE:", bank_t1[neg_mask].mean())
print("Bank(t+1) after positive PE:", bank_t1[pos_mask].mean())

print("Inflation(t+1) after negative PE:", infl_t1[neg_mask].mean())
print("Inflation(t+1) after positive PE:", infl_t1[pos_mask].mean())



print(np.corrcoef(infl, bank)[0,1])


