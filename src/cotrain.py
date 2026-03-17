"""
Co-Training Pipeline: Amoeba vs Neural Classifier (Tor Dataset)
---------------------------------------------------------------
Arms-race loop:
  Round 0: baseline using pre-trained models from saved_models/
  Round 1..N:
    1. Generate adversarial flows using current Amoeba model
    2. Accumulate adversarial flows into classifier training set
    3. Retrain classifier on original + all accumulated adversarial flows
    4. Evaluate hardened classifier (F1, accuracy, per-class recall)
    5. Retrain Amoeba from scratch against hardened classifier
    6. Evaluate new Amoeba (ASR, DO, TO)
    7. Log all metrics

Supports: --clf df | lstm | sdae

See session_notes.txt for design decisions.
"""

import os
import sys
import json
import argparse
import warnings
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from sklearn.metrics import f1_score, accuracy_score, precision_score
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import VariableRecordDataset
from discriminators import DFDiscriminator, LSTMDiscriminator, SDAE
from adversarial_env import AdvEnv
from seq2seq import StateEncoder
from utils import parse_data_config


# ---------------------------------------------------------------------------
# Constants (matching session_notes.txt decisions)
# ---------------------------------------------------------------------------
TIMESTEPS_PER_ROUND = 300_000
MAX_EPISODE_LENGTH  = 60
ENC_DIM             = 256
LAYER_NUM           = 2
MAX_UNIT            = 1448   # Tor
MAX_DELAY           = 1
DATA_PENALTY        = 1.0
TIME_PENALTY        = 2.0
TRUNCATE_PENALTY    = 0.05
ADV_PKT_CLIP        = 1.0
ADV_IAT_CLIP        = 0.005
ACTION_MODE         = "direction_limited"
BINARY_SIGNAL       = False
MASK_RATE           = 0
TRAIN_EPOCHS        = 10
BATCH_SIZE          = 32
LEARNING_RATE_PPO   = 5e-4


# ---------------------------------------------------------------------------
# Discriminator helpers
# ---------------------------------------------------------------------------
def make_discriminator(clf, device):
    if clf == "df":
        return DFDiscriminator(device).to(device)
    elif clf == "lstm":
        return LSTMDiscriminator(device).to(device)
    elif clf == "sdae":
        return SDAE(device).to(device)
    raise ValueError(f"Unknown classifier: {clf}")


def clf_score(discriminator, clf, x):
    """Return the scalar classification score, handling SDAE's tuple output."""
    out = discriminator(x)
    return out[0] if clf == "sdae" else out


# ---------------------------------------------------------------------------
# Dataset for accumulated adversarial flows
# ---------------------------------------------------------------------------
class AccumulatedAdvDataset(Dataset):
    """
    Holds the original clf_train data plus all adversarial flows accumulated
    across rounds. Adversarial flows are labeled 0 (Tor traffic that the
    classifier failed to detect — it needs to learn to catch them).
    """

    def __init__(self, original_x, original_y):
        self.x = list(original_x)
        self.y = list(original_y)

    def add_adv_flows(self, adv_flows, label=0):
        """adv_flows: list of tensors, each shape (seq_len, 2)"""
        for flow in adv_flows:
            self.x.append(flow)
            self.y.append(torch.tensor(float(label)))

    def class_weights(self):
        """
        Returns per-class weights inversely proportional to class frequency,
        so BCE loss treats both classes equally regardless of imbalance.
        weight_c = total_samples / (num_classes * count_c)
        """
        labels = torch.stack(self.y)
        n_total = len(labels)
        n_class0 = (labels == 0).sum().item()
        n_class1 = (labels == 1).sum().item()
        w0 = n_total / (2.0 * max(n_class0, 1))
        w1 = n_total / (2.0 * max(n_class1, 1))
        return w0, w1

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


# ---------------------------------------------------------------------------
# Generate adversarial flows using a trained Amoeba model
# ---------------------------------------------------------------------------
def generate_adv_flows(env, ppo_model, discriminator, clf, num_episodes, device):
    """
    Run the Amoeba agent over num_episodes flows. Collect flows that
    successfully fooled the discriminator (score > 0.5 = classified as non-Tor).
    """
    successful_flows = []
    for _ in range(num_episodes):
        state = env.reset(mode="train")
        while True:
            action, _ = ppo_model.predict(state, deterministic=False)
            state, reward, done, info = env.step(action)
            if done:
                for flow in info["virtual_adv_flows"]:
                    flow_t = flow.view(1, -1, 2)
                    with torch.no_grad():
                        score = clf_score(discriminator, clf, flow_t).cpu().numpy()
                    if score > 0.5:
                        successful_flows.append(flow.cpu())
                break
    return successful_flows


# ---------------------------------------------------------------------------
# Retrain classifier
# ---------------------------------------------------------------------------
def retrain_clf(discriminator, clf, optimizer, dataset, device, num_epochs, writer, round_idx):
    discriminator.train()
    w0, w1 = dataset.class_weights()
    print(f"  Class weights — class0: {w0:.3f}, class1: {w1:.3f}")

    for epoch_i in range(num_epochs):
        epoch_loss = 0
        count = 0
        batch_count = 0
        batch_x = torch.zeros((BATCH_SIZE, MAX_EPISODE_LENGTH, 2), dtype=torch.float32, device=device)
        batch_x_lengths = []
        batch_y = torch.zeros((BATCH_SIZE,), dtype=torch.float32, device=device)
        batch_w = torch.zeros((BATCH_SIZE,), dtype=torch.float32, device=device)

        for x, y in tqdm(DataLoader(dataset, batch_size=1, shuffle=True, drop_last=True),
                         desc=f"  {clf.upper()} retrain epoch {epoch_i+1}/{num_epochs}"):
            x, y = x.to(device), y.to(device)
            x_len = min(x.size(1), MAX_EPISODE_LENGTH)
            batch_x[batch_count, :x_len] = x[0, :x_len]
            batch_x_lengths.append(x_len)
            batch_y[batch_count] = y
            batch_w[batch_count] = w0 if y.item() == 0 else w1
            batch_count += 1
            count += 1

            if batch_count == BATCH_SIZE:
                out = discriminator(batch_x, BATCH_SIZE, batch_x_lengths)
                if clf == "sdae":
                    pred, recon, padded_x = out
                    loss = (F.binary_cross_entropy(pred.view(-1), batch_y.view(-1),
                                                   weight=batch_w, reduction="sum")
                            + F.mse_loss(recon, padded_x, reduction="sum"))
                else:
                    loss = F.binary_cross_entropy(out.view(-1), batch_y.view(-1),
                                                  weight=batch_w, reduction="sum")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                batch_count = 0
                batch_x = torch.zeros((BATCH_SIZE, MAX_EPISODE_LENGTH, 2), dtype=torch.float32, device=device)
                batch_x_lengths = []
                batch_y = torch.zeros((BATCH_SIZE,), dtype=torch.float32, device=device)
                batch_w = torch.zeros((BATCH_SIZE,), dtype=torch.float32, device=device)

        epoch_loss /= max(count, 1)
        writer.add_scalar(f"Round{round_idx}/clf_train_loss", epoch_loss, epoch_i)

    discriminator.eval()


# ---------------------------------------------------------------------------
# Evaluate classifier on a dataset
# ---------------------------------------------------------------------------
def evaluate_clf(discriminator, clf, dataset, device):
    y_pred, y_true = [], []
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=1, shuffle=False):
            x = x.to(device)
            score = clf_score(discriminator, clf, x).cpu().numpy()
            y_pred.append(1 if score > 0.5 else 0)
            y_true.append(int(y.item()))
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    f1  = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    recall_class0 = (y_pred[y_true == 0] == 0).mean() if (y_true == 0).sum() > 0 else 0.0
    recall_class1 = (y_pred[y_true == 1] == 1).mean() if (y_true == 1).sum() > 0 else 0.0
    precision_class0 = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    precision_class1 = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    print(f"  Recall class0 (monitored):   {recall_class0:.3f}")
    print(f"  Recall class1 (unmonitored): {recall_class1:.3f}")
    print(f"  Precision class0:            {precision_class0:.3f}")
    print(f"  Precision class1:            {precision_class1:.3f}")
    return f1, acc, recall_class0, recall_class1, precision_class0, precision_class1


# ---------------------------------------------------------------------------
# Evaluate Amoeba: ASR, completion rate, data overhead, time overhead
# ---------------------------------------------------------------------------
def evaluate_amoeba(env, ppo_model, discriminator, clf, num_episodes, device):
    results, completed = [], 0
    data_oh = time_oh = 0.0

    for _ in range(num_episodes):
        state = env.reset(mode="test")
        while True:
            action, _ = ppo_model.predict(state, deterministic=True)
            state, reward, done, info = env.step(action)
            if done:
                flow_completed = info["completed"]
                completed += flow_completed
                virtual_adv_flows = info["virtual_adv_flows"]

                if flow_completed and len(virtual_adv_flows) > 0:
                    orig = info["original_flow"].cpu().numpy().reshape(-1, 2)
                    concat = torch.cat(virtual_adv_flows, dim=0).cpu().numpy()
                    do = (np.abs(concat[:, 0]).sum() - np.abs(orig[:, 0]).sum()) / (np.abs(concat[:, 0]).sum() + 1e-8)
                    to = (concat[:, 1].sum() - orig[:, 1].sum()) / (concat[:, 1].sum() + 1e-8)
                    data_oh += do
                    time_oh += to

                for flow in virtual_adv_flows:
                    flow_t = flow.view(1, -1, 2)
                    with torch.no_grad():
                        score = clf_score(discriminator, clf, flow_t).cpu().numpy()
                    results.append(score)
                break

    results = np.array(results)
    asr  = float((results > 0.5).sum()) / max(len(results), 1) * 100
    do   = data_oh / max(completed, 1) * 100
    to   = time_oh / max(completed, 1) * 100
    comp = completed / num_episodes * 100
    return asr, comp, do, to


# ---------------------------------------------------------------------------
# Train a fresh Amoeba PPO model
# ---------------------------------------------------------------------------
def train_amoeba(discriminator, state_encoder, data_args, device, log_dir, round_idx,
                 agent_train_dataset=None):
    max_actions = (ADV_PKT_CLIP, ADV_IAT_CLIP)
    env_kwargs = dict(
        discriminator=discriminator,
        state_encoder=state_encoder,
        train_dataset=agent_train_dataset if agent_train_dataset is not None else data_args.agent_train_dataset,
        val_dataset=data_args.val_dataset,
        test_dataset=data_args.test_dataset,
        device=device,
        data_penalty=DATA_PENALTY,
        time_penalty=TIME_PENALTY,
        truncate_penalty=TRUNCATE_PENALTY,
        max_actions=max_actions,
        MAX_DELAY=MAX_DELAY,
        MAX_UNIT=MAX_UNIT,
        binary_signal=BINARY_SIGNAL,
        enc_dim=ENC_DIM,
        mask_rate=MASK_RATE,
        action_mode=ACTION_MODE,
        max_episode_length=MAX_EPISODE_LENGTH - 1,
    )

    single_env = AdvEnv(**env_kwargs)
    vec_env    = make_vec_env(AdvEnv, 8, env_kwargs=env_kwargs)

    policy_kwargs = dict(activation_fn=nn.ReLU, net_arch=[256, 64, 32])
    model = PPO("MlpPolicy", vec_env, verbose=0,
                learning_rate=LEARNING_RATE_PPO,
                policy_kwargs=policy_kwargs,
                n_steps=60)

    round_log_dir = os.path.join(log_dir, f"round_{round_idx}")
    os.makedirs(round_log_dir, exist_ok=True)
    sb3_logger = configure(round_log_dir, ["stdout", "tensorboard"])
    model.set_logger(sb3_logger)
    model.learn(total_timesteps=TIMESTEPS_PER_ROUND)

    return model, single_env


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main(args):
    warnings.filterwarnings("ignore")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Device: {device}  |  Classifier: {args.clf}")

    ROOT = args.ROOT if args.ROOT.endswith("/") else args.ROOT + "/"
    log_dir        = ROOT + f"logs/cotrain_{args.clf}/"
    model_save_dir = ROOT + f"saved_models/cotrain_{args.clf}/"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_save_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir)

    def to_serializable(obj):
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    data_args = parse_data_config(ROOT, ROOT + "config/tor_data.json")

    # Load StateEncoder (frozen throughout)
    state_encoder = StateEncoder(device, state_num=2, num_layers=LAYER_NUM, hidden_size=ENC_DIM)
    state_encoder.load_state_dict(torch.load(ROOT + "saved_models/encoder.pth", map_location=device))
    state_encoder = state_encoder.to(device)
    state_encoder.eval()
    print("StateEncoder loaded.")

    # Original classifier training set
    original_train_dataset = VariableRecordDataset(
        data_args.train_dataset["X"], data_args.train_dataset["y"],
        MAX_UNIT, MAX_DELAY, target=-1
    )
    accumulated_dataset = AccumulatedAdvDataset(original_train_dataset.x, original_train_dataset.y)
    print(f"Original clf_train size: {len(original_train_dataset)}")

    # Subset-training setup: keep full arrays for per-round subsampling
    if args.subset_data:
        original_x_full = list(original_train_dataset.x)
        original_y_full = list(original_train_dataset.y)
        agent_train_X_full = np.load(data_args.agent_train_dataset["X"], allow_pickle=True)
        all_adv_flows = []  # accumulate across rounds; rebuilt into dataset each round
        temp_dir = os.path.join(log_dir, "tmp_subset")
        os.makedirs(temp_dir, exist_ok=True)
        print(f"Subset-data mode ON  |  fractions: {args.data_start_fraction:.2f} → {args.data_end_fraction:.2f}")
        print(f"Agent train pool size: {len(agent_train_X_full)}")

    test_dataset = VariableRecordDataset(
        data_args.test_dataset["X"], data_args.test_dataset["y"],
        MAX_UNIT, MAX_DELAY, target=-1
    )

    results = []
    results_path = log_dir + f"cotrain_{args.clf}_results.json"

    # -----------------------------------------------------------------------
    # Round 0: Baseline
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("ROUND 0: Baseline")
    print("="*60)

    discriminator = make_discriminator(args.clf, device)
    discriminator.load_state_dict(
        torch.load(ROOT + f"saved_models/tor_{args.clf}_dis.pth", map_location=device)
    )
    discriminator.eval()

    clf_f1, clf_acc, clf_recall0, clf_recall1, clf_prec0, clf_prec1 = evaluate_clf(discriminator, args.clf, test_dataset, device)
    print(f"[Round 0] {args.clf.upper()} — F1: {clf_f1:.3f}  Acc: {clf_acc:.3f}  Recall0: {clf_recall0:.3f}  Recall1: {clf_recall1:.3f}  Prec0: {clf_prec0:.3f}  Prec1: {clf_prec1:.3f}")

    ppo_model = PPO.load(ROOT + f"saved_models/tor_{args.clf}_amoeba.zip")
    env_kwargs_base = dict(
        discriminator=discriminator,
        state_encoder=state_encoder,
        train_dataset=data_args.agent_train_dataset,
        val_dataset=data_args.val_dataset,
        test_dataset=data_args.test_dataset,
        device=device,
        max_actions=(ADV_PKT_CLIP, ADV_IAT_CLIP),
        MAX_DELAY=MAX_DELAY,
        MAX_UNIT=MAX_UNIT,
        enc_dim=ENC_DIM,
        action_mode=ACTION_MODE,
        max_episode_length=MAX_EPISODE_LENGTH - 1,
    )
    eval_env = AdvEnv(**env_kwargs_base)

    asr, comp, do, to = evaluate_amoeba(eval_env, ppo_model, discriminator, args.clf, args.eval_episodes, device)
    print(f"[Round 0] Amoeba — ASR: {asr:.1f}%  Comp: {comp:.1f}%  DO: {do:.1f}%  TO: {to:.1f}%")

    results.append({
        "round": 0,
        "clf_train_size": len(accumulated_dataset),
        "clf_f1": clf_f1, "clf_acc": clf_acc,
        "clf_recall_class0": clf_recall0, "clf_recall_class1": clf_recall1,
        "clf_precision_class0": clf_prec0, "clf_precision_class1": clf_prec1,
        "asr": asr, "completion": comp, "do": do, "to": to,
        "new_adv_flows": 0,
    })
    writer.add_scalar("ASR", asr, 0)
    writer.add_scalar("CLF_F1", clf_f1, 0)
    writer.add_scalar("DO", do, 0)
    writer.add_scalar("TO", to, 0)
    with open(results_path, "w") as f:
        json.dump([to_serializable(r) for r in results], f, indent=2)
    print(f"Results saved to {results_path}")

    # -----------------------------------------------------------------------
    # Arms-race rounds
    # -----------------------------------------------------------------------
    for round_idx in range(1, args.num_rounds + 1):
        print("\n" + "="*60)
        print(f"ROUND {round_idx}")
        print("="*60)

        # Step 1: Generate adversarial flows
        print(f"  [Step 1] Generating adversarial flows ({args.adv_gen_episodes} episodes)...")
        gen_env = AdvEnv(**{**env_kwargs_base, "discriminator": discriminator})
        new_adv_flows = generate_adv_flows(
            gen_env, ppo_model, discriminator, args.clf, args.adv_gen_episodes, device
        )
        print(f"  [Step 1] Collected {len(new_adv_flows)} successful adversarial flows.")

        # Step 2: Accumulate
        if args.subset_data:
            # Track all adv flows globally; rebuild dataset from scratch each round
            all_adv_flows.extend(new_adv_flows)

            # Linearly grow the fraction of original data used this round
            fraction = args.data_start_fraction + (
                (args.data_end_fraction - args.data_start_fraction) * round_idx / args.num_rounds
            )
            fraction = min(fraction, 1.0)
            n_orig = len(original_x_full)
            n_subset = max(1, int(n_orig * fraction))
            subset_indices = np.random.choice(n_orig, n_subset, replace=False)
            subset_x = [original_x_full[i] for i in subset_indices]
            subset_y = [original_y_full[i] for i in subset_indices]
            accumulated_dataset = AccumulatedAdvDataset(subset_x, subset_y)
            accumulated_dataset.add_adv_flows(all_adv_flows, label=0)
            print(f"  [Step 2] Subset fraction: {fraction:.2f}  |  orig subset: {n_subset}/{n_orig}  |  adv flows: {len(all_adv_flows)}  |  total: {len(accumulated_dataset)}")

            # Subsample agent training data at the same fraction
            n_agent = len(agent_train_X_full)
            n_agent_subset = max(1, int(n_agent * fraction))
            agent_indices = np.random.choice(n_agent, n_agent_subset, replace=False)
            agent_subset_path = os.path.join(temp_dir, f"agent_train_round{round_idx}.npy")
            np.save(agent_subset_path, agent_train_X_full[agent_indices])
            round_agent_dataset = {"X": agent_subset_path}
            print(f"  [Step 2] Agent train subset: {n_agent_subset}/{n_agent}  saved to {agent_subset_path}")
        else:
            accumulated_dataset.add_adv_flows(new_adv_flows, label=0)
            round_agent_dataset = None
        print(f"  [Step 2] Accumulated clf_train size: {len(accumulated_dataset)}")

        # Step 3: Retrain classifier
        print(f"  [Step 3] Retraining {args.clf.upper()} for {TRAIN_EPOCHS} epochs...")
        discriminator = make_discriminator(args.clf, device)
        clf_optimizer = optim.Adam(discriminator.parameters(), lr=1e-3, weight_decay=1e-4)
        retrain_clf(discriminator, args.clf, clf_optimizer, accumulated_dataset, device, TRAIN_EPOCHS, writer, round_idx)

        clf_save_path = model_save_dir + f"tor_{args.clf}_dis_round{round_idx}.pth"
        torch.save(discriminator.state_dict(), clf_save_path)
        print(f"  [Step 3] Classifier saved to {clf_save_path}")

        # Step 4: Evaluate hardened classifier
        clf_f1, clf_acc, clf_recall0, clf_recall1, clf_prec0, clf_prec1 = evaluate_clf(discriminator, args.clf, test_dataset, device)
        print(f"  [Step 4] Hardened {args.clf.upper()} — F1: {clf_f1:.3f}  Acc: {clf_acc:.3f}  Prec0: {clf_prec0:.3f}  Prec1: {clf_prec1:.3f}")

        asr_old, _, _, _ = evaluate_amoeba(eval_env, ppo_model, discriminator, args.clf, args.eval_episodes, device)
        print(f"  [Step 4] Old Amoeba ASR vs hardened classifier: {asr_old:.1f}%")

        # Step 5: Retrain Amoeba from scratch
        print(f"  [Step 5] Retraining Amoeba from scratch ({TIMESTEPS_PER_ROUND} steps)...")
        ppo_model, new_eval_env = train_amoeba(
            discriminator, state_encoder, data_args, device, log_dir, round_idx,
            agent_train_dataset=round_agent_dataset,
        )
        amoeba_save_path = model_save_dir + f"tor_{args.clf}_amoeba_round{round_idx}.zip"
        ppo_model.save(amoeba_save_path)
        print(f"  [Step 5] Amoeba saved to {amoeba_save_path}")

        eval_env = new_eval_env

        # Step 6: Evaluate new Amoeba
        asr, comp, do, to = evaluate_amoeba(eval_env, ppo_model, discriminator, args.clf, args.eval_episodes, device)
        print(f"  [Step 6] New Amoeba — ASR: {asr:.1f}%  Comp: {comp:.1f}%  DO: {do:.1f}%  TO: {to:.1f}%")

        # Step 7: Log
        results.append({
            "round": round_idx,
            "clf_train_size": len(accumulated_dataset),
            "new_adv_flows": len(new_adv_flows),
            **({"data_fraction": fraction, "original_subset_size": n_subset} if args.subset_data else {}),
            "clf_f1": clf_f1, "clf_acc": clf_acc,
            "clf_recall_class0": clf_recall0, "clf_recall_class1": clf_recall1,
            "clf_precision_class0": clf_prec0, "clf_precision_class1": clf_prec1,
            "asr_old_amoeba": asr_old,
            "asr": asr, "completion": comp, "do": do, "to": to,
        })
        writer.add_scalar("ASR", asr, round_idx)
        writer.add_scalar("ASR_old_amoeba", asr_old, round_idx)
        writer.add_scalar("CLF_F1", clf_f1, round_idx)
        writer.add_scalar("CLF_Recall_class0", clf_recall0, round_idx)
        writer.add_scalar("CLF_Recall_class1", clf_recall1, round_idx)
        writer.add_scalar("CLF_Precision_class0", clf_prec0, round_idx)
        writer.add_scalar("CLF_Precision_class1", clf_prec1, round_idx)
        writer.add_scalar("DO", do, round_idx)
        writer.add_scalar("TO", to, round_idx)
        writer.add_scalar("clf_train_size", len(accumulated_dataset), round_idx)
        writer.flush()

        with open(results_path, "w") as f:
            json.dump([to_serializable(r) for r in results], f, indent=2)
        print(f"  [Step 7] Results saved to {results_path}")

    writer.close()
    print("\nCo-training pipeline complete.")
    print(f"Full results: {results_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Amoeba Co-Training Pipeline")
    parser.add_argument("--ROOT",             type=str,  required=True,  help="Absolute path to Amoeba repo root")
    parser.add_argument("--clf",              type=str,  required=True,  help="Classifier: df | lstm | sdae")
    parser.add_argument("--num_rounds",       type=int,  default=5,      help="Number of co-training rounds")
    parser.add_argument("--eval_episodes",    type=int,  default=500,    help="Episodes for Amoeba evaluation")
    parser.add_argument("--adv_gen_episodes", type=int,  default=1000,   help="Episodes for adversarial flow generation per round")
    parser.add_argument("--subset_data",         action="store_true", help="Incrementally grow original training data fraction each round")
    parser.add_argument("--data_start_fraction", type=float, default=0.2, help="Fraction of original data used in round 1 (subset_data mode)")
    parser.add_argument("--data_end_fraction",   type=float, default=1.0, help="Fraction of original data used in final round (subset_data mode)")
    args = parser.parse_args()
    main(args)
