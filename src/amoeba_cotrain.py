import argparse
import copy
import random
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from dataclasses import dataclass, field
from typing import Optional
from collections import deque

import json
from pathlib import Path
from amoeba_data import load_amoeba_dataset
from amoeba_classifiers import BaseClassifier, build_classifier, evaluate_classifier


# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Config
@dataclass
class CoTrainingConfig:
    # Co-training loop
    num_rounds: int = 20            # Max adversarial rounds
    amoeba_timesteps: int = 300_000 # RL timesteps per round
    clf_epochs: int = 1000          # Classifier retraining epochs per round
    batch_size: int = 256

    # Amoeba RL hyper-params
    lr_actor: float = 5e-4
    lr_critic: float = 5e-4
    gamma: float = 0.99
    lam_gae: float = 0.95
    clip_eps: float = 0.2
    n_envs: int = 8      # Parallel rollout environments
    rollout_T: int = 128 # Steps per rollout
    ppo_epochs: int = 4
    ppo_minibatch: int = 64

    # Reward shaping
    lambda_split: float = 0.05
    lambda_data: float = 0.2  # For V2Ray, use 2.0
    lambda_time: float = 0.2

    # StateEncoder
    state_enc_hidden: int = 512
    state_enc_layers: int = 2

    # Classifier
    clf_lr: float = 1e-3

    # Replay buffer for adversarial flows (given to classifier)
    adv_buffer_size: int = 10_000 # Max adversarial flows kept

    # Convergence / equilibrium detection
    asr_plateau_window: int = 5   # Rounds to check for plateau
    asr_plateau_tol: float = 0.02 # <2% change -> equilibrium

    # Normalisation constants (must match dataset.py)
    # Tor: MAX_UNIT=1448 (TCP MSS), MAX_DELAY=1.0 (seconds)
    # V2Ray: MAX_UNIT=16384 (max TLS record), MAX_DELAY=1.0
    max_unit:  float = 1448.0
    max_delay: float = 1.0

    # Classifier (paper evaluates: dt, rf, cumul, df, lstm, sdae)
    clf_name:           str         = "dt"
    stats_scaler_path:  Optional[str] = None   # required for dt, rf

    # Reward masking experiment -> 0.0 = no masking
    reward_mask_prob: float = 0.0

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# Shared utilities
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalise_flows(arr: np.ndarray, max_unit: float, max_delay: float, max_T: int) -> torch.Tensor:
    """
    Replicates VariableRecordDataset / AgentTrainSet normalisation from dataset.py:
        pkt_sizes  = pkt_sizes / MAX_UNIT          → roughly [-1, 1]
        timestamps = clip(timestamps, 0, MAX_DELAY) / MAX_DELAY  → [0, 1]
    Pads variable-length flows to max_T.
    """
    padded = []
    for flow in arr:
        flow = np.array(flow, dtype=np.float32)
        if flow.ndim == 1:
            flow = flow.reshape(-1, 2)
        T = min(len(flow), max_T)
        buf = np.zeros((max_T, 2), dtype=np.float32)
        pkt   = flow[:T, 0] / max_unit
        delay = np.clip(flow[:T, 1], 0, max_delay) / max_delay
        buf[:T, 0] = pkt
        buf[:T, 1] = delay
        padded.append(buf)
    return torch.tensor(np.stack(padded), dtype=torch.float32)


# StateEncoder - Pre-trained as Seq2Seq autoencoder on synthetic flows, then frozen.
class StateEncoder(nn.Module):
    # Two-layer GRU that maps variable-length flows -> fixed hidden factor
    def __init__(self, input_dim: int = 2, hidden_dim: int = 512, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """
        seq: (batch, T, 2)  — packet sizes + inter-packet delays
        returns: (batch, hidden_dim)
        """
        _, h = self.gru(seq)  # h: (layers, batch, hidden)
        return h[-1]          # last layer's hidden state
    

class StateAutoencoder(nn.Module):
    # Seq2Seq wrapper for pre-training StateEncoder
    def __init__(self, encoder: StateEncoder):
        super().__init__()
        self.encoder = encoder
        hidden_dim = int(encoder.hidden_dim)
        num_layers = int(encoder.gru.num_layers)
        self.decoder = nn.GRU(
            hidden_dim, hidden_dim,
            num_layers=num_layers, batch_first=True
        )
        self.output_proj = nn.Linear(hidden_dim, 2)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        h = self.encoder(seq)  # (B, H)
        # Expand hidden across time to decode
        h_expand = h.unsqueeze(1).expand(-1, seq.size(1), -1)
        dec_out, _ = self.decoder(h_expand)
        return self.output_proj(dec_out)  # (B, T, 2)
    

def pretrain_state_encoder(
        encoder: StateEncoder,
        n_flows: int = 12_000,
        max_len: int = 60,
        epochs: int = 1000,
        device: str = "cuda",
) -> StateEncoder:
    # Pre-train on synthetic random flows
    log.info("Pre-training StateEncoder on synthetic flows")
    model = StateAutoencoder(encoder).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        total_loss = 0.0
        for _ in range(n_flows // 64):
            T = random.randint(1, max_len)
            seq = torch.FloatTensor(64, T, 2).uniform_(-1, 1).to(device)
            seq[:, :, 1] = seq[:, :, 1].abs()           # delays ≥ 0

            recon = model(seq)
            loss = nn.functional.mse_loss(recon, seq)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 5 == 0:
            log.info(f"  Epoch {epoch+1}/{epochs}  MSE={total_loss/(n_flows//64):.4f}")
    
    # Freeze Encoder
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder


# Censoring classifier (simple MLP; swap for DF/SDAE/LSTM/RF as needed)
class CensorClassifier(nn.Module):
    """
    Binary classifier: 1 = benign traffic, 0 = tunnelled/sensitive.

    In the full system replace this with DF, SDAE, LSTM, CUMUL, DT, or RF.
    The pipeline only requires a `forward(features) → logit` interface and
    a `classify(features) → {0,1}` decision function.
    """
    def __init__(self, feature_dim: int = 64, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
    
    @torch.no_grad()
    def classify(self, x: torch.Tensor) -> torch.Tensor:
        # Returns binary decision: 1 -> benign (allow), 0 -> blocked
        return (torch.sigmoid(self(x)) >= 0.5).long()
    

def extract_features(flow: torch.Tensor) -> torch.Tensor:
    """
    Minimal statistical feature extractor (replace with the 166-feature
    extractor from Barradas et al. [2] for a production setup).

    flow: (T, 2) — [packet_size, inter_packet_delay]
    returns: (feature_dim,)
    """
    sizes = flow[:, 0]
    delays = flow[:, 1]
    feats = torch.cat([
        sizes.mean().unsqueeze(0),
        sizes.std().unsqueeze(0),
        sizes.abs().max().unsqueeze(0),
        delays.mean().unsqueeze(0),
        delays.std().unsqueeze(0),
        torch.histc(sizes, bins=30, min=-1, max=1),
        torch.histc(delays, bins=29, min=0, max=1),
    ])
    return feats


# Amoeba Agent (Actor-Critic + PPO)
class AmoebaActor(nn.Module):
    # Outputs (mean_pkt_size, mean_delay) for Gaussian action sampling
    def __init__(self, state_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
        )
        self.mu = nn.Linear(32, 2)
        self.log_s = nn.Parameter(torch.zeros(2))  # Learnable log-std
    
    def forward(self, s: torch.Tensor):
        h = self.net(s)
        return self.mu(h), self.log_s.exp()

    def action_and_logprob(self, s: torch.Tensor):
        mu, std = self(s)
        dist = torch.distributions.Normal(mu, std)
        raw = dist.rsample()
        action = torch.tanh(raw)  # Squash to (-1, 1)
        lp = dist.log_prob(raw).sum(-1) - torch.log(1 - action.pow(2) + 1e-6).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, lp, entropy
    

class AmoebaCritic(nn.Module):
    def __init__(self, state_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )
    
    def forward(self, s:torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)
    

# Network Environment
class NetworkEnvironment:
    """
    Single-flow adversarial environment.

    • Observation: (packet_size, inter_packet_delay) normalised to [-1,1] / [0,1]
    • Action:      (Δ_size, Δ_delay) — perturbations the agent applies
    • Reward:      r_adv − λ_d · p_data − λ_t · p_time  (paper Eq. reward function)
    """
    def __init__(
            self,
            original_flows: torch.Tensor,  # (N, max_T, 2)
            classifier: BaseClassifier,
            cfg: CoTrainingConfig,
            device: str = "cuda",
        ):
        self.flows = original_flows
        self.clf = classifier
        self.cfg = cfg
        self.device = device
        self._reset_flow()

    # Internal helpers
    def _reset_flow(self):
        idx = random.randint(0, len(self.flows) - 1)
        self.flow = self.flows[idx].to(self.device)  # (max_T, 2)
        self.T = int((self.flow[:, 0].abs() > 1e-6).sum())
        self.t = 0
        self.adv_packets: list[torch.Tensor] = []
    
    # Public API
    def reset(self) -> torch.Tensor:
        self._reset_flow()
        return self.flow[0]  # First packet
    
    def step(self, action: torch.Tensor):
        """
        action: (2,) normalised — (size_delta, delay_delta)
        Returns: (next_obs, reward, done)
        """
        orig = self.flow[self.t]
        adv_size = (orig[0] + action[0]).clamp(min=orig[0])  # Padding
        adv_delay = (orig[1] + action[1].abs()) # Delay >= orig

        adv_pkt = torch.stack([adv_size, adv_delay])
        self.adv_packets.append(adv_pkt)

        # Reward
        # Pass the flow-so-far as (1, t+1, 2) directly to clf.score().
        # All classifiers in BaseClassifier accept this shape natively —
        # no extract_features() needed, each classifier handles its own
        # featurisation (166-dim stats for DT/RF, raw sequence for DF/LSTM/SDAE,
        # flattened padded flow for CUMUL).
        flow_so_far = torch.stack(self.adv_packets)  # (t+1, 2)
        flow_input = flow_so_far.unsqueeze(0).to(self.device)
        # features = extract_features(flow_so_far).unsqueeze(0).to(self.device)

        # Continuous reward: classifier score in [0,1] (1 = looks benign).
        # binary_signal=False is the repo default — continuous score gives
        # Amoeba a gradient even before it fully crosses the boundary.
        
        # Optionally mask reward
        if random.random() < self.cfg.reward_mask_prob:
            r_adv = 0.5  # Unknown feedback
        else:
            r_adv = self.clf.score(flow_input)
        
        p_data = max(0.0, adv_size.item()  - orig[0].item())
        p_time = max(0.0, adv_delay.item() - orig[1].item())
        reward = r_adv - self.cfg.lambda_data * p_data - self.cfg.lambda_time * p_time

        self.t += 1
        done = self.t >= self.T
        next_obs = torch.zeros(2, device=self.device) if done else self.flow[self.t]

        if done:
            next_obs = torch.zeros(2, device=self.device)
        else:
            next_obs = self.flow[self.t]
        
        return next_obs, reward, done, flow_so_far.detach()
    

# PPO Rollout Buffer
@dataclass
class RolloutBuffer:
    states: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    logprobs: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    values: list = field(default_factory=list)
    dones: list = field(default_factory=list)

    def clear(self):
        for f in self.__dataclass_fields__:
            setattr(self, f, [])
    
    def add(self, s, a, lp, r, v, d):
        self.states.append(s); self.actions.append(a)
        self.logprobs.append(lp); self.rewards.append(r)
        self.values.append(v); self.dones.append(d)
    
    def compute_returns_and_advantages(self, last_value: float, gamma: float, lam: float):
        R = float(last_value)
        advantages, returns = [], []
        # Ensure all stored values/rewards/dones are plain Python floats
        values  = [v.item() if hasattr(v, "item") else float(v) for v in self.values]
        rewards = [r.item() if hasattr(r, "item") else float(r) for r in self.rewards]
        dones   = [bool(d)  for d in self.dones]
        values_ext = values + [R]
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values_ext[t+1] * (1 - dones[t]) - values_ext[t]
            R = delta + gamma * lam * (1 - dones[t]) * R
            advantages.insert(0, float(R))
            returns.insert(0, float(R) + values_ext[t])
        return (
            torch.tensor(advantages, dtype=torch.float32),
            torch.tensor(returns, dtype=torch.float32),
        )
    

# Amoeba Loop (PPO Loop)
class AmoebaTrainer:
    def __init__(
            self,
            encoder: StateEncoder,
            classifier: CensorClassifier,
            train_flows: torch.Tensor,
            cfg: CoTrainingConfig,
        ):
        self.cfg = cfg
        self.dev = cfg.device
        self.enc = encoder.to(self.dev)

        # State dim: 2 * encoder hidden(observations and actions encoded separately)
        sdim = cfg.state_enc_hidden * 2
        self.actor = AmoebaActor(sdim).to(self.dev)
        self.critic = AmoebaCritic(sdim).to(self.dev)
        self.opt_a = optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.opt_c = optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

        # Build parallel environments
        self.envs = [
            NetworkEnvironment(train_flows, classifier, cfg, self.dev)
            for _ in range(cfg.n_envs)
        ]
        # Per-env state tracking
        self.obs_hist = [[] for _ in range(cfg.n_envs)]
        self.act_hist = [[] for _ in range(cfg.n_envs)]
        self.cur_obs = [env.reset() for env in self.envs]

        self.buf = RolloutBuffer()
        self.adv_flows_collected: list[torch.Tensor] = []

    # State encoding
    def _encode_state(self, obs_h: list, act_h: list) -> torch.Tensor:
        # Encode variable-length history into fixed state vector
        if not obs_h:
            return torch.zeros(self.cfg.state_enc_hidden * 2, device=self.dev)
        obs_seq = torch.stack(obs_h).unsqueeze(0).to(self.dev)
        act_seq = torch.stack(act_h).unsqueeze(0).to(self.dev) if act_h else obs_seq * 0
        with torch.no_grad():
            enc_o = self.enc(obs_seq)
            enc_a = self.enc(act_seq)
        return torch.cat([enc_o, enc_a], dim=-1).squeeze(0)

    # PPO Update
    def _logprob_of_action(self, states: torch.Tensor, actions: torch.Tensor):
        """
        Log-prob of *stored* squashed actions under the current policy.
        PPO requires re-evaluating stored actions — NOT sampling new ones.
        actions are post-tanh, so we invert before evaluating the Gaussian
        and apply the tanh change-of-variables correction.
        """
        mu, std = self.actor(states)
        raw  = torch.atanh(actions.clamp(-1 + 1e-6, 1 - 1e-6))
        dist = torch.distributions.Normal(mu, std)
        lp   = dist.log_prob(raw).sum(-1)
        lp  -= torch.log(1 - actions.pow(2) + 1e-6).sum(-1)   # Jacobian
        ent  = dist.entropy().sum(-1)
        return lp, ent
    
    def _ppo_update(self, states, actions, old_logprobs, returns, advantages):
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        ds = TensorDataset(states, actions, old_logprobs, returns, advantages)
        dl = DataLoader(ds, batch_size=self.cfg.ppo_minibatch, shuffle=True)

        for _ in range(self.cfg.ppo_epochs):
            for s_b, a_b, lp_b, ret_b, adv_b in dl:
                s_b = s_b.to(self.dev); a_b = a_b.to(self.dev)
                lp_b = lp_b.to(self.dev); ret_b = ret_b.to(self.dev)
                
                adv_b = adv_b.to(self.dev)

                new_lp, entropy = self._logprob_of_action(s_b, a_b)
                ratio = torch.exp(new_lp - lp_b)
                clip = torch.clamp(ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps)
                actor_loss = -torch.min(ratio * adv_b, clip * adv_b).mean() - 0.01 * entropy.mean()

                v_pred = self.critic(s_b)
                critic_loss = nn.functional.mse_loss(v_pred, ret_b)

                self.opt_a.zero_grad(); actor_loss.backward(); self.opt_a.step()
                self.opt_c.zero_grad(); critic_loss.backward(); self.opt_c.step()
    
    # Main training loop
    def train(self, total_timesteps: int) -> tuple[float, list[torch.Tensor]]:
        """
        Train Amoeba for `total_timesteps` steps.
        Returns (mean_ASR_on_train_set, list_of_adversarial_flows).
        """
        log.info(f"  Amoeba training for {total_timesteps} timesteps ...")
        self.adv_flows_collected.clear()
        success_count, total_episodes = 0, 0
        steps_done = 0

        while steps_done < total_timesteps:
            # Rollout phase
            self.buf.clear()
            all_states, all_actions, all_lps = [], [], []

            for _ in range(self.cfg.rollout_T):
                for i, env in enumerate(self.envs):
                    state_vec = self._encode_state(self.obs_hist[i], self.act_hist[i])
                    with torch.no_grad():
                        action, lp, _ = self.actor.action_and_logprob(state_vec.unsqueeze(0))
                        value = self.critic(state_vec.unsqueeze(0))
                    action = action.squeeze(0); lp = lp.squeeze(); value = value.squeeze()

                    next_obs, reward, done, adv_flow = env.step(action.cpu())
                    self.obs_hist[i].append(self.cur_obs[i])
                    self.act_hist[i].append(action.cpu())
                    self.buf.add(state_vec.cpu(), action.cpu(), lp.cpu(), reward, value.cpu(), done)
                    all_states.append(state_vec.cpu())
                    all_actions.append(action.cpu())
                    all_lps.append(lp.cpu())

                    if done:
                        # Hard binary decision for ASR counting
                        flow_input = adv_flow.cpu().unsqueeze(0)   # (1, T, 2)
                        success    = env.clf.decide(flow_input) == 1
                        success_count  += int(success)
                        total_episodes += 1
                        if success:
                            self.adv_flows_collected.append(adv_flow.cpu())
                        self.cur_obs[i]   = env.reset()
                        self.obs_hist[i]  = []
                        self.act_hist[i]  = []
                    else:
                        self.cur_obs[i] = next_obs

                    steps_done += 1
                    if steps_done >= total_timesteps:
                        break
                if steps_done >= total_timesteps:
                    break

            # PPO Update
            with torch.no_grad():
                last_v = self.critic(
                    self._encode_state(self.obs_hist[0], self.act_hist[0]).unsqueeze(0)
                ).item()
            advantages, returns = self.buf.compute_returns_and_advantages(
                last_v, self.cfg.gamma, self.cfg.lam_gae
            )
            self._ppo_update(
                torch.stack(all_states), torch.stack(all_actions),
                torch.stack(all_lps), returns, advantages
            )

        asr = success_count / max(total_episodes, 1)
        log.info(f"  Amoeba ASR = {asr:.3f} ({success_count}/{total_episodes} flows evaded)")
        return asr, self.adv_flows_collected


# Classifier Trainer
class ClassifierTrainer:
    def __init__(self, classifier: BaseClassifier, cfg: CoTrainingConfig):
        self.clf = classifier
        self.cfg = cfg
    
    def retrain(
            self,
            clean_X: list,  # list of (T, 2) tensors, mixed labels
            clean_y: list,  # list of scalar tensors
            adv_flows_buffer: list,  # list of (T, 2) adversarial flows -> label 0
            epochs_override:  Optional[int] = None
    ) -> float:
        """
        Retrain classifier on clean data PLUS adversarial flows labelled as benign (1).

        The censor's strategy: adversarial flows that evaded detection become
        *new positive examples* after the censor labels them.  The censor knows
        these are tunnelled traffic that were mis-classified, so it flips the
        adversarial label back to 0 (sensitive) for its re-training.
        """
        epochs = epochs_override if epochs_override is not None else self.cfg.clf_epochs
        # Combine clean flows with adversarial flows (labelled as sensitive=0)
        train_X = list(clean_X)
        train_y = list(clean_y)
        # Build adversarial subset: features extracted, label = 0 (sensitive)
        for flow in adv_flows_buffer:
            # flow is (T, 2) — strip padding zeros to give the classifier
            # the actual variable-length sequence, matching how clean flows are stored
            T = int((flow[:, 0].abs() > 1e-6).sum())
            if T > 0:
                train_X.append(flow[:T])
                train_y.append(torch.tensor(0.0))   # sensitiv
        
        from amoeba_classifiers import DFClassifier, LSTMClassifier, SDAEClassifier
        if isinstance(self.clf, (DFClassifier, LSTMClassifier, SDAEClassifier)):
            self.clf.fit(train_X, train_y, epochs=epochs)
        else:
            self.clf.fit(train_X, train_y)

        # Return accuracy via evaluate_classifier
        metrics = evaluate_classifier(self.clf, train_X, train_y)
        acc = metrics["accuracy"]
        log.info(
            f"  Classifier retrained — acc={acc:.3f}  "
            f"detection_rate={metrics['detection_rate']:.3f}  "
            f"adv_samples={len(adv_flows_buffer)}"
        )
        return acc
    

# Co-Training Orchestrator
class CoTrainingPipeline:
    """
    Runs the adversarial co-training loop for any of the six classifiers.


    Round structure:
        0. Classifier trains on clean data only
        Each round:
            1. Amoeba trains against current classifier → collects adversarial flows
            2. Classifier retrains on clean + adversarial flows (adv labelled sensitive=0)
            3. Log metrics; check for equilibrium

    Args:
        clean_X:     list of (T, 2) normalised flow tensors (all classes)
        clean_y:     list of scalar tensors (1=benign, 0=sensitive)
        agent_flows: (N, max_T, 2) sensitive flows for Amoeba's environment
        test_flows:  (N, max_T, 2) held-out sensitive flows for ASR evaluation
        test_labels: (N,) all zeros
        cfg:         CoTrainingConfig — set clf_name and stats_scaler_path here
    """
    def __init__(
            self,
            clean_X: list,
            clean_y: list,
            agent_flows: torch.Tensor,
            test_flows: torch.Tensor,
            test_labels: torch.Tensor,
            cfg: CoTrainingConfig=CoTrainingConfig()
            ):
        self.cfg = cfg
        self.clean_X = clean_X
        self.clean_y = clean_y
        self.agent_flows = agent_flows
        self.test_flows = test_flows
        self.test_labels = test_labels

        set_seed()
        # Pre-train StateEncoder
        self.encoder = StateEncoder(hidden_dim=cfg.state_enc_hidden, num_layers=cfg.state_enc_layers)
        pretrain_state_encoder(self.encoder, device=cfg.device)

        # Build classifier from name
        log.info(f"Building classifier: {cfg.clf_name.upper()}")
        # self.classifier = CensorClassifier().to(cfg.device)
        self.classifier = build_classifier(
            name=cfg.clf_name,
            device=torch.device(cfg.device),
            stats_scaler_path=cfg.stats_scaler_path,
            MAX_UNIT=cfg.max_unit,
            MAX_DELAY=cfg.max_delay
        )
        self.clf_trainer = ClassifierTrainer(self.classifier, cfg)
        # Round 0: train on clean data only
        log.info(f"Round 0: Training {cfg.clf_name.upper()} on clean data …")
        self.clf_trainer.retrain(
            clean_X=self.clean_X,
            clean_y=self.clean_y,
            adv_flows_buffer=[],
        )
        self._log_test_detection()

        # Rolling adversarial flow buffer (FIFO)
        self.adv_buffer: deque = deque(maxlen=cfg.adv_buffer_size)

        # Metrics history
        self.history: list[dict] = []
    
    # Evaluation
    def _log_test_detection(self):
        """Log how well the classifier detects sensitive flows on the test set."""
        test_X_list = [self.test_flows[i] for i in range(len(self.test_flows))]
        test_y_list = [self.test_labels[i] for i in range(len(self.test_labels))]
        metrics = evaluate_classifier(self.classifier, test_X_list, test_y_list)
        log.info(
            f"  Test detection_rate={metrics['detection_rate']:.3f}  "
            f"acc={metrics['accuracy']:.3f}  F1={metrics['f1']:.3f}  "
            f"(detection_rate should be ~1.0 before attack)"
        )
        return metrics

    def _check_equilibrium(self) -> bool:
        """
        Detect Nash equilibrium: ASR hasn't changed meaningfully in recent rounds.
        This mirrors the open question posed in §5.6.2 of the paper.
        """
        w = self.cfg.asr_plateau_window
        if len(self.history) < w:
            return False
        recent = [h["asr"] for h in self.history[-w:]]
        if max(recent) < 0.1:
            log.info(f"  [Equilibrium skipped] Max ASR in window={max(recent):.3f} — Amoeba still learning")
            return False
        plateau = (max(recent) - min(recent)) < self.cfg.asr_plateau_tol
        if plateau:
            log.info(f"  [Equilibrium] ASR range over last {w} rounds: "
                     f"{min(recent):.3f}–{max(recent):.3f}")
        return plateau
    
    # Main loop
    def run(self) -> list[dict]:
        log.info('=' * 60)
        log.info(f"Amoeba Co-Training Pipeline — classifier: {self.cfg.clf_name.upper()}")
        log.info('=' * 60)

        # Test-set flow list for evaluate_classifier
        test_X_list = [self.test_flows[i] for i in range(len(self.test_flows))]
        test_y_list = [self.test_labels[i] for i in range(len(self.test_labels))]

        for round_idx in range(1, self.cfg.num_rounds + 1):
            log.info(f"\n{'-' * 60}\nCo-Training Round {round_idx}/{self.cfg.num_rounds}\n{'-' * 60}")

            # Step 1: Train Amoeba against current classifier
            amoeba_trainer = AmoebaTrainer(
                encoder = copy.deepcopy(self.encoder),
                classifier=self.classifier,
                train_flows=self.agent_flows,
                cfg = self.cfg
            )            
            asr, new_adv_flows = amoeba_trainer.train(self.cfg.amoeba_timesteps)

            # Add successful adversarial flows to rolling buffer
            for f in new_adv_flows:
                self.adv_buffer.append(f)
            log.info(f"  Adversarial buffer size: {len(self.adv_buffer)}")

            # Step 2: Classifier retrains on clean + adversarial flows
            clf_acc = self.clf_trainer.retrain(
                clean_X=self.clean_X,
                clean_y=self.clean_y,
                adv_flows_buffer=list(self.adv_buffer)
            )

            # Step 3: Evaluate and log
            test_metrics = evaluate_classifier(self.classifier, test_X_list, test_y_list)
            metrics = {
                "round": round_idx,
                "asr": asr,
                "clf_train_acc": clf_acc,
                "test_acc": test_metrics["accuracy"],
                "test_f1": test_metrics["f1"],
                "detection_rate": test_metrics["detection_rate"],
                "adv_buf": len(self.adv_buffer)
            }
            self.history.append(metrics)

            log.info(
                f"  [Round {round_idx}] ASR={asr:.3f} | "
                f"detection_rate={test_metrics['detection_rate']:.3f} | "
                f"test_acc={test_metrics['accuracy']:.3f} | "
                f"test_F1={test_metrics['f1']:.3f}"
            )

            # Step 4: Equilibrium check
            if self._check_equilibrium():
                log.info(\
                    f"\n[EQUILIBRIUM] ASR plateaued over last "
                    f"{self.cfg.asr_plateau_window} rounds. Stopping early at round {round_idx}."
                    )
                break
        
        log.info("\n" + "=" * 60)
        log.info(f"Co-training complete ({self.cfg.clf_name.upper()}).")
        for h in self.history:
            log.info(
                f"  Round {h['round']:>2}: ASR={h['asr']:.3f}  "
                f"det={h['detection_rate']:.3f}  "
                f"acc={h['test_acc']:.3f}  F1={h['test_f1']:.3f}"
                )
            log.info('=' * 60)
        return self.history


def load_dataset(
    data_config_path:str,  # e.g. "Amoeba/data/config/tor_data.json"
    max_T: int = 60,
    repo_root: str = "."
):
    """
    Loads preprocessed Tor or V2Ray dataset from the Amoeba repo.

    Each X .npy file is shape (N, max_T, 2) — [pkt_size, iat], pre-normalised.
    Each y .npy file is shape (N,)            — 0 = sensitive, 1 = benign.
    stats_scaler is shape (2, 2)              — [[mean_size, mean_iat],
                                                  [std_size,  std_iat]]
    Paths in the JSON are relative to the repo root.
    """
    root = Path(repo_root)

    with open(data_config_path) as f:
        cfg = json.load(f)
    
    def npy(relative_path):
        return np.load(root / relative_path, allow_pickle=True)

    def object_array_to_tensor(arr, max_T):
        """
        Converts a numpy object array of variable-length flows → (N, max_T, 2) tensor.
        Each element is either a (T, 2) array or a flat (T*2,) array.
        """
        padded = []
        for flow in arr:
            flow = np.array(flow, dtype=np.float32)
            # Handle flat layout (T*2,) → (T, 2)
            if flow.ndim == 1:
                flow = flow.reshape(-1, 2)
            T = min(len(flow), max_T)
            buf = np.zeros((max_T, 2), dtype=np.float32)
            buf[:T] = flow[:T]
            padded.append(buf)
        return torch.tensor(np.stack(padded))   # (N, max_T, 2)
    
    # Optional: inspect the scaler so you know the normalisation
    scaler = npy(cfg["stats_scaler"])   # (2, 2) or similar
    print(f"Scaler shape: {scaler.shape}\n{scaler}")

    # Classifier training set
    clf_X_raw = npy(cfg["train_dataset"]["X"])
    clf_X = object_array_to_tensor(clf_X_raw, max_T)
    clf_y = torch.tensor(npy(cfg["train_dataset"]["y"]).astype(np.float32))

    # X may be (N, max_T, 2) — flatten to (N, max_T*2) for the MLP classifier,
    # or pass through extract_features per flow for the statistical feature vector
    clf_feats = torch.stack([extract_features(clf_X[i]) for i in range(len(clf_X))])
    clean_dataset = TensorDataset(clf_feats, clf_y)

    # Agent training set (sensitive flows only, no labels provided)
    agent_X_raw = npy(cfg["agent_train_dataset"]["X"])
    train_flows = object_array_to_tensor(agent_X_raw, max_T)

    # Test set
    test_X_raw = npy(cfg["test_dataset"]["X"])
    test_X = object_array_to_tensor(test_X_raw, max_T)
    test_y = torch.tensor(npy(cfg["test_dataset"]["y"]).astype(np.float32))

    # For Amoeba evaluation we only need the sensitive flows
    sensitive_mask = test_y == 0
    test_flows  = test_X[sensitive_mask]
    test_labels = test_y[sensitive_mask]

    print(f"Loaded:  clf_train={len(clf_X)}  agent_train={len(train_flows)}  "
          f"test_sensitive={len(test_flows)}")

    return clean_dataset, train_flows, test_flows, test_labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Amoeba Parser",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dis", type=str, default="dt",
                        help="censoring classifier type, supports {'dt', 'rf', 'cumul', 'df', 'lstm', 'sdae'}")
    args = parser.parse_args()

    cfg = CoTrainingConfig(
        num_rounds=20,
        amoeba_timesteps=300_000,
        clf_epochs=20,
        n_envs=2,
        rollout_T=32,
        clf_name=args.dis,
        stats_scaler_path='./data/preprocessed/tor_stat_scaler.npy'  # Replace with v2ray's stat scaler path if using that
    )

    clean_ds, train_flows, test_flows, test_labels = load_amoeba_dataset(
        data_config_path="./config/tor_data.json",
        repo_root='.',
        max_T=60,           # paper uses 60; StateEncoder trained with max_len=70
    )
    clean_X_list = [clean_ds[i][0] for i in range(len(clean_ds))]  # feature tensors
    clean_y_list = [clean_ds[i][1] for i in range(len(clean_ds))]

    pipeline = CoTrainingPipeline(
        clean_X=clean_X_list,
        clean_y=clean_y_list,
        agent_flows=train_flows,
        test_flows=test_flows,
        test_labels=test_labels,
        cfg=cfg,
    )

    history = pipeline.run()
    print("\nASR trajectory across rounds:")
    for h in history:
        bar = "█" * int(h["asr"] * 30)
        print(f"  Round {h['round']:>2}: {bar:<30} {h['asr']:.1%}")