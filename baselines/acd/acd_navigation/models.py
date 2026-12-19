"""QMIX, independent recurrent Q, and amortized causal discovery modules."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class RecurrentQ(nn.Module):
    def __init__(self, obs_dim, actions, hidden):
        super().__init__(); self.fc = nn.Linear(obs_dim + actions, hidden); self.gru = nn.GRUCell(hidden, hidden); self.out = nn.Linear(hidden, actions); self.hidden = hidden
    def forward(self, obs, last_action, hidden):
        hidden = self.gru(F.relu(self.fc(torch.cat([obs, last_action], -1))), hidden)
        return self.out(hidden), hidden


class QMixer(nn.Module):
    def __init__(self, agents, state_dim, hidden):
        super().__init__(); self.agents = agents; self.hidden = hidden; self.hyper_w1 = nn.Linear(state_dim, agents * hidden); self.hyper_b1 = nn.Linear(state_dim, hidden); self.hyper_w2 = nn.Linear(state_dim, hidden); self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, agent_q, state):
        b, t, _ = agent_q.shape; flat = state.reshape(b * t, -1); q = agent_q.reshape(b * t, 1, self.agents)
        w1 = self.hyper_w1(flat).abs().view(-1, self.agents, self.hidden); b1 = self.hyper_b1(flat).view(-1, 1, self.hidden)
        h = F.elu(torch.bmm(q, w1) + b1); w2 = self.hyper_w2(flat).abs().view(-1, self.hidden, 1); b2 = self.hyper_b2(flat).view(-1, 1, 1)
        return (torch.bmm(h, w2) + b2).view(b, t, 1)


class ACDModel(nn.Module):
    """NRI/ACD-style pairwise encoder plus recurrent next-step decoder."""
    def __init__(self, nodes, dims, hidden, decoder_hidden):
        super().__init__(); self.nodes = nodes; self.dims = dims
        self.node_encoder = nn.Sequential(nn.Linear(dims, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.edge_encoder = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        self.decoder = nn.GRUCell(dims * 2, decoder_hidden); self.predict = nn.Linear(decoder_hidden, dims)
    def edge_logits(self, data):
        # data [B,V,T,D]; summarize trajectories before ordered pair scoring.
        node = self.node_encoder(data.mean(2)); sender = node[:, :, None, :].expand(-1, -1, self.nodes, -1); receiver = node[:, None, :, :].expand(-1, self.nodes, -1, -1)
        logits = self.edge_encoder(torch.cat([sender, receiver], -1)); eye = torch.eye(self.nodes, device=data.device, dtype=torch.bool)[None]
        logits = logits.masked_fill(eye[..., None], 0.0); return logits
    def forward(self, data, temperature=0.5, hard=False):
        logits = self.edge_logits(data); probs = F.gumbel_softmax(logits, tau=temperature, hard=hard, dim=-1)[..., 1]
        probs = probs * (1 - torch.eye(self.nodes, device=data.device)[None])
        hidden = data.new_zeros(data.shape[0] * self.nodes, self.decoder.hidden_size); predictions = []
        for t in range(data.shape[2] - 1):
            current = data[:, :, t]
            # ``probs[sender, receiver]`` is directional. Each receiver gets
            # the weighted values of its incoming senders.
            incoming = probs.transpose(1, 2)
            messages = torch.bmm(incoming, current) / incoming.sum(-1, keepdim=True).clamp_min(1.0)
            hidden = self.decoder(torch.cat([current, messages], -1).reshape(-1, self.dims * 2), hidden)
            predictions.append(self.predict(hidden).view(data.shape[0], self.nodes, self.dims))
        return torch.stack(predictions, 2), logits
    @torch.no_grad()
    def causal_gate(self, data):
        probabilities = self.edge_logits(data).softmax(-1)[..., 1]
        # row: observation node / sender; column: reward node / receiver.
        return (probabilities[:, : self.nodes - 1, self.nodes - 1] >= 0.5).float(), probabilities[:, : self.nodes - 1, self.nodes - 1]
