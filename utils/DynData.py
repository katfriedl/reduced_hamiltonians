import numpy as np
import torch
from torch.utils.data import Dataset


class DynDataset(Dataset):
    """
    Loads trajectories (t, q, p, tau) of recordings n_rec=[from, to] and samples every n_delta_t-th timestep.
    """
    def __init__(self, n_dof, file_path, n_rec, sampling_mode='random', n_samples=300, n_delta_t=1, dtype=torch.float32, device=None):
        self.n_dof = n_dof
        self.sampling_mode = sampling_mode
        self.n_samples = n_samples
        self.n_delta_t = n_delta_t
        self.dtype = dtype
        self.device = device

        data = np.load(file_path)
        self.no_recs = n_rec[1] - n_rec[0] + 1
        recs = slice(n_rec[0], n_rec[1] + 1)
        steps = slice(0, None, n_delta_t)

        self.t = torch.tensor(data['t'][recs, steps], dtype=dtype, device=device)
        self.q = torch.tensor(data['q'][recs, steps], dtype=dtype, device=device)
        self.p = torch.tensor(data['p'][recs, steps], dtype=dtype, device=device)
        self.u = torch.tensor(data['tau'][recs, steps], dtype=dtype, device=device)

        self.n_total_datapoints = self.t.numel()
        self.sampling_idxs = torch.randperm(self.n_total_datapoints)[:int(min(self.n_samples, self.n_total_datapoints))]

    def __len__(self):
        if self.sampling_mode == 'uniform':
            return self.n_total_datapoints
        return self.sampling_idxs.shape[0]

    def __getitem__(self, idx):
        s_idx = idx if self.sampling_mode == 'uniform' else self.sampling_idxs[idx]
        x = torch.cat((self.q.view(-1, self.n_dof)[s_idx], self.p.view(-1, self.n_dof)[s_idx]), dim=-1)
        return x, self.u.view(-1, self.n_dof)[s_idx], self.t.view(-1)[s_idx]


class DynDatasetODE(DynDataset):
    """
    Same as DynDataset, but each sample is a trajectory snippet of h_step_horizon+1 timesteps.
    Snippets are non-overlapping, or start at every timestep if overlapping=True.
    """
    def __init__(self, n_dof, file_path, n_rec, h_step_horizon=1, sampling_mode='random', n_samples=300, n_delta_t=1, overlapping=False, dtype=torch.float32, device=None):
        super().__init__(n_dof, file_path, n_rec, sampling_mode, n_samples, n_delta_t, dtype, device)
        self.h_steps = int(h_step_horizon)  # number of prediction steps per sample
        stride = 1 if overlapping else self.h_steps + 1

        self.t_list, self.q_list, self.p_list, self.u_list = [], [], [], []
        for i in range(0, self.no_recs):  # no of trajectories
            for j in range(0, self.t[i].shape[0] - self.h_steps, stride):  # recording length of this trajectory
                self.t_list.append(self.t[i, j:j + self.h_steps + 1].unsqueeze(-1))
                self.q_list.append(self.q[i, j:j + self.h_steps + 1])
                self.p_list.append(self.p[i, j:j + self.h_steps + 1])
                self.u_list.append(self.u[i, j:j + self.h_steps + 1])

        self.usable_datapoints = len(self.t_list)
        self.sampling_idxs = torch.randperm(self.usable_datapoints)[:int(min(self.n_samples, self.usable_datapoints))]

    def __len__(self):
        if self.sampling_mode == 'uniform':
            return self.usable_datapoints
        return self.sampling_idxs.shape[0]

    def __getitem__(self, idx):
        s_idx = idx if self.sampling_mode == 'uniform' else self.sampling_idxs[idx]
        x = torch.cat([self.q_list[s_idx], self.p_list[s_idx]], dim=-1)
        return x, self.u_list[s_idx], self.t_list[s_idx]
