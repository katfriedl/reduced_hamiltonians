import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import geoopt as go
import geoopt.tensor as gt

from torchdiffeq import odeint
from utils.symplectic_integration import symp_odeint
from utils.spd_manifold import SPD as SPDManifold


class SPDExpLayer(nn.Module):
    def __init__(self, n_dof, dtype=torch.float32, device=None):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.n_dof = n_dof
        self.m = int((self.n_dof ** 2 + self.n_dof) / 2)

        self.zero_mat = torch.zeros((self.n_dof, self.n_dof), dtype=self.dtype).to(device)
        self.tril_indices = torch.tril_indices(self.n_dof, self.n_dof, offset=-1, device=device)  # shape(2,m-n), 0th row gives indices i, 1th row gives indices j
        self.diag_indices = torch.arange(self.n_dof, device=device)

        # derivative of the symmetric matrix wrt its vector of m entries
        self.dUdx = torch.zeros(self.n_dof, self.n_dof, self.m, dtype=self.dtype, device=self.device)
        self.dUdx[self.diag_indices, self.diag_indices, self.diag_indices] = 1
        self.dUdx[self.tril_indices[1], self.tril_indices[0], torch.arange(self.m - self.n_dof, device=self.device) + self.n_dof] = 1
        self.dUdx[self.tril_indices[0], self.tril_indices[1], torch.arange(self.m - self.n_dof, device=self.device) + self.n_dof] = 1
        self.dUdx = self.dUdx.reshape(self.n_dof**2, self.m).unsqueeze(0)

    def forward_nodiff(self, x):
        return torch.matrix_exp(self.vec2symmat(x))

    def forward(self, x, dx):
        U = self.vec2symmat(x)
        out = torch.matrix_exp(U)

        e, v = torch.linalg.eigh(U, 'L')
        P = self.batch_kron(v, v)
        R = self.comp_R(e)
        D = torch.diag_embed(R.transpose(-1, -2).reshape(R.shape[0], -1))
        der = P @ D @ P.transpose(-1, -2)
        der = der @ self.dUdx
        der = der.view(-1, self.n_dof, self.n_dof, self.m).transpose(1, 2)
        dout = der @ dx.unsqueeze(1)

        return out, dout

    def batch_kron(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        b = A.shape[0]
        kron_prod = A.view(b, self.n_dof, 1, self.n_dof, 1) * B.view(b, 1, self.n_dof, 1, self.n_dof)
        return kron_prod.view(b, self.n_dof**2, self.n_dof**2)

    def comp_R(self, b):
        B_diff = b.unsqueeze(2) - b.unsqueeze(1)
        exp_b = torch.exp(b)
        exp_diff = exp_b.unsqueeze(2) - exp_b.unsqueeze(1)
        non_zero_mask = B_diff != 0
        R = torch.zeros_like(B_diff)
        R[non_zero_mask] = exp_diff[non_zero_mask] / B_diff[non_zero_mask]
        R[:, self.diag_indices, self.diag_indices] = exp_b
        return R

    def vec2symmat(self, vec):
        symmat = self.zero_mat.repeat(vec.shape[0], 1, 1)
        symmat[:, self.diag_indices, self.diag_indices] = vec[:, :self.n_dof]
        symmat[:, self.tril_indices[1], self.tril_indices[0]] = vec[:, self.n_dof:]
        symmat[:, self.tril_indices[0], self.tril_indices[1]] = vec[:, self.n_dof:]
        return symmat


class EuclideanLayer(nn.Module):

    def __init__(self, n_in, n_width, activation="ReLu", dtype=torch.float32, device="cpu"):
        super().__init__()

        self.man = go.manifolds.Euclidean(ndim=0)
        self.weight = gt.ManifoldParameter(torch.Tensor(n_width, n_in).to(dtype).to(device), manifold=self.man, requires_grad=True)
        self.bias = gt.ManifoldParameter(torch.Tensor(n_width).to(dtype).to(device), manifold=self.man, requires_grad=True)
        self.activation = activation

        # to set: activation, d_activation, initial weights&biases
        if self.activation == "ReLu":
            self.g = nn.ReLU()
            self.dg = self.d_ReLu
        elif self.activation == "SoftPlus":
            self.softplus_beta = int(1.0)
            self.g = nn.Softplus(beta=self.softplus_beta)
            self.dg = self.d_Softplus
        elif self.activation == "Tanh":
            self.g = nn.Tanh()
            self.dg = self.d_Tanh
        elif self.activation == "Linear":
            self.g = nn.Identity()
            self.dg = self.d_Linear

    def forward(self, q, dq):
        a = F.linear(q, self.weight, self.bias)
        out = self.g(a)
        dout = (self.dg(a).unsqueeze(-1) * self.weight) @ dq
        return out, dout

    def forward_nodiff(self, q):
        a = F.linear(q, self.weight, self.bias)
        return self.g(a)

    def d_Linear(self, x):
        return torch.full_like(x, 1)

    def d_ReLu(self, x):
        return torch.ceil(torch.clamp(x, 0, 1))

    def d_Softplus(self, x):
        clamped_x = torch.clamp(x, -20., 20.)
        exp_x = torch.exp(self.softplus_beta * clamped_x)
        out = exp_x / (exp_x + 1.0)
        return out

    def d_Tanh(self, x):
        out = 1 - torch.tanh(x)**2
        return out


class HNN(nn.Module):
    """
    Geometric HNN, with H = T + V and the inverse mass matrix of the kinetic energy given by an SPD-expmap network.
    Optionally damped, with a constant SPD damping matrix D or a configuration-dependent D(q) given by an SPD-expmap network.
    """
    def __init__(self, n_dof, **kwargs):
        super().__init__()
        # DoF of system
        self.n_dof = n_dof
        self.latent_flag = False

        # for computations
        self.device = kwargs.get("device", "cpu")
        self.dtype = kwargs.get("dtype", torch.float32)
        self.eye_mat = torch.eye(self.n_dof).reshape(1, self.n_dof, self.n_dof).to(self.dtype).to(self.device)

        # euclidean hidden layers: kinetic & potential energy NN dimensions
        self.n_width_T_eucl = kwargs.get('n_width_T_eucl', 64)
        self.n_depth_T_eucl = kwargs.get("n_depth_T_eucl", 2)
        self.n_width_V = kwargs.get('n_width_V_eucl', 64)
        self.n_depth_V = kwargs.get("n_depth_V_eucl", 2)

        self.activation = kwargs.get("activation", "SoftPlus")
        self.gain_hidden = kwargs.get("gain_hidden", np.sqrt(2.))

        # for ode int
        self.ode_delta_t = kwargs.get('ode_timestep', -1.)
        self.ode_solver = kwargs.get('ode_solver', 'euler')
        if self.ode_solver == "strang":
            self.w = nn.Parameter(torch.tensor(kwargs.get('initial_w', 1), dtype=self.dtype, requires_grad=True))

        self.u_in_vec = None
        self.time_vec = None

        # SPD manifold dimension
        self.m = int((self.n_dof ** 2 + self.n_dof) / 2)

        # damping parameters
        self.is_damped = kwargs.get("is_damped", False)
        self.nonlinear_damping = kwargs.get("nonlinear_damping", False)
        self.n_width_D_eucl = kwargs.get('n_width_D_eucl', 32)
        self.n_depth_D_eucl = kwargs.get("n_depth_D_eucl", 2)

        self.reduce_act = None  # maps full-order forces to the latent space, set by RO_HNN

        def init_layer(layer, is_out=False):
            if is_out:
                torch.nn.init.xavier_normal_(layer.weight, 1)
            else:
                if self.gain_hidden <= 0.0:
                    if layer.activation == "SoftPlus":
                        gain = np.sqrt(2. / (1 + np.pi ** 2 / 6))
                else:
                    gain = self.gain_hidden

                torch.nn.init.xavier_normal_(layer.weight, gain)
            torch.nn.init.constant_(layer.bias, 0)

        # kinetic energy network: euclidean layers, linear layer to the m entries of a symmetric matrix, expmap-layer
        self.layers_M = nn.ModuleList()
        self.layers_M.append(EuclideanLayer(self.n_dof, self.n_width_T_eucl, activation=self.activation, dtype=self.dtype, device=self.device))
        init_layer(self.layers_M[-1])
        for _ in range(1, self.n_depth_T_eucl):
            self.layers_M.append(EuclideanLayer(self.n_width_T_eucl, self.n_width_T_eucl, activation=self.activation, dtype=self.dtype, device=self.device))
            init_layer(self.layers_M[-1])
        self.layers_M.append(EuclideanLayer(self.n_width_T_eucl, self.m, activation="Linear", dtype=self.dtype, device=self.device))
        init_layer(self.layers_M[-1], is_out=True)
        self.layers_M.append(SPDExpLayer(self.n_dof, dtype=self.dtype, device=self.device))

        # potential energy network
        self.layers_V = nn.ModuleList()
        self.layers_V.append(EuclideanLayer(self.n_dof, self.n_width_V, activation=self.activation, dtype=self.dtype, device=self.device))
        init_layer(self.layers_V[-1])
        for _ in range(1, self.n_depth_V):
            self.layers_V.append(EuclideanLayer(self.n_width_V, self.n_width_V, activation=self.activation, dtype=self.dtype, device=self.device))
            init_layer(self.layers_V[-1])
        self.layers_V.append(EuclideanLayer(self.n_width_V, 1, activation="Linear", dtype=self.dtype, device=self.device))
        init_layer(self.layers_V[-1], is_out=True)

        # damping: network with the same structure as the kinetic energy network, or a constant SPD matrix initialized as identity
        if self.is_damped:
            if self.nonlinear_damping:
                self.layers_D = nn.ModuleList()
                self.layers_D.append(EuclideanLayer(self.n_dof, self.n_width_D_eucl, activation=self.activation, dtype=self.dtype, device=self.device))
                init_layer(self.layers_D[-1])
                for _ in range(1, self.n_depth_D_eucl):
                    self.layers_D.append(EuclideanLayer(self.n_width_D_eucl, self.n_width_D_eucl, activation=self.activation, dtype=self.dtype, device=self.device))
                    init_layer(self.layers_D[-1])
                self.layers_D.append(EuclideanLayer(self.n_width_D_eucl, self.m, activation="Linear", dtype=self.dtype, device=self.device))
                init_layer(self.layers_D[-1], is_out=True)
                self.layers_D.append(SPDExpLayer(self.n_dof, dtype=self.dtype, device=self.device))
            else:
                self.man = SPDManifold()
                self.D = gt.ManifoldParameter(self.man.origin(self.n_dof, self.n_dof, dtype=self.dtype, device=self.device), manifold=self.man, requires_grad=True)

    def dynamic_model(self, q, p):

        # inverse mass matrix & its derivative wrt q
        y, dy_dq = self.layers_M[0](q, self.eye_mat)
        for i in range(1, len(self.layers_M)):
            y, dy_dq = self.layers_M[i](y, dy_dq)
        M_inv, dM_invdq = y, dy_dq

        # kinetic energy
        T = 1. / 2. * (p.view(-1, 1, self.n_dof) @ M_inv @ p.view(-1, self.n_dof, 1)).view(-1)

        # potential: energy & forces
        V, der_V = self.layers_V[0](q, self.eye_mat)
        for i in range(1, len(self.layers_V)):
            V, der_V = self.layers_V[i](V, der_V)
        V = V.squeeze(-1)
        g = der_V.squeeze(-2)

        # hamiltonian
        dHdp = (M_inv @ p.unsqueeze(-1)).squeeze(-1)
        dTdq = 0.5 * (p.view(-1, 1, 1, self.n_dof) @ dM_invdq.view(-1, self.n_dof, self.n_dof, self.n_dof) @ p.view(-1, 1, self.n_dof, 1)).view(-1, self.n_dof)
        dHdq = dTdq + g

        return M_inv, dHdp, dHdq, T, V

    def get_damping(self, q):
        if self.nonlinear_damping:
            D = self.layers_D[0].forward_nodiff(q)
            for i in range(1, len(self.layers_D)):
                D = self.layers_D[i].forward_nodiff(D)
        else:
            D = self.D
        return D

    def fw_prediction(self, q, p, tau_ctrl):

        M_inv, dHdp, dHdq, T, V = self.dynamic_model(q, p)

        if self.latent_flag:
            tau = self.get_tau_red(q, tau_ctrl)
        else:
            tau = tau_ctrl

        if self.is_damped:
            D = self.get_damping(q)
            tau_dmp = (D @ dHdp.unsqueeze(-1)).squeeze(-1)
            f_ext = tau - tau_dmp
        else:
            f_ext = tau

        X_h = torch.cat((dHdp, -dHdq + f_ext), dim=-1)

        dq_pred, dp_pred = torch.split(X_h, split_size_or_sections=int(self.n_dof), dim=-1)
        return dq_pred, dp_pred

    def forward(self, x, u):

        self.u_in_vec = u
        if self.ode_solver == "strang":
            w = 1e-5 + (1 - 1e-5) * torch.sigmoid(self.w)
            out = symp_odeint(self.ode_fun, torch.cat((x[:, 0], x[:, 0]), dim=-1), self.ode_time_vec, method=self.ode_solver, options={'w': w})
            out = out[:, :, :self.n_dof * 2]  # only take the first half
        else:
            out = odeint(self.ode_fun, x[:, 0], self.ode_time_vec, method=self.ode_solver)
        x_hat_at_ode = torch.transpose(out, 0, 1)
        x_hat = self.get_x_hat_at_t(x_hat_at_ode)
        return x_hat

    def ode_fun(self, t, x):

        q, p = torch.split(x, split_size_or_sections=int(self.n_dof), dim=-1)
        dq, dp = self.fw_prediction(q, p, tau_ctrl=self.input_interpolation(t))
        dx = torch.cat((dq, dp), dim=-1)

        return dx

    def get_tau_red(self, q, tau_ctrl):
        tau_ctrl_red = self.reduce_act(q, tau_ctrl)
        return tau_ctrl_red

    def set_solver_times(self, t):

        t = t.to(self.device)
        self.time_vec = (t - t[:, 0].unsqueeze(-1))[0].squeeze().to(self.device)  # (k+1, 1)
        self.delta_time_vec = round(float(torch.mean(self.time_vec[1:] - self.time_vec[:-1])), 6)

        time_horizon = self.time_vec[-1].item()
        if self.ode_delta_t <= 0:
            self.ode_delta_t = round(float(time_horizon / (t.shape[1] - 1)), 6)
        addition = max(int(round(self.delta_time_vec/self.ode_delta_t)), 1)

        self.ode_time_vec = torch.linspace(0, (time_horizon + addition*self.ode_delta_t), round((time_horizon + self.ode_delta_t) / self.ode_delta_t) + addition).to(self.device)  # size (k)

        return None

    def input_interpolation(self, t_interp):
        # t_interp is a scalar, u_in_vec is (B, (k+1), n), time_vec is (k+1)
        ind_interp = torch.argmin(torch.abs(self.time_vec - t_interp)).item()
        u_interp = self.u_in_vec[:, ind_interp, :]
        return u_interp  # output (B,n_dof)

    def get_x_hat_at_t(self, x_hat_at_ode):
        diff = torch.abs(self.ode_time_vec[:, None] - self.time_vec[None, :])
        mask = torch.any(diff <= 1e-6, dim=1)
        x_hat = x_hat_at_ode[:, mask, :]
        return x_hat
