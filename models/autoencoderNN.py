import numpy as np
import torch
import torch.nn as nn

import geoopt.tensor as gt
from utils.biorthogonal_manifold import BiOrthogonal


class ProjectionLayerPair(nn.Module):
    def __init__(self, input_size, output_size, alpha=np.pi / 8, with_bias=True, datatype=torch.float32, device=None):
        super().__init__()
        # dimensions for encoder layer from N to r, r<N.
        self._dim_N = input_size
        self._dim_r = output_size
        self._alpha_act = alpha
        if self._alpha_act > np.pi / 4 or self._alpha_act < 0:
            self._alpha_act = np.pi / 8

        self._zeros_r = torch.zeros(self._dim_r, dtype=datatype).to(device)

        self._a = (1 / np.sin(self._alpha_act)) ** 2 - (1 / np.cos(self._alpha_act)) ** 2
        self._b = (1 / np.sin(self._alpha_act)) ** 2 + (1 / np.cos(self._alpha_act)) ** 2
        self._t1 = self._b / self._a
        self._t2 = np.sqrt(2) / (self._a * np.sin(self._alpha_act))
        self._t3 = 1 / self._a
        self._t4 = 2 / (np.sin(self._alpha_act) * np.cos(self._alpha_act))
        self._t5 = np.sqrt(2) / np.cos(self._alpha_act)
        self._t6 = 2 * self._a

        self.biorthogonal = BiOrthogonal(self._dim_N, self._dim_r, dev=device, dtype=datatype)
        self.weight = gt.ManifoldParameter(self.biorthogonal.random(self._dim_N, self._dim_r, device=device), manifold=self.biorthogonal, requires_grad=True)
        if with_bias:
            self.bias = nn.Parameter(torch.Tensor(self._dim_N).to(datatype).to(device))
        else:
            self.bias = torch.Tensor(self._dim_N).to(datatype).to(device)

    def update_weight_params(self):
        self.DEC, self.X = self.biorthogonal._split_representation(self.weight)
        self.ENC = self.X.transpose(-1, -2)

    def enc_activation(self, x):
        return self._t1 * x + self._t2 - self._t3 * torch.sqrt((self._t4 * x + self._t5) ** 2 + self._t6)

    def dec_activation(self, x):
        return self._t1 * x - self._t2 + self._t3 * torch.sqrt((self._t4 * x - self._t5) ** 2 + self._t6)

    def d_enc_activation(self, x):
        return self._t1 - self._t3 * self._t4 * (self._t4 * x + self._t5) / torch.sqrt(
            (self._t4 * x + self._t5) ** 2 + self._t6)

    def d_dec_activation(self, x):
        return self._t1 + self._t3 * self._t4 * (self._t4 * x - self._t5) / torch.sqrt(
            (self._t4 * x - self._t5) ** 2 + self._t6)

    def fw_encoder_layer(self, x):
        a = self.ENC @ (x - self.bias).unsqueeze(-1)
        z = self.enc_activation(a.squeeze(-1))
        return z

    def fw_decoder_layer(self, z):
        x = (self.DEC @ self.dec_activation(z).unsqueeze(-1)).squeeze(-1) + self.bias
        return x


class ConstrainedAE(nn.Module):
    """
    Biorthogonal autoencoder on the configuration space, lifted to a symplectic autoencoder on the cotangent bundle.
    """
    def __init__(self, **kwargs):
        super().__init__()
        self.device = kwargs.get("device", "cpu")
        self.dtype = kwargs.get("dtype", torch.float32)
        self.layer_dims = kwargs.get("layer_dims_AE", [1, 1])  # list including in and output dimensions of each encoder layer
        self.b0 = kwargs.get("b_init_AE", 0)
        self.alpha = kwargs.get("alpha_act_AE", np.pi / 10)
        self.x_eq = kwargs.get("equilibrium_point", torch.zeros(self.layer_dims[0], dtype=self.dtype).to(self.device))

        self.layers = nn.ModuleList()
        for i in range(1, len(self.layer_dims)):
            has_bias = i > 1
            self.layers.append(
                ProjectionLayerPair(self.layer_dims[i - 1], self.layer_dims[i], self.alpha, has_bias, datatype=self.dtype, device=self.device))
            torch.nn.init.constant_(self.layers[-1].bias, self.b0)
        self.update_parameters()

    def encoder_pos_canonical(self, q, p):
        # cotangent lift of the encoder: q_check = rho(q), p_check = d_varphi(q_check)^T p
        q_check = self.layers[0].fw_encoder_layer(q)
        for i in range(1, len(self.layers)):
            q_check = self.layers[i].fw_encoder_layer(q_check)
        p_check = self.reduce_act(q_check, p)
        return q_check, p_check

    def decoder_pos_canonical(self, q_check, p_check, q_full=None):
        # cotangent lift of the decoder: q_hat = varphi(q_check), p_hat = d_rho(q_hat)^T p_check
        # if q_full is given, d_rho is evaluated at q_full instead of q_hat
        q_hat = self.layers[-1].fw_decoder_layer(q_check)
        for i in range(len(self.layers) - 2, -1, -1):
            q_hat = self.layers[i].fw_decoder_layer(q_hat)

        # vector-Jacobian product through the encoder layers, using their pre-activations
        a_list = []
        z = q_hat if q_full is None else q_full
        for layer in self.layers:
            a = (layer.ENC @ (z - layer.bias).unsqueeze(-1)).squeeze(-1)
            a_list.append(a)
            z = layer.enc_activation(a)
        p_hat = p_check
        for i in range(len(self.layers) - 1, -1, -1):
            p_hat = (self.layers[i].ENC.T @ (self.layers[i].d_enc_activation(a_list[i]) * p_hat).unsqueeze(-1)).squeeze(-1)

        return q_hat, p_hat

    def reduce_act(self, z, tau):
        # vector-Jacobian product through the transpose decoder layers: d_varphi(z)^T tau
        q_hat_list = [z]
        q_hat = self.layers[-1].fw_decoder_layer(z)
        q_hat_list.append(q_hat)
        for i in range(len(self.layers) - 2, -1, -1):
            q_hat = self.layers[i].fw_decoder_layer(q_hat)
            q_hat_list.append(q_hat)
        q_hat_list.pop()

        layer_jac_dec = self.layers[0].d_dec_activation(q_hat_list[-1].unsqueeze(-1)) * (self.layers[0].DEC.T @ tau.unsqueeze(-1))
        for i in range(1, len(self.layers)):
            layer_jac_dec = self.layers[i].d_dec_activation(q_hat_list[-(i+1)].unsqueeze(-1)) * (self.layers[i].DEC.T @ layer_jac_dec)

        return layer_jac_dec.squeeze(-1)

    def update_parameters(self):
        for layer in self.layers:
            layer.update_weight_params()
        self.layers[0].bias = self.x_eq - self.fw_decoder_from_zero()
        return None

    def fw_decoder_from_zero(self):
        if len(self.layers) > 1:
            out = self.layers[-1].fw_decoder_layer(self.layers[-1]._zeros_r)  # nx1
        else:
            out = self.layers[-1]._zeros_r
        for i in range(len(self.layers) - 2, 0, -1):
            out = self.layers[i].fw_decoder_layer(out)
        out = self.layers[0].DEC @ self.layers[0].dec_activation(out).unsqueeze(-1)
        return out.squeeze(-1)
