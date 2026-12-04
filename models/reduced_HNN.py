import torch
import torch.nn as nn

from models.geom_HNN import HNN
from models.autoencoderNN import ConstrainedAE


class RO_HNN(nn.Module):
    """
    Implementation of a reduced-order HNN:
    for joint training of a symplectic autoencoder & latent HNN.
    """
    def __init__(self, **kwargs):
        super().__init__()
        self.n_dof_lat = kwargs.get('layer_dims_AE', [1, 1])[-1]
        self.n_dof_full = kwargs.get('layer_dims_AE', [1, 1])[0]
        self.dtype = kwargs.get('dtype', torch.float32)
        self.device = kwargs.get('device', 'cpu')

        self.autoencoder = ConstrainedAE(**kwargs)
        self.hamiltonianNN = HNN(self.n_dof_lat, **kwargs)
        self.hamiltonianNN.latent_flag = True
        self.hamiltonianNN.reduce_act = self.autoencoder.reduce_act

    def reduce_x(self, x, k_steps=None):

        x = x.view(-1, int(2 * self.n_dof_full))
        q, p = torch.split(x, int(self.n_dof_full), dim=-1)
        q_check, p_check = self.autoencoder.encoder_pos_canonical(q, p)
        if k_steps is not None:
            q_check, p_check = q_check.view(-1, k_steps, self.n_dof_lat), p_check.view(-1, k_steps, self.n_dof_lat)
        x_check = torch.cat((q_check, p_check), dim=-1)

        return x_check

    def reconstruct_x(self, x_check, k_steps=None, q_fom=None):

        x_check = x_check.view(-1, int(2 * self.n_dof_lat))
        if q_fom is not None:
            q_fom = q_fom.view(-1, self.n_dof_full)

        q_check, p_check = torch.split(x_check, int(self.n_dof_lat), dim=-1)
        q_hat, p_hat = self.autoencoder.decoder_pos_canonical(q_check, p_check, q_full=q_fom)
        if k_steps is not None:
            q_hat, p_hat = q_hat.view(-1, k_steps, self.n_dof_full), p_hat.view(-1, k_steps, self.n_dof_full)
        x_hat = torch.cat((q_hat, p_hat), dim=-1)

        return x_hat

    def forward(self, x, tau_in):

        k_steps = tau_in.shape[1]

        # reduce gt states
        x_check = self.reduce_x(x, k_steps)

        x_check_pred = self.hamiltonianNN(x_check, tau_in)
        # decode the HNN predictions
        x_pred_hat = self.reconstruct_x(x_check_pred, k_steps)
        # AE reconstruction only, with the momentum decoder evaluated at the ground-truth positions
        x_hat = self.reconstruct_x(x_check, k_steps, q_fom=x[:, :, :self.n_dof_full])

        # returns reconstructed HNN pred, AE_encoded, latent HNN prediction, AE_only reconstruction
        return x_pred_hat, x_check, x_check_pred, x_hat
