import os, time, argparse, pickle

import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from geoopt.optim import RiemannianAdam

from utils.DynData import DynDatasetODE
from models.reduced_HNN import RO_HNN
from models.autoencoderNN import ConstrainedAE


def train_epoch(dataloader, model, optimizer, phase='train'):
    # mean over batches of: total loss, pos & mom prediction error, pos & mom AE reconstruction error, latent pos & mom prediction error
    epoch_losses = np.zeros(7)
    n_batch = 0

    for batch in dataloader:
        x, u = batch[0], batch[1]
        dim_n = int(x.shape[-1] / 2)
        q, p = torch.split(x, split_size_or_sections=dim_n, dim=-1)

        with torch.set_grad_enabled(phase == 'train'):
            state_out, x_check, x_check_pred, x_hat = model(x, u)
        # returns reconstructed HNN pred, AE_encoded, latent HNN prediction, AE_only reconstruction

        state_pred_err_pos = torch.mean(torch.sum((state_out[:, 1:, :dim_n] - q[:, 1:]) ** 2, dim=-1))
        state_pred_err_mom = torch.mean(torch.sum((state_out[:, 1:, dim_n:] - p[:, 1:]) ** 2, dim=-1))
        ae_pos_err = torch.mean(torch.sum((x_hat[:, :, :dim_n] - q) ** 2, dim=-1))
        ae_mom_err = torch.mean(torch.sum((x_hat[:, :, dim_n:] - p) ** 2, dim=-1))
        latent_dim_n = int(x_check.shape[-1] / 2)
        latent_pred_err_pos = torch.mean(torch.sum((x_check_pred[:, 1:, :latent_dim_n] - x_check[:, 1:, :latent_dim_n]) ** 2, dim=-1))
        latent_pred_err_mom = torch.mean(torch.sum((x_check_pred[:, 1:, latent_dim_n:] - x_check[:, 1:, latent_dim_n:]) ** 2, dim=-1))

        loss = state_pred_err_pos + state_pred_err_mom + ae_pos_err + ae_mom_err + latent_pred_err_pos + latent_pred_err_mom

        if not torch.isfinite(loss):
            return None

        if phase == 'train':
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.autoencoder.update_parameters()

        n_batch += 1
        epoch_losses += np.array([loss.item(), state_pred_err_pos.item(), state_pred_err_mom.item(), ae_pos_err.item(),
                                  ae_mom_err.item(), latent_pred_err_pos.item(), latent_pred_err_mom.item()])

    return epoch_losses / n_batch


def load_representation_shift(file_path, dtype, device):
    # square orthogonal AE that maps the coordinates of pendulum & mass-spring mesh to the nonlinear 15-dim representation of the dataset
    sd = torch.load(file_path, map_location=device)
    n = sd['layers.0.weight'].shape[0]
    n_layers = sum(k.endswith('.weight') for k in sd)
    shift = ConstrainedAE(layer_dims_AE=[n] * (n_layers + 1), dtype=dtype, device=device)
    for i, layer in enumerate(shift.layers):
        W = sd[f'layers.{i}.weight'].to(dtype)
        layer.weight.data = torch.cat((W.T, W.T), dim=0)  # orthogonal weights as biorthogonal pair, i.e. DEC = W^T, ENC = W
        if i > 0:
            layer.bias.data = sd[f'layers.{i}.bias'].to(dtype)
    shift.update_parameters()
    return shift


def shift_back(shift, x):
    # undo the representation shift, i.e. map back to pendulum (dofs 0-2) & mass-spring mesh (dofs 3-14)
    n = int(x.shape[-1] / 2)
    q, p = shift.decoder_pos_canonical(x[..., :n].reshape(-1, n), x[..., n:].reshape(-1, n))
    return torch.cat((q, p), dim=-1).view(x.shape)


def test_model_k_steps(dataloader, model, shift):
    # predicts k steps from every initial condition of the test dataloader
    outs = []
    for batch in dataloader:
        x, u = batch[0], batch[1]
        with torch.no_grad():
            x_pred, x_check, x_check_pred, _ = model(x, u)
        outs.append((x, x_pred, x_check, x_check_pred))
    x, x_pred, x_check, x_check_pred = [torch.cat(y, dim=0) for y in zip(*outs)]
    with torch.no_grad():
        x_orig, x_orig_pred = shift_back(shift, x), shift_back(shift, x_pred)

    return [y.cpu().numpy() for y in (x, x_pred, x_orig, x_orig_pred, x_check, x_check_pred)]


def test_model_full_traj(dataset, model, shift):
    # predicts the full test trajectories from their initial states
    x = torch.cat((dataset.q, dataset.p), dim=-1)
    model.hamiltonianNN.set_solver_times(dataset.t)
    with torch.no_grad():
        x_pred, x_check, x_check_pred, x_hat = model(x, dataset.u)
        x_orig, x_orig_pred, x_orig_hat = shift_back(shift, x), shift_back(shift, x_pred), shift_back(shift, x_hat)

    return [y.cpu().numpy() for y in (x, x_pred, x_orig, x_orig_pred, x_check, x_check_pred, x_hat, x_orig_hat)]


def plot_traj(t, x, x_pred, title, dofs=None, x_rec=None):
    # x is a ground-truth trajectory (T, 2n); x_pred is either the predicted trajectory (T, 2n), or consecutive
    # k-step predictions (n_windows, k+1, 2n), where the i-th one starts from the ground-truth state at timestep i*k;
    # x_rec is the optional autoencoder reconstruction of x (T, 2n)
    n = int(x.shape[-1] / 2)
    if dofs is None:
        dofs = range(0, n, int(np.ceil(n / 6)))
    segments = x_pred if x_pred.ndim == 3 else x_pred[None]
    k = segments.shape[1] - 1
    x_segments = np.stack([x[i * k:i * k + k + 1] for i in range(len(segments))])

    fig, axs = plt.subplots(len(dofs), 2, sharex=True, squeeze=False, figsize=(10, 1.5 * len(dofs) + 1))
    fig.suptitle(title)
    for col, (offset, label) in enumerate([(0, 'pos'), (n, 'mom')]):
        err = np.linalg.norm(segments[..., offset:offset + n] - x_segments[..., offset:offset + n], axis=-1)
        axs[0, col].set_title(f'{label}: mean err {err.mean():.2e}, std {err.std():.2e}', fontsize=10)
        for row, i in enumerate(dofs):
            ax = axs[row, col]
            ax.plot(t, x[:, offset + i], color='k', label='ground truth')
            if x_rec is not None:
                ax.plot(t, x_rec[:, offset + i], color='tab:blue', linestyle='--', label='AE reconstruction')
            for j, segment in enumerate(segments):
                ax.plot(t[j * k:j * k + k + 1], segment[:, offset + i], color='orange', label='RO-HNN prediction' if j == 0 else None)
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel(f'dof {i}')
    for ax in axs[-1]:
        ax.set_xlabel('t [s]')
    axs[0, 1].legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    parser = argparse.ArgumentParser(description='settings')
    parser.add_argument('--train', action='store_true', help='flag set: re-train model')
    parser.add_argument('--save_params', action='store_true', help='flag set: save parameters of trained model')
    parser.add_argument('--save_model_to', type=str, default='trained_models/pendulum_v1', help='path where to save model parameters')
    parser.add_argument('--load_model_from', type=str, default='trained_models/pendulum', help='path to load model parameters from')
    parser.add_argument('--save_results_to', type=str, default=None, help='path where to save plots, default: results/<model name>')
    args = parser.parse_args()
    train = args.train  # args is replaced by the stored configuration when loading a model
    model_name = os.path.basename(os.path.normpath(args.save_model_to if train else args.load_model_from))
    results_dir = args.save_results_to if args.save_results_to is not None else os.path.join('results', model_name)

    if not train:
        model_path = args.load_model_from
        # load configuration
        with open(os.path.join(model_path, 'summary.pickle'), 'rb') as f:
            summary = pickle.load(f)
        args = summary['args']
        hyper = summary['hyper']
        hyper['device'] = device

        # if interested, re-specify testing parameters here
        args.n_rec_test = [70, 79]
        hyper['h_step_test'] = 25

    else:
        torch.manual_seed(1)
        args.n_dof = 15
        args.latent_dof = 3
        args.dataset_path = 'data/100_trajs_pendulum_nlrep.npz'
        args.n_rec_train = [0, 29]
        args.n_rec_test = [70, 79]
        hyper = {'layer_dims_AE': [args.n_dof, 12, 6, args.latent_dof],
                 'n_width_T_eucl': 32,
                 'n_depth_T_eucl': 2,
                 'n_width_V_eucl': 32,
                 'n_depth_V_eucl': 2,
                 'activation': 'SoftPlus',
                 'gain_hidden': np.sqrt(2),
                 'is_damped': False,
                 'nonlinear_damping': False,
                 'n_minibatch': 256,
                 'max_epoch': 3000,
                 'learning_rate': 7e-4,
                 'learning_rate_AE': 8e-2,
                 'weight_decay': 1e-5,
                 'ode_solver': 'strang',
                 'ode_timestep': -1.0,
                 'n_delta_t': 10,
                 'h_step_train': 12,
                 'h_step_test': 25,
                 'no_samples_train': 500,
                 'dtype': torch.float64,
                 'device': device}

    # fetch data for training & for testing
    training_data = DynDatasetODE(args.n_dof, args.dataset_path, n_rec=args.n_rec_train, h_step_horizon=hyper['h_step_train'],
                                  sampling_mode='random', n_samples=hyper['no_samples_train'], n_delta_t=hyper['n_delta_t'],
                                  dtype=hyper['dtype'], device=device)
    testing_data = DynDatasetODE(args.n_dof, args.dataset_path, n_rec=args.n_rec_test, h_step_horizon=hyper['h_step_test'],
                                 sampling_mode='uniform', n_delta_t=hyper['n_delta_t'], overlapping=True,
                                 dtype=hyper['dtype'], device=device)
    train_dataloader = DataLoader(training_data, batch_size=hyper['n_minibatch'], shuffle=True)
    test_dataloader = DataLoader(testing_data, batch_size=hyper['n_minibatch'], shuffle=False)
    t_train = next(iter(train_dataloader))[2]
    t_test = next(iter(test_dataloader))[2]

    # initialize model
    ro_hnn = RO_HNN(**hyper).to(device)
    optim_radam = RiemannianAdam([{'params': ro_hnn.hamiltonianNN.parameters(), 'lr': hyper['learning_rate'],
                                   'weight_decay': hyper['weight_decay'], 'amsgrad': True},
                                  {'params': ro_hnn.autoencoder.parameters(), 'lr': hyper['learning_rate_AE'],
                                   'weight_decay': hyper['weight_decay'], 'amsgrad': True}])
    ro_hnn.hamiltonianNN.set_solver_times(t_train)

    if not train:
        ro_hnn.load_state_dict(torch.load(os.path.join(model_path, 'model.pt'), map_location=device))
        ro_hnn.autoencoder.update_parameters()

    else:
        # training loop
        t0 = time.perf_counter()
        for epoch_i in range(1, hyper['max_epoch'] + 1):
            train_losses = train_epoch(train_dataloader, ro_hnn, optim_radam)
            if train_losses is None:
                raise RuntimeError(f'train loss became nan or inf at epoch {epoch_i}')

            if epoch_i % 100 == 0:
                print(f'epoch {epoch_i:5d} | loss {train_losses[0]:.2e} | prediction q {train_losses[1]:.2e} p {train_losses[2]:.2e} | '
                      f'reconstruction q {train_losses[3]:.2e} p {train_losses[4]:.2e} | '
                      f'latent q {train_losses[5]:.2e} p {train_losses[6]:.2e} | {time.perf_counter() - t0:.0f} s', flush=True)

            if epoch_i % 300 == 0:
                ro_hnn.hamiltonianNN.set_solver_times(t_test)
                test_losses = train_epoch(test_dataloader, ro_hnn, optim_radam, phase='test')
                ro_hnn.hamiltonianNN.set_solver_times(t_train)
                if test_losses is not None:
                    print(f'{"test":>11s} | loss {test_losses[0]:.2e}', flush=True)

        t_total = time.perf_counter() - t0
        print(f'finished training after {t_total:.0f} s')
        # save model
        if args.save_params:
            os.makedirs(args.save_model_to, exist_ok=True)
            torch.save(ro_hnn.state_dict(), os.path.join(args.save_model_to, 'model.pt'))
            result_summary = {'total_training_time': t_total,
                              'final_train_loss': train_losses[0],
                              'hyper': hyper,
                              'args': args}
            with open(os.path.join(args.save_model_to, 'summary.pickle'), 'wb') as f:
                pickle.dump(result_summary, f)

    # testing: k-step prediction on test dataloader & prediction of full test trajectories
    ro_hnn.hamiltonianNN.set_solver_times(t_test)
    test_losses = train_epoch(test_dataloader, ro_hnn, optim_radam, phase='test')
    print(f'final test loss {test_losses[0]:.2e} | prediction q {test_losses[1]:.2e} p {test_losses[2]:.2e}')

    # k-step & full trajectory predictions, in the nonlinear representation of the dataset, the pendulum + mesh representation & the latent space
    shift = load_representation_shift(args.dataset_path[:-3] + 'pt', hyper['dtype'], device)
    k_outs = test_model_k_steps(test_dataloader, ro_hnn, shift)
    full_outs = test_model_full_traj(testing_data, ro_hnn, shift)

    # mean absolute & relative euclidean errors of positions & momenta, over all timesteps
    for title, (x, x_pred, x_orig, x_orig_pred) in [(f'{testing_data.h_steps}-step prediction errors', k_outs[:4]),
                                                    ('full trajectory prediction errors', full_outs[:4])]:
        print(f'{title:36s}  pos abs | pos rel  | mom abs | mom rel')
        for name, gt, pred, dofs in [('nonlinear 15-dof representation', x, x_pred, list(range(args.n_dof))),
                                     ('pendulum + mesh', x_orig, x_orig_pred, list(range(args.n_dof))),
                                     ('pendulum only', x_orig, x_orig_pred, [0, 1, 2])]:
            errs = []
            for idx in (dofs, [args.n_dof + i for i in dofs]):
                err = np.linalg.norm(pred[..., idx] - gt[..., idx], axis=-1)
                norm = np.linalg.norm(gt[..., idx], axis=-1)
                errs += [err.mean(), (err[norm > 1e-6] / norm[norm > 1e-6]).mean()]
            print(f'  {name:36s}' + ' | '.join(f'{e:.2e}' for e in errs))

    # plots for the first test trajectory: consecutive k-step predictions, each from the ground-truth state, & the full trajectory prediction
    os.makedirs(results_dir, exist_ok=True)
    t = testing_data.t[0].cpu().numpy()
    k = testing_data.h_steps
    k_idxs = list(range(0, testing_data.t.shape[1] - k, k))
    for name, i, i_rec, dofs in [('nonlinear_rep', 0, 6, None), ('pendulum_mesh', 2, 7, [0, 1, 2, 3, 8, 13]), ('latent', 4, None, None)]:
        x, x_pred = full_outs[i][0], full_outs[i + 1][0]
        x_rec = None if i_rec is None else full_outs[i_rec][0]
        plot_traj(t, x, x_pred, f'{name}: full trajectory prediction', dofs, x_rec).savefig(os.path.join(results_dir, f'{name}_full_traj.png'), dpi=150)
        plot_traj(t, x, k_outs[i + 1][k_idxs], f'{name}: {k}-step predictions', dofs, x_rec).savefig(os.path.join(results_dir, f'{name}_{k}_steps.png'), dpi=150)
    plt.show()
