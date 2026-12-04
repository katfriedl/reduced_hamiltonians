# Reduced-Order Hamiltonian Neural Networks


This repository contains the implementation of the reduced-order Hamiltonian neural network (RO-HNN) from
[Learning Hamiltonian Dynamics at Scale: A Differential-Geometric Approach](https://arxiv.org/abs/2509.24627).
The model consists of a symplectic, biorthogonal autoencoder and a latent geometric HNN. We provide code and dataset for the 15D-to-3D pendulum experiment.

## getting started


### download example data

To run the example, you need to download the dataset and place it in the `data/` folder inside the repository.
Download at: [(link)](https://drive.google.com/file/d/1rs0CW2bP55WnTGB6V5SJAAOzfVIp0LXR/view?usp=sharing)

The folder structure should now look like this:
```
reduced_hamiltonians/
│── data/  # dataset & representation shift of the pendulum
│── imgs/  # figures of this README
│── models/  # network implementations
│── trained_models/  # trained model parameters
│── utils/  # e.g. Biorthogonal and SPD manifolds for network parameter optimization, symplectic integrator
└── train_pendulum.py  # script to train a reduced-order Hamiltonian Network
```

### dataset<img width="1500" height="1500" alt="pendulum_mesh_full_traj" src="https://github.com/user-attachments/assets/7e8bfda1-35ed-42d9-b0ab-3d7da7014044" />

<p align="center">
  <img width="300" alt="system" src="https://github.com/user-attachments/assets/c2075b58-acdb-4da5-81a2-1b55182f6839" />
</p>

The dataset `data/100_trajs_pendulum_nlrep.npz` contains 100 simulated trajectories of 5s each (sampled at 1kHz) of a 15-dimensional
system. It is obtained by concatenating the coordinates of a 3-dof pendulum and a 12-dof mass-spring mesh, and mapping the resulting
system through a diffeomorphism, i.e. a nonlinear change of coordinates, into a 15-dimensional representation in which the low-dimensional
pendulum dynamics are no longer separated from the mesh. The parameters of this diffeomorphism are stored in `data/100_trajs_pendulum_nlrep.pt`,
and are used in `train_pendulum.py` to map the predictions back to the pendulum + mesh coordinates for visualization purposes.

### environment
You can set up a conda environment as follows:
```
conda env create -f ro_hnns.yml
conda activate ro_hnns
```

## example script

### 15D-to-3D pendulum

This script trains and evaluates a RO-HNN (`models/reduced_HNN`) with a 3-dimensional latent space on 30 trajectories of the
15-dimensional pendulum, i.e. a pendulum and a mass-spring mesh in a nonlinear 15-dimensional representation.

Call:
```
python train_pendulum.py <OPTIONS>
```

Without arguments, the script evaluates the included pre-trained model `trained_models/pendulum`, so no training is needed.
For one test trajectory, it plots 25-step and full trajectory predictions to `results/<model name>/`:
- `nonlinear_rep_*.png`: in the nonlinear 15-dof representation of the dataset,
- `pendulum_mesh_*.png`: mapped back to the pendulum (dofs 0-2) and mass-spring mesh (dofs 3-14),
- `latent_*.png`: in the 3-dof latent space.

Each plot compares the ground truth $\boldsymbol{q}, \boldsymbol{p}$ (black) with
- the AE reconstruction $(\tilde{\boldsymbol{q}}, \tilde{\boldsymbol{p}})$ (dashed blue), i.e. the ground truth encoded to the latent space and decoded again, without any dynamics,
- the RO-HNN prediction  $`(\tilde{\boldsymbol{q}}_{\text{p}}, \tilde{\boldsymbol{p}}_{\text{p}})`$ (orange), i.e. the latent dynamics integrated from the encoded initial state and decoded. For the 25-step plots, a new prediction starts from the ground truth every 25 steps.

The AE reconstruction is roughly the best the RO-HNN prediction can get with the learned latent space.

<p align="center">
  <img width="49%" alt="pendulum_mesh_full_traj" src="https://github.com/user-attachments/assets/f611cdea-25cb-41a5-a535-eef4de9ccfb9" />
  <img width="49%" alt="nonlinear_rep_25_steps" src="https://github.com/user-attachments/assets/a632dcd3-de54-4b8c-8d76-cc3598181cdd" />
</p>

The following arguments are available:

| **flag**                   | **description**                                                                                    |
|----------------------------|----------------------------------------------------------------------------------------------------|
| `--train`                  | re-train model                                                                                     |
| `--save_params`            | save parameters of trained model                                                                   |
| `--save_model_to <path>`   | path location for saved model if `--save_params` is set, default: `'./trained_models/pendulum_v1'` |
| `--load_model_from <path>` | path location to load model from if `--train` is not set, default: `'./trained_models/pendulum'`   |
| `--save_results_to <path>` | path location for saved plots, default: `'./results/<model name>'`                                 |

Other hyperparameters can be modified directly in the script.


## reference

If this work was useful for you, we would highly appreciate citations of the corresponding reference:
```
@inproceedings{friedl2026hamiltonian,
 author = {Friedl, Katharina and Jaquier, No{\'e}mie and Liao, Alyx and Kragic, Danica},
 title = {Learning Hamiltonian Dynamics at Scale: A Differential-Geometric Approach},
 booktitle = {Intl. Conf. on Machine Learning ({ICML})},
 year = {2026},
}
```
