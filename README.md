# Vehicle Pursuit: Self-Supervised Relative Pose Estimation




## Overview
This repository contains a neural network that estimates a vehicle's position relative to the camera from a single image. It predicts the vehicle's planar position and heading (`x`, `y`, `theta`).

The network is trained without ground-truth pose labels. Instead, it uses self-supervision: the predicted pose places a 3D mesh of the vehicle in the scene, and a differentiable renderer (PyTorch3D) draws the mesh's silhouette from the calibrated camera. The loss is the Dice loss between this rendered silhouette and the vehicle's segmentation mask in the input image. The pose estimate then drives a follower vehicle that pursues a leader in a Unity simulation.

![Depth network predictions on simulation images](docs/prediction.png)

*Predictions on validation images from the simulation. Top: input image with the rendered silhouette at the predicted pose overlaid. Bottom: rendered silhouette (red), segmentation mask (blue) and their overlap (green).*

## Installation
1. Clone the repository:

    ```bash
    git clone https://github.com/tad34s/vehicle-pursuit
    cd vehicle-pursuit
    ```

2. Install the dependencies with [uv](https://docs.astral.sh/uv/) (Python 3.10, CUDA 12.1 builds of PyTorch and PyTorch3D):

    ```bash
    uv sync
    ```
