# Week 7 Lab: Planning and Learning Integration

This repository contains the solution and analysis for Week 7 Lab, focusing on the integration of planning and learning in Reinforcement Learning (RL). The lab explores concepts such as model-based and model-free RL, the Dyna architecture, and advanced techniques like Dyna-Q+, prioritized sweeping, and learned neural dynamics models.

## Table of Contents

- [Overview](#overview)
- [Topics Covered](#topics-covered)
- [Setup and Installation](#setup-and-installation)
- [Repository Structure](#repository-structure)
- [Key Concepts & Implementation Highlights](#key-concepts--implementation-highlights)
- [Analysis and Results](#analysis-and-results)
- [Learned Neural Dynamics Model](#learned-neural-dynamics-model)
- [Contributing](#contributing)
- [License](#license)

## Overview

This lab provides a hands-on implementation and comparison of various RL algorithms, specifically within the context of model-based and model-free learning. The primary environment used is Gymnasium's `Taxi-v3`, a classic toy-text environment ideal for demonstrating the principles of Q-learning, Dyna-Q, and its extensions. The aim is to understand and compare the sample efficiency, computational trade-offs, and robustness of these methods, especially in dynamic environments.

## Topics Covered

The lab assignment covers the following key topics:

-   Model-based vs. Model-free Reinforcement Learning
-   Dyna architecture: integrating planning, acting, and learning
-   Dyna-Q and Dyna-Q+
-   Trajectory sampling
-   When models go wrong: changing environments
-   Exploration bonuses for model-based methods
-   Learned models in Gymnasium
-   Sample complexity comparisons
-   Prioritized sweeping

## Setup and Installation

To run this notebook, you will need Python 3.8+ and the necessary libraries. It is recommended to use a virtual environment.

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/rvallaboju/MSDS684_Week-7-Lab-7.git
    cd MSDS684_Week-7-Lab-7
    ```

2.  **Create and Activate a Virtual Environment (Optional but Recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install Dependencies:**
    All required packages can be installed using `pip`:
    ```bash
    pip install numpy matplotlib gymnasium torch
    ```

4.  **Run the Notebook:**
    You can open and run the notebook using Jupyter Notebook/Lab or Google Colab.

    *   **Jupyter Notebook/Lab:**
        ```bash
        jupyter notebook 

## Key Concepts & Implementation Highlights

The notebook implements and explores the following:

1.  **Base Environment: Taxi-v3**: Utilization of the standard Gymnasium `Taxi-v3` environment.
2.  **Pure Q-learning (n=0)**: A baseline Q-learning agent is implemented for comparison of sample efficiency.
3.  **Dyna-Q Implementation**: A `DynaQ` class is developed to support:
    -   Q-learning from real experience.
    -   Model learning (`model[(s,a)] = (r, s')`).
    -   Planning: `n` steps per real step using random experiences from the model.
    -   **Dyna-Q+**: Includes an exploration bonus (`kappa`) to handle changing environments.
4.  **Training and Comparison**: Dyna-Q agents with varying planning steps (`n=5, 10, 50`) are trained alongside a pure Q-learner. Their performance is compared using cumulative reward over real environment steps.
5.  **Dynamic Environment Change with Dyna-Q+**: A custom `DynamicTaxiEnv` wrapper is created to simulate environmental changes (e.g., opening a wall). Dyna-Q and Dyna-Q+ agents are compared for their adaptation capabilities in this dynamic setting.
6.  **Prioritized Sweeping**: An advanced planning technique where updates are prioritized based on the magnitude of the TD-error, focusing computational effort where it matters most. A `PrioritizedDynaQ` class is implemented to demonstrate this.
7.  **Learned Neural Dynamics Model**: A concrete implementation using PyTorch for learning the environment dynamics (next state and reward) in a continuous state space (MountainCar-v0). This showcases how model-based RL can extend to Deep Reinforcement Learning.

## Analysis and Results

Section 7 of the notebook provides a detailed synthesis and discussion of the experimental results:

-   **Model-based vs. Model-free**: Dyna-Q agents consistently demonstrate superior sample efficiency, converging to optimal policies much faster than pure Q-learning, especially with higher planning steps (`n_plan`). For instance, Dyna-Q (n=50) reached the target reward in 29 episodes, compared to Q-learning's 86 episodes.
-   **Computational Trade-offs**: While Dyna-Q increases computational cost per real step (due to `n_plan` planning steps), this is often a favorable trade-off when real-world experience is expensive or time-consuming.
-   **Dynamic Environments and Exploration Bonuses (Dyna-Q+)**: Dyna-Q+ significantly outperforms standard Dyna-Q in adapting to environmental changes. The exploration bonus encourages re-exploration of stale state-action pairs, leading to faster recovery and adaptation.
-   **Prioritized Sweeping**: This method intelligently allocates planning resources, focusing on 
