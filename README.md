# GA-PINN

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org) [![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)


This repository implements a Generative Adversarial Physics-Informed Neural Network (GA-PINN) for predicting turbulent channel flow. Our approach integrates Reynolds-Averaged Navier-Stokes (RANS) equations into adversarial training to achieve improved efficiency and accuracy compared to traditional PINNs, while approaching DNS-level accuracy at significantly reduced computational cost.

## Dataset

We use the [Johns Hopkins Turbulence Database](https://turbulence.idies.jhu.edu/datasets/wallBoundedTurbulence).

## Repository Structure

```
gapinn/
├── Data/
│   ├── AnalysisData/          # Processed training/testing datasets
│   │   ├── training5x5.csv    # Training data (1,750 points)
│   │   └── testing5x5.csv     # Testing data (750 points)
│   └── InputData/
│       └── first_gather.csv   # Raw gathered data from JHU
├── Scripts/
│   ├── AnalysisScripts/
│   │   └── pinn_test.ipynb    # Traditional PINN implementation for comparison
│   └── ProcessingScripts/
│       └── gather.ipynb       # Data collection from JHU database
├── Miscellaneous/
│   ├── gapoc.ipynb           # MAIN GA-PINN IMPLEMENTATION
│   ├── DEMO_Getdata_local.ipynb  # JHU data access demo
│   ├── load_test.ipynb       # Advanced data loading with derivatives
│   ├── residuals_test.ipynb  # Physics residuals validation
│   ├── difftest.ipynb        # Differentiation testing
│   ├── testscc.ipynb         # Cluster computing tests
│   └── testingset.ipynb      # Test set generation
├── Output/
│   └── Prelims/              # Preliminary results
│       ├── gapinn_5x5        # GA-PINN performance metrics
│       └── gapinn_pw_5x5     # GA-PINN with point weighting results
└── README.md
```

## Key Files

### 1. Main GA-PINN (`Miscellaneous/gapoc.ipynb`)
The core implementation featuring:
- Adversarial Training Loop: Generator vs Discriminator with physics constraints
- Adaptive Point Weighting: Dynamic β coefficients for focusing on difficult regions
- Multiple Loss Functions: 
  - Discriminator Loss: Binary cross-entropy for real/fake classification
  - Generator Loss: Adversarial loss + physics loss + data fidelity loss
  - Physics Loss: RANS equation residuals with point weighting

### 2. PINN Baseline (`Scripts/AnalysisScripts/pinn_test.ipynb`)
Traditional PINN implementation for performance comparison:
- Physics-informed loss with RANS equations
- Point weighting system
- Direct optimization without adversarial training

### 3. Data Pipeline (`Scripts/ProcessingScripts/gather.ipynb`)
Automated data collection from JHU Turbulence Database:
- Spatial sampling over channel domain
- Temporal evolution capture
- Derivative computation (gradients and Hessians)
- Train/test split generation

## Installation & Usage

### Prerequisites
```bash
pip install torch torchvision matplotlib numpy pandas
pip install --upgrade givernylocal  # For JHU database access
```

### Quick Start
1. Data Collection (optional):
   ```bash
   jupyter notebook Scripts/ProcessingScripts/gather.ipynb
   ```

2. Run GA-PINN Training:
   ```bash
   jupyter notebook Miscellaneous/gapoc.ipynb
   ```

3. Run PINN Baseline:
   ```bash
   jupyter notebook Scripts/AnalysisScripts/pinn_test.ipynb
   ```

### Key Hyperparameters
```python
eta_G = 1e-3        # Generator learning rate
eta_D = 5e-3        # Discriminator learning rate (5:1 ratio)
K = 2600            # Training epochs
q_coll = 0.1        # Point weighting parameter
Re = 20000          # Reynolds number
alpha = 0.8         # Physics vs data loss balance
```

## Useful Papers
- [Physics-Informed Neural Networks](https://arxiv.org/pdf/2402.03153)
- [GA-PINN vs PINN Comparison](https://arxiv.org/pdf/2205.08754)
- [RANS Applications](https://www.mdpi.com/2311-5521/8/2/43)

## Architecture

### Generator Network
```python
Input: [x, y, z, t', u₀, v₀, w₀, p₀, ∇u₀, ∇v₀, ∇w₀, ∇p₀] (30 parameters)
        ↓
Linear(30 → 128) → Tanh → Linear(128 → 64) → Tanh → Linear(64 → 29)
        ↓
Output: [u', v', w', p', ∇u', ∇v', ∇w', ∇p'] (29 predicted variables)
```

### Discriminator Network  
```python
Input: [Generator inputs + Real/Fake outputs] (59 parameters)
        ↓
Linear(59 → 128) → Tanh → Linear(128 → 64) → Tanh → Linear(64 → 1) → Sigmoid
        ↓
Output: Probability of data being real [0,1]
```

### Physics Loss (RANS Equations)
The physics loss incorporates the Reynolds-Averaged Navier-Stokes equations:

Continuity Equation:
```
∂u/∂x + ∂v/∂y + ∂w/∂z = 0
```

Momentum Equations:
```
∂u/∂t + u∂u/∂x + v∂u/∂y + w∂u/∂z = -∂p/∂x + (1/Re)(∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z²)
∂v/∂t + u∂v/∂x + v∂v/∂y + w∂v/∂z = -∂p/∂y + (1/Re)(∂²v/∂x² + ∂²v/∂y² + ∂²v/∂z²)  
∂w/∂t + u∂w/∂x + v∂w/∂y + w∂w/∂z = -∂p/∂z + (1/Re)(∂²w/∂x² + ∂²w/∂y² + ∂²w/∂z²)
```
