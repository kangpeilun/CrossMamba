CrossMamba is a density-aware coarse-to-fine framework for cross-source forest point cloud registration, i.e. aligning TLS, ULS, and photogrammetric scans of the same forest scene. A KPConv-FPN backbone extracts coarse and fine features. The regional point fractions of the two inputs are then converted into channel-wise weights on their coarse features by a density-aware gate, and an Interleaved Mamba Encoder with alternating intra-cloud and inter-cloud blocks exchanges information over Hilbert-serialised superpoints at linear cost in sequence length. Coarse superpoint matching and fine-level registration then recover the rigid transform.

## Installation

```bash
# dependencies beyond requirements.txt: torch / mamba_ssm / timm / addict
pip install torch torchvision
pip install mamba-ssm causal-conv1d
pip install timm addict easydict
pip install -r requirements.txt

# build the operator extension (produces crossmamba/ext*.so)
pip install -e .
```

`crossmamba/modules/ops/grid_subsample.py` and `radius_search.py` load the extension through `importlib.import_module('crossmamba.ext')`, so the extension name must match the package name.

## Quick start

```python
from configs.uls_tls_dongshan import make_cfg
from crossmamba.models import create_model
from crossmamba.datasets.registration.uls_tls.loader import train_valid_data_loader

cfg = make_cfg()
model = create_model(cfg).cuda()
train_loader, val_loader, neighbor_limits = train_valid_data_loader(cfg, distributed=False)
```
