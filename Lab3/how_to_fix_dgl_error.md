# How to fix the DGL install error (Linux)

DGL is no longer actively released. Its Linux wheels on PyPI stop at **DGL 2.1.0 / Python 3.12 / torch 2.2.1**,
so it can't be installed next to a newer Python (3.13+) or torch. Make a separate environment just for Lab 3.

## 1. Create the environment

```bash
sudo dnf install python3.12
python3.12 -m venv ~/.venvs/lab3
~/.venvs/lab3/bin/pip install "torch==2.2.1" --index-url https://download.pytorch.org/whl/cpu
~/.venvs/lab3/bin/pip install "dgl==2.1.0" "torchdata==0.7.1" "numpy<2" "pandas<2.3" "scipy<1.14" \
    "scikit-learn<1.6" pydantic pyyaml matplotlib ipykernel
~/.venvs/lab3/bin/python -m ipykernel install --user --name lab3 --display-name "lab3 (py3.12, dgl)"
```

Why each pin:

| Package | Pin | Reason |
|---|---|---|
| `dgl` | `2.1.0` | Newest DGL with a Linux wheel on PyPI (2.2.1 is Windows-only there) |
| `torch` | `2.2.1` | DGL 2.1.0 ships its `graphbolt` library only for torch 2.0.0 – 2.2.1 |
| `torchdata` | `0.7.1` | Matches torch 2.2; newer versions removed `torchdata.datapipes`, which DGL imports |
| `numpy` | `<2` | torch 2.2 was built against NumPy 1 |
| `pandas`, `scipy`, `scikit-learn` | as above | Last versions that still work with NumPy 1 |
| `pydantic`, `pyyaml`, `pandas` | — | DGL imports them but doesn't declare them as dependencies |

The CPU build of torch is enough: the Amazon Photo graph has only 7,650 nodes.

## 2. Get the dataset (only if `data.dgl.ai` doesn't work)

`dgl.data.AmazonCoBuyPhotoDataset()` downloads from `data.dgl.ai`. If that fails with
`download failed, retrying`, download the same file from GitHub and put it where DGL looks for it:

```bash
mkdir -p ~/.dgl/amazon_co_buy_photo_b75d805d
curl -L -o ~/.dgl/amazon_co_buy_photo_b75d805d/amazon_co_buy_photo.npz \
    https://github.com/shchur/gnn-benchmark/raw/master/data/npz/amazon_electronics_photo.npz
```

## 3. Use it

1. In VS Code, open `Lab3-GNN.ipynb` and pick the **lab3 (py3.12, dgl)** kernel.
2. Delete or comment out the `!pip install dgl -f https://data.dgl.ai/...` cell.

Check that it works:

```bash
~/.venvs/lab3/bin/python -c "import dgl; d = dgl.data.AmazonCoBuyPhotoDataset(); print(dgl.__version__, d[0])"
```

Expected: `2.1.0` and a graph with 7650 nodes.
