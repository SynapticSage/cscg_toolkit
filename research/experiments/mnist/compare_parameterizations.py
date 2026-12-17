"""
Softmax vs sqrt CHMM transitions in the three hybrid MNIST classifiers.

Same protocol as run_comparison.py (3 epochs, Adam lr 1e-3, 81 states, 9 symbols; the
soft model sees 100 batches of 32 per epoch), one model per process.

    python compare_parameterizations.py {spatial|sensory|soft} {softmax|sqrt} --seed 42
        --chmm-lr 0.01          learning rate of the CHMM's own parameters (default 1e-3; the same
                                number is a different step size in each parameterization)
        --normalize-emissions   soft only: log-softmax the encoder's emission weights. Without it
                                the likelihood term has no upper bound.
        --full-data             soft only: train on all 60,000 images per epoch in batches of 128, like
                                the hard models, instead of the original 100 batches of 32

Writes parameterization/<model>_<parameterization>_lr<chmm-lr>[_norm][_full]_<seed>.json.
"""

import argparse
import json
import os

import torch

from run_comparison import MNISTWithCHMM, MNISTWithCHMMSensory, MNISTWithCHMMSoft, get_mnist, run_experiment

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"spatial": MNISTWithCHMM, "sensory": MNISTWithCHMMSensory, "soft": MNISTWithCHMMSoft}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("parameterization", choices=["softmax", "sqrt"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--chmm-lr", type=float, default=1e-3)
    ap.add_argument("--normalize-emissions", action="store_true")
    ap.add_argument("--full-data", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    soft = args.model == "soft"
    capped = soft and not args.full_data
    train_loader, test_loader = get_mnist(batch_size=32 if capped else 128, num_workers=0,
                                          data_dir=os.path.join(HERE, "data"))
    model = MODELS[args.model](n_states=81, n_observations=9, dropout=0.5, parameterization=args.parameterization)
    if not soft:
        model.quantizer.fit_from_encoder(model, train_loader, torch.device("cpu"), max_batches=20)
    if args.normalize_emissions:
        model.obs_head = torch.nn.Sequential(model.obs_head, torch.nn.LogSoftmax(dim=-1))
    name = f"{args.model}_{args.parameterization}_lr{args.chmm_lr}{'_norm' * args.normalize_emissions}{'_full' * args.full_data}_{args.seed}"
    result = run_experiment(name, model, train_loader, test_loader, torch.device("cpu"), args.epochs,
                            max_train_batches=100 if capped else None, chmm_lr=args.chmm_lr)

    out = os.path.join(HERE, "parameterization")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name + ".json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"{name} SAVED", flush=True)


if __name__ == "__main__":
    main()
