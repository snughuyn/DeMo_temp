"""Build a MISC teacher-target cache from separately trained ETRI checkpoints."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from hydra import compose, initialize
from hydra.utils import instantiate
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datamodule.av2_dataset import collate_fn
from src.utils.teacher_targets import cluster_teacher_predictions, teacher_target_keys


@torch.no_grad()
def generate_targets(args):
    with initialize(version_base=None, config_path="conf"):
        conf = compose(config_name=args.config, overrides=args.override)
    datamodule = instantiate(conf.datamodule.target)
    datamodule.setup("fit")
    dataset = datamodule.train_dataset
    if not dataset:
        raise ValueError(f"No training samples found in {dataset.data_folder}")
    loader = DataLoader(
        dataset, batch_size=datamodule.batch_size, num_workers=datamodule.num_workers,
        collate_fn=collate_fn, shuffle=False,
    )
    device = torch.device(args.device)
    model = instantiate(conf.model.target, pretrained_weights=None).net
    checkpoints = []
    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        checkpoints.append({key[4:]: value for key, value in state.items() if key.startswith("net.")})
        del state
    model.to(device).eval()

    targets = {}
    for batch in tqdm(loader, desc="Generating teacher targets"):
        keys = list(teacher_target_keys(batch))
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        trajectories, probabilities = [], []
        for state in checkpoints:
            model.load_state_dict(state)
            output = model(batch)
            trajectories.append(output["new_y_hat"])
            probabilities.append(output["new_pi"].float().softmax(dim=-1) / len(checkpoints))

        centers, confidence = cluster_teacher_predictions(
            torch.cat(trajectories, dim=1), torch.cat(probabilities, dim=1), args.num_targets
        )
        if not (centers.isfinite().all() and confidence.isfinite().all()):
            raise ValueError("A teacher produced non-finite trajectories or scores")
        for key, center, score in zip(keys, centers.cpu(), confidence.cpu()):
            targets[key] = (center.clone(), score.clone())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as file:
        temporary_path = Path(file.name)
    try:
        torch.save(targets, temporary_path)
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {len(targets)} agent/frame targets to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", default="config_ETRI_lane")
    parser.add_argument("--override", action="append", default=[], help="Hydra override, repeat as needed")
    parser.add_argument("--num-targets", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    unique_checkpoints = {path.resolve() for path in args.checkpoints}
    if len(unique_checkpoints) < 2 or len(unique_checkpoints) != len(args.checkpoints):
        parser.error("Provide at least two distinct DeMo teacher checkpoints")
    generate_targets(args)


if __name__ == "__main__":
    main()
