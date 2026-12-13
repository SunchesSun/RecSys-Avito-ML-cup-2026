"""Evaluate a checkpoint locally on the complete labeled val split, in chunks."""

import json
from pathlib import Path

import click
import torch

from models.configs.baseline import TRAIN_CONFIG as BASELINE_TRAIN_CONFIG
from models.configs.evaluation import EVAL_CONFIG
from training.trainer import FeedStream, LightningRanker, make_loader, make_trainer
from evaluation.ranking_metrics import METRIC_DEFINITION
from models.registry import checkpoint_config, history_length_for, model_spec


# Настройки оценки: models/configs/evaluation.py.


def evaluate_checkpoint(data, model_path, device="cpu", batch_size=64, chunk_feeds=256):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    mapping = checkpoint.get("categories_mapping")
    if mapping is None:
        mapping = {value: index + 1 for index, value in enumerate(checkpoint["categories"])}
    config = checkpoint_config(checkpoint, BASELINE_TRAIN_CONFIG)
    module = LightningRanker(mapping, config)
    module.model.load_state_dict(checkpoint["state_dict"])
    # Always evaluate ALL val feeds, regardless of the training run's val_feeds.
    validation = FeedStream(Path(data) / "val", chunk_feeds=chunk_feeds, mapping=mapping,
                            history_length=history_length_for(config))
    loader = make_loader(validation, batch_size, pin_memory=device == "cuda")
    trainer = make_trainer(device, enable_progress_bar=False, enable_model_summary=False)
    trainer.validate(module, dataloaders=loader, verbose=False)
    quality = {**module.val_metrics, "logloss": (module.val_total[0] / module.val_total[1]).item()}
    model_name, model_params = model_spec(config)
    return {"split": "val", "data": str(Path(data).resolve()), "model": str(model_path),
            "model_name": model_name, "model_params": model_params,
            "checkpoint_epoch": checkpoint.get("epoch"), "metric_definition": METRIC_DEFINITION,
            "complete_validation": True, "metrics": quality}


@click.command()
@click.option("--data", type=click.Path(exists=True, path_type=Path), default=EVAL_CONFIG["data"], show_default=True)
@click.option("--model", "model_path", type=click.Path(exists=True, path_type=Path),
              default=EVAL_CONFIG["model"], show_default=True)
@click.option("--output", type=click.Path(path_type=Path), default=EVAL_CONFIG["output"],
              help="Default: val_metrics.json next to the checkpoint.")
@click.option("--device", type=click.Choice(["cpu", "cuda"]), default=EVAL_CONFIG["device"], show_default=True)
@click.option("--batch-size", type=click.IntRange(min=1), default=EVAL_CONFIG["batch_size"], show_default=True)
@click.option("--chunk-feeds", type=click.IntRange(min=1), default=EVAL_CONFIG["chunk_feeds"], show_default=True)
def main(data, model_path, output, device, batch_size, chunk_feeds):
    """Compute NDCG, NDCG@10, NDCG@30 and Logloss without uploading to the competition site."""
    output = output if output is not None else model_path.parent / "val_metrics.json"
    if output.exists():
        raise click.ClickException(f"Output already exists: {output}")
    torch.set_num_threads(EVAL_CONFIG["threads"])
    click.echo("Evaluating the complete val split in chunks...", err=True)
    result = evaluate_checkpoint(data, model_path, device, batch_size, chunk_feeds)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
