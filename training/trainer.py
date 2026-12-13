"""Interchangeable ranking models with Lightning and bounded-memory data loading.

Each worker materializes a chunk of Parquet feeds and a bounded batch queue.
Item embeddings remain memory-mapped. Run this file with --help for the CLI.
"""

import json
import time
from pathlib import Path

import click
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytorch_lightning as L
import torch
from loguru import logger
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from baselines.neural_baseline import CANDIDATE_COLUMNS, FLOAT_FEATURES, collate_feeds
from models.configs.baseline import TRAIN_CONFIG as BASELINE_TRAIN_CONFIG
from models.configs.selection import TRAIN_CONFIG
from data_loading.neural_history import HISTORY_COLUMNS, prepare_history
from models.registry import build_model, checkpoint_config, history_length_for, model_spec
from evaluation.ranking_metrics import NDCG_CUTOFFS, StreamingRankingMetrics
from tools.run_snapshot import capture_run
from training.losses import training_bce, loss_config, sampled_pairwise_loss


# Активный конфиг: models/configs/selection.py; настройки — в выбранном файле.


class FeedChunk:
    """Vectorize feature preparation for one bounded chunk, keeping feed boundaries."""

    def __init__(self, chunk, mapping, items, labeled, include_keys, history_length=0):
        counts = chunk["category_id"].list.len().to_numpy()
        self.offsets = np.insert(counts.cumsum(), 0, 0)
        columns = ["category_id", *FLOAT_FEATURES, "item_id__embedding_idx"]
        if labeled:
            columns.append("target")
        flat = chunk.select(columns).explode(columns)
        category = flat["category_id"].replace_strict(mapping, default=0, return_dtype=pl.Int64)
        self.category = torch.tensor(category.to_numpy())
        floats = torch.tensor(flat.select(FLOAT_FEATURES).to_numpy(), dtype=torch.float32)
        users = chunk["user_embedding"].list.to_array(128).to_numpy()
        self.users = F.normalize(torch.tensor(users, dtype=torch.float32), dim=1)
        self.targets = torch.tensor(flat["target"].to_numpy(), dtype=torch.float32) if labeled else None
        indices = flat["item_id__embedding_idx"].to_numpy()
        missing = indices == -1
        vectors = items[np.maximum(indices, 0)].astype(np.float32)
        vectors[missing] = 0
        self.features = torch.cat((floats, F.normalize(torch.from_numpy(vectors), dim=1),
                                   torch.from_numpy(missing)[:, None]), dim=1)
        self.keys = chunk.select("feed_id", "item_id").explode("item_id") if include_keys else None
        self.history = prepare_history(chunk, mapping, items, history_length) if history_length else None

    def __getitem__(self, index):
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        rows = slice(start, end)
        sample = {"inputs": (self.features[rows], self.category[rows], self.users[index],
                             self.targets[rows] if self.targets is not None else None)}
        if self.keys is not None:
            sample["keys"] = self.keys.slice(start, end - start)
        if self.history is not None:
            sample["history"] = tuple(value[index] for value in self.history)
        return sample


class FeedStream(IterableDataset):
    """Read the same sorted-file prefix as CandidateData, one chunk at a time.

    Workers own disjoint file subsets. Shuffling changes order, not selection.
    Training supports one device; prediction uses one sequential reader.
    """

    def __init__(self, split, max_feeds=0, chunk_feeds=256, mapping=None, shuffle=False, seed=42,
                 labeled=True, include_keys=False, history_length=0):
        super().__init__()
        if chunk_feeds < 1 or max_feeds < 0:
            raise ValueError("chunk_feeds must be positive; max_feeds must be nonnegative")
        self.split = Path(split)
        self.chunk_feeds = chunk_feeds
        self.mapping = mapping
        self.shuffle = shuffle
        self.seed = seed
        # A shared CPU scalar propagates the new shuffle epoch to persistent
        # worker copies without recreating their processes.
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.labeled = labeled
        self.include_keys = include_keys
        if not 0 <= history_length <= 256:
            raise ValueError("history_length must be between 0 and 256")
        self.history_length = history_length
        self.files = []
        self.feed_count = 0
        self.candidate_count = 0
        for path in sorted((self.split / "impressions").glob("*.parquet")):
            with pq.ParquetFile(path, pre_buffer=False) as source:
                required = {"feed_id", "user_embedding", *CANDIDATE_COLUMNS}
                if labeled:
                    required.add("target")
                if history_length:
                    required.update(HISTORY_COLUMNS)
                missing = required - set(source.schema_arrow.names)
                if missing:
                    raise ValueError(f"{path}: missing columns {sorted(missing)}")
                count = source.metadata.num_rows
            if max_feeds:
                count = min(count, max_feeds - self.feed_count)
            if count:
                self.files.append((path, count))
                self.feed_count += count
            if max_feeds and self.feed_count == max_feeds:
                break
        if not self.feed_count:
            raise ValueError(f"No feeds found in {self.split / 'impressions'}")

    def __len__(self):
        return self.feed_count

    @property
    def epoch(self):
        shared = getattr(self, "_shared_epoch", None)
        # Compatibility with dataset objects pickled by an already-running job
        # that started before the shared epoch counter was introduced.
        return int(shared.item()) if shared is not None else self.__dict__.get("epoch", 0)

    @epoch.setter
    def epoch(self, value):
        shared = getattr(self, "_shared_epoch", None)
        if shared is not None:
            shared.fill_(value)
        else:
            self.__dict__["epoch"] = value

    def chunks(self, columns, files=None):
        for path, count in self.files if files is None else files:
            with pq.ParquetFile(path, pre_buffer=False) as source:
                remaining = count
                for record in source.iter_batches(
                    batch_size=min(self.chunk_feeds, count), columns=columns, use_threads=False
                ):
                    chunk = pl.from_arrow(record.slice(0, min(remaining, record.num_rows)))
                    remaining -= len(chunk)
                    yield chunk
                    del chunk, record
                    if remaining == 0:
                        break

    def scan_categories(self, build_mapping=False):
        """One sequential pass over category lists; retain only a small vocabulary."""
        categories = set()
        self.candidate_count = 0
        columns = ["category_id"]
        if build_mapping and self.history_length:
            columns.append("history__category_id")
        for chunk in self.chunks(columns):
            counts = chunk["category_id"].list.len()
            if counts.null_count() or counts.min() == 0:
                raise ValueError("Each feed must contain at least one candidate")
            self.candidate_count += int(counts.sum())
            if build_mapping:
                categories.update(chunk["category_id"].explode().unique().to_list())
                if self.history_length:
                    categories.update(chunk["history__category_id"].list.slice(0, self.history_length)
                                      .explode().drop_nulls().unique().to_list())
            del chunk
        if build_mapping:
            if self.history_length:
                categories.discard(0)  # Unknown categories cannot be evidence of a match.
            self.mapping = {value: index + 1 for index, value in enumerate(sorted(categories))}

    def __iter__(self):
        if self.mapping is None:
            raise RuntimeError("Build the training category mapping before iterating")
        meta = json.loads((self.split / "item_embeddings" / "data.meta").read_text())
        items = np.memmap(self.split / "item_embeddings" / "data.memmap", mode="r",
                          dtype=meta["dtype"], shape=tuple(meta["shape"]), order=meta["order"])
        rng = np.random.default_rng(self.seed + self.epoch)
        files = list(self.files)
        worker = get_worker_info()
        if worker is not None:
            # Partition BEFORE shuffling: shard sizes and loader length stay
            # constant across epochs, and no two workers read the same feed.
            files = files[worker.id::worker.num_workers]
        if self.shuffle:
            rng.shuffle(files)
        columns = ["user_embedding", "category_id", *FLOAT_FEATURES, "item_id__embedding_idx"]
        if self.include_keys:
            columns.extend(["feed_id", "item_id"])
        if self.labeled:
            columns.append("target")
        if self.history_length:
            columns.extend(HISTORY_COLUMNS)
        for chunk in self.chunks(columns, files):
            prepared = FeedChunk(chunk, self.mapping, items, self.labeled, self.include_keys, self.history_length)
            order = rng.permutation(len(chunk)) if self.shuffle else range(len(chunk))
            del chunk
            for index in order:
                yield prepared[int(index)]
            del prepared


def collate_stream(samples):
    batch = {"inputs": collate_feeds([sample["inputs"] for sample in samples]),
             "candidate_count": sum(len(sample["inputs"][0]) for sample in samples)}
    if "keys" in samples[0]:
        batch["keys"] = pl.concat([sample["keys"] for sample in samples])
    if "history" in samples[0]:
        batch["history"] = tuple(torch.stack(values) for values in zip(*(sample["history"] for sample in samples)))
    return batch


def batch_to_device(batch, device):
    return {**batch, **{key: tuple(x.to(device, non_blocking=True) if x is not None else None for x in batch[key])
                       for key in ("inputs", "history") if key in batch}}


class FeedLoader(DataLoader):
    def __len__(self):
        if not self.num_workers:
            return super().__len__()
        # IterableDataset batching happens separately in each worker. Counting
        # ceil(total_feeds / batch_size) can omit workers' final partial batches.
        return sum(
            (sum(count for _, count in self.dataset.files[worker::self.num_workers])
             + self.batch_size - 1) // self.batch_size
            for worker in range(self.num_workers)
        )

    def __iter__(self):
        self.iteration_started = time.perf_counter()
        if self.dataset.shuffle:
            # Set the epoch BEFORE worker processes are spawned/prefetch begins.
            # Lightning's on_train_epoch_start runs too late for this.
            self.dataset.epoch = getattr(self, "_next_epoch", self.dataset.epoch)
            self._next_epoch = self.dataset.epoch + 1
        iterator = super().__iter__()
        device = getattr(self, "cuda_prefetch_device", None)
        return CudaPrefetchIterator(iterator, device) if device is not None else iterator


class CudaPrefetchIterator:
    """Keep one batch ahead on a copy stream, overlapping H2D with model execution.

    Runs in the main process only. Workers always produce CPU tensors. The
    compute stream waits for its batch's copy, and record_stream keeps device
    storage alive until consumers on the compute stream finish using it.
    """

    def __init__(self, source, device):
        self.source = source
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.pending = None
        self._preload()

    def __iter__(self):
        return self

    def _preload(self):
        batch = next(self.source, None)
        if batch is None:
            self.pending = None
            return
        with torch.cuda.stream(self.stream):
            self.pending = batch_to_device(batch, self.device)

    def __next__(self):
        if self.pending is None:
            raise StopIteration
        current = torch.cuda.current_stream(self.device)
        # Wait only for the current batch. Queue the next copy after this wait
        # so that it can overlap computation of the batch returned below.
        current.wait_stream(self.stream)
        batch = self.pending
        for key in ("inputs", "history"):
            for tensor in batch.get(key, ()):
                if tensor is not None:
                    tensor.record_stream(current)
        self._preload()
        return batch


def make_loader(dataset, batch_size, num_workers=0, prefetch_factor=1,
                pin_memory=False, persistent_workers=False, cuda_prefetch_device=None):
    if num_workers < 0 or prefetch_factor < 1:
        raise ValueError("num_workers must be nonnegative; prefetch_factor must be positive")
    options = {}
    if num_workers:
        # spawn avoids inheriting Polars thread locks or an initialized CUDA
        # runtime. The shared epoch counter also works with persistent workers.
        options = {"multiprocessing_context": "spawn", "prefetch_factor": prefetch_factor,
                   "persistent_workers": persistent_workers}
    loader = FeedLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory,
                        collate_fn=collate_stream, **options)
    if cuda_prefetch_device is not None and (not pin_memory or torch.device(cuda_prefetch_device).type != "cuda"):
        raise ValueError("CUDA prefetch requires a CUDA device and pin_memory=True")
    loader.cuda_prefetch_device = cuda_prefetch_device
    return loader


def candidate_bce_sum(logits, target, padding):
    """The same candidate BCE without CUDA boolean indexing/nonzero synchronization."""
    return F.binary_cross_entropy_with_logits(logits, target, reduction="none").masked_fill(padding, 0).sum()


class LightningRanker(L.LightningModule):
    """Shared training/metrics with configurable BCE and optional sampled pairwise loss."""

    def __init__(self, mapping, config):
        super().__init__()
        self.mapping = mapping
        self.config = config
        self.loss_settings = loss_config(config)
        self.loss_name = self.loss_settings["loss_name"]
        self.model = build_model(len(mapping), config)

    def forward(self, features, category, users, padding, history=None):
        if history_length_for(self.config):
            if history is None:
                raise ValueError("The selected model requires history tensors")
            return self.model(features, category, users, padding, history)
        return self.model(features, category, users, padding)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # IDs stay on CPU; only the current model minibatch goes to the GPU.
        return batch_to_device(batch, device)

    def on_train_epoch_start(self):
        self.train_total = torch.zeros(2, dtype=torch.float64, device=self.device)
        self.train_objective_total = torch.zeros(2, dtype=torch.float64, device=self.device)
        self.train_pairwise_total = torch.zeros(2, dtype=torch.float64, device=self.device)
        if self.loss_name == "candidate_bce_pairwise":
            self.pairwise_generator = torch.Generator(device=self.device)
            self.pairwise_generator.manual_seed((self.loss_settings["pairwise_seed"] + self.current_epoch) % 2**63)

    def on_validation_epoch_start(self):
        loader = self.trainer.val_dataloaders
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        self.validation_started = loader.iteration_started
        self.val_total = torch.zeros(2, dtype=torch.float64, device=self.device)
        self.val_ranking = StreamingRankingMetrics()

    def training_step(self, batch, batch_idx):
        features, category, users, padding, target = batch["inputs"]
        logits = self(features, category, users, padding, batch.get("history"))
        count = batch["candidate_count"]
        base_loss = "candidate_bce" if self.loss_name == "candidate_bce_pairwise" else self.loss_name
        loss, candidate_loss, objective_weight = training_bce(logits, target, padding, count, base_loss)
        self.train_total[0] += candidate_loss.detach().double() * count
        self.train_total[1] += count
        self.train_objective_total[0] += loss.detach().double() * objective_weight
        self.train_objective_total[1] += objective_weight
        if self.loss_name == "candidate_bce_pairwise":
            if self.loss_settings["pairwise_alpha"] == 0:
                pairwise = logits.new_zeros(())
                feed_count = (~padding).any(dim=1).sum()
            else:
                pairwise, feed_count = sampled_pairwise_loss(
                    logits, target, padding, self.loss_settings["pairwise_negatives"], self.pairwise_generator)
            self.train_pairwise_total[0] += pairwise.detach().double() * feed_count
            self.train_pairwise_total[1] += feed_count
            loss = loss + self.loss_settings["pairwise_alpha"] * pairwise
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if batch_idx + 1 == self.trainer.num_training_batches:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            # Lightning may initialize the next iterator after the epoch-start
            # hook, so read its current timestamp here rather than in that hook.
            self.train_seconds = time.perf_counter() - self.trainer.train_dataloader.iteration_started

    def validation_step(self, batch, batch_idx):
        features, category, users, padding, target = batch["inputs"]
        logits = self(features, category, users, padding, batch.get("history"))
        self.val_total[0] += candidate_bce_sum(logits, target, padding).double()
        self.val_total[1] += batch["candidate_count"]
        # Use the same float32 sigmoid scores as predict/submission. Transfer
        # only the current validation batch, never retain all validation scores.
        self.val_ranking.update(torch.sigmoid(logits).cpu().numpy(), target.cpu().numpy(), padding.cpu().numpy())

    def on_validation_epoch_end(self):
        self.log("val_logloss", self.val_total[0] / self.val_total[1], prog_bar=True)
        self.val_metrics = self.val_ranking.compute()
        for name in NDCG_CUTOFFS:
            self.log(f"val_{name}", self.val_metrics[name], prog_bar=name == "ndcg_at_30")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.val_seconds = time.perf_counter() - self.validation_started

    def predict_step(self, batch, batch_idx):
        features, category, users, padding = batch["inputs"][:4]
        return torch.sigmoid(self(features, category, users, padding, batch.get("history"))[~padding]).cpu()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.config["learning_rate"],
                                 weight_decay=self.config["weight_decay"])


class SaveRun(L.Callback):
    """Record local quality metrics and select model.pt by the configured metric."""

    def __init__(self, output, training, validation):
        self.output = output
        self.training = training
        self.validation = validation
        self.history = []
        self.best_loss = float("inf")
        self.best_value = None
        self.best_epoch = None
        self.best_metrics = None

    def on_train_epoch_end(self, trainer, module):
        metrics = {"epoch": trainer.current_epoch + 1,
                   "train_loss": (module.train_objective_total[0] / module.train_objective_total[1]).item(),
                   "train_logloss": (module.train_total[0] / module.train_total[1]).item(),
                   "val_logloss": (module.val_total[0] / module.val_total[1]).item(),
                   **{f"val_{name}": module.val_metrics[name] for name in NDCG_CUTOFFS},
                   "train_seconds": module.train_seconds, "val_seconds": module.val_seconds,
                   "train_feeds_per_second": len(self.training) / module.train_seconds}
        if module.loss_name == "candidate_bce_pairwise":
            metrics["train_pairwise_loss"] = (module.train_pairwise_total[0] /
                                               module.train_pairwise_total[1].clamp_min(1)).item()
            metrics["train_loss"] = (metrics["train_logloss"] +
                                     module.loss_settings["pairwise_alpha"] * metrics["train_pairwise_loss"])
        self.history.append(metrics)
        self.best_loss = min(self.best_loss, metrics["val_logloss"])
        monitor = module.config.get("checkpoint_metric", "val_logloss")
        value = metrics[monitor]
        improved = self.best_value is None or (value < self.best_value if monitor == "val_logloss"
                                               else value > self.best_value)
        if improved:
            self.best_value = value
            self.best_epoch = metrics["epoch"]
            self.best_metrics = metrics.copy()
            model_name, model_params = model_spec(module.config)
            torch.save({"state_dict": {key: value.detach().cpu() for key, value in module.model.state_dict().items()},
                        "categories_mapping": module.mapping, "epoch": metrics["epoch"],
                        "checkpoint_metric": monitor, "checkpoint_value": value,
                        "loss_name": module.loss_name,
                        "loss_params": module.loss_settings,
                        "model_name": model_name, "model_params": model_params},
                       self.output / "model.pt")
        (self.output / "run.json").write_text(json.dumps({
            "config": module.config, "history": self.history, "best_val_logloss": self.best_loss,
            "checkpoint_metric": monitor, "best_checkpoint_value": self.best_value,
            "best_epoch": self.best_epoch, "best_checkpoint_metrics": self.best_metrics,
            "val_feeds": len(self.validation),
            "train_candidates": self.training.candidate_count, "val_candidates": self.validation.candidate_count,
            "parameters": sum(p.numel() for p in module.parameters()),
        }, indent=2) + "\n")
        logger.info(metrics)


class WritePredictions(L.Callback):
    """Flush each prediction batch to Parquet without keeping a list of scores."""

    def __init__(self, output):
        self.output = output
        self.writer = None
        self.rows = 0

    def on_predict_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        table = batch["keys"].with_columns(pl.Series("score", outputs.numpy())).to_arrow()
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.output, table.schema, compression="zstd")
        self.writer.write_table(table)
        self.rows += table.num_rows

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def make_trainer(device, **kwargs):
    return L.Trainer(accelerator="gpu" if device == "cuda" else "cpu", devices=1,
                     precision="32-true", logger=False, enable_checkpointing=False,
                     num_sanity_val_steps=0, **kwargs)


@click.group(invoke_without_command=True)
@click.option("--device", type=click.Choice(["cpu", "cuda"]), default=TRAIN_CONFIG["device"], show_default=True)
@click.pass_context
def main(ctx, device):
    """Train/score the configured ranker. Without a command, start training."""
    torch.set_num_threads(TRAIN_CONFIG["threads"])
    if ctx.invoked_subcommand is None:
        ctx.invoke(train)


@main.command()
@click.option("--data", type=click.Path(exists=True, path_type=Path), default=TRAIN_CONFIG["data"], show_default=True)
@click.option("--output", type=click.Path(path_type=Path), default=TRAIN_CONFIG["output"], show_default=True)
@click.option("--chunk-feeds", type=click.IntRange(min=1), default=TRAIN_CONFIG["chunk_feeds"], show_default=True,
              help="Maximum feeds decoded into RAM per chunk (not a byte limit).")
@click.option("--batch-size", type=click.IntRange(min=1), default=TRAIN_CONFIG["batch_size"], show_default=True)
@click.option("--train-feeds", type=click.IntRange(min=0), default=TRAIN_CONFIG["train_feeds"], show_default=True,
              help="Use the first N feeds; 0 reads all train feeds.")
@click.option("--val-feeds", type=click.IntRange(min=0), default=TRAIN_CONFIG["val_feeds"], show_default=True,
              help="Use the first N feeds; 0 reads all validation feeds.")
@click.option("--epochs", type=click.IntRange(min=1), default=TRAIN_CONFIG["epochs"], show_default=True)
@click.option("--num-workers", type=click.IntRange(min=0), default=TRAIN_CONFIG["num_workers"], show_default=True)
@click.pass_context
def train(ctx, data, output, chunk_feeds, batch_size, train_feeds, val_feeds, epochs, num_workers):
    """Train with Lightning and select a checkpoint using local validation metrics."""
    if output.exists():
        raise FileExistsError(output)
    if TRAIN_CONFIG["checkpoint_metric"] not in {"val_logloss", *(f"val_{key}" for key in NDCG_CUTOFFS)}:
        raise click.ClickException("checkpoint_metric must be val_logloss, val_ndcg, val_ndcg_at_10 or val_ndcg_at_30")
    config = {**TRAIN_CONFIG, **ctx.parent.params, "data": str(data), "output": str(output),
              "chunk_feeds": chunk_feeds, "batch_size": batch_size, "train_feeds": train_feeds,
              "val_feeds": val_feeds, "epochs": epochs, "num_workers": num_workers,
              "shuffle": "files_per_worker_and_feeds_within_chunk"}
    try:
        config.update(loss_config(config))
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    L.seed_everything(config["seed"])
    history_length = history_length_for(config)
    training = FeedStream(data / "train", train_feeds, chunk_feeds, shuffle=True, seed=config["seed"],
                          history_length=history_length)
    logger.info("Scanning training categories one chunk at a time...")
    training.scan_categories(build_mapping=True)
    validation = FeedStream(data / "val", val_feeds, chunk_feeds, mapping=training.mapping,
                            history_length=history_length)
    validation.scan_categories()
    logger.info("Train: {} feeds, {} candidates; val: {} feeds, {} candidates; categories: {}",
                len(training), training.candidate_count, len(validation), validation.candidate_count, len(training.mapping))
    output.mkdir(parents=True, exist_ok=False)
    capture_run(output, config)
    module = LightningRanker(training.mapping, config)
    trainer = make_trainer(config["device"], max_epochs=epochs, callbacks=[SaveRun(output, training, validation)])
    loader_options = {"num_workers": num_workers, "prefetch_factor": config["prefetch_factor"],
                      "pin_memory": config["pin_memory"] and config["device"] == "cuda",
                      "persistent_workers": config["persistent_workers"],
                      "cuda_prefetch_device": (config["device"] if config["cuda_prefetch"]
                                               and config["pin_memory"] and config["device"] == "cuda" else None)}
    trainer.fit(module, train_dataloaders=make_loader(training, batch_size, **loader_options),
                val_dataloaders=make_loader(validation, batch_size, **loader_options))


@main.command()
@click.option("--data", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--model", "model_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--chunk-feeds", type=click.IntRange(min=1), default=TRAIN_CONFIG["chunk_feeds"], show_default=True)
@click.option("--batch-size", type=click.IntRange(min=1), default=TRAIN_CONFIG["batch_size"], show_default=True)
@click.pass_context
def predict(ctx, data, model_path, output, chunk_feeds, batch_size):
    """Stream all test feeds and write feed_id, item_id, score in their original order."""
    if output.exists():
        raise FileExistsError(output)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    mapping = checkpoint.get("categories_mapping")
    if mapping is None:
        mapping = {value: index + 1 for index, value in enumerate(checkpoint["categories"])}
    config = checkpoint_config(checkpoint, BASELINE_TRAIN_CONFIG)
    module = LightningRanker(mapping, config)
    module.model.load_state_dict(checkpoint["state_dict"])
    test = FeedStream(data / "test", chunk_feeds=chunk_feeds, mapping=mapping, labeled=False, include_keys=True,
                      history_length=history_length_for(config))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = WritePredictions(output)
    trainer = make_trainer(ctx.parent.params["device"], callbacks=[writer])
    try:
        trainer.predict(module, dataloaders=make_loader(
            test, batch_size, pin_memory=TRAIN_CONFIG["pin_memory"] and ctx.parent.params["device"] == "cuda"
        ), return_predictions=False)
    finally:
        writer.close()
    logger.info("Wrote {} candidates to {}", writer.rows, output)


if __name__ == "__main__":
    main()
