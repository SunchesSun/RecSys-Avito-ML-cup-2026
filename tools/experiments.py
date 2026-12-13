"""Read existing run reports and build a local experiment catalog using stdlib only."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote


def read_json(path, warnings):
    try:
        value = path.read_text()
        result = json.loads(value)
        if not isinstance(result, dict):
            raise ValueError("expected JSON object")
        return result
    except (OSError, ValueError) as error:
        warnings.append(f"{path}: {error}")
        return {}


def collect_runs(root):
    records, warnings = [], []
    for directory in sorted(Path(root).iterdir()):
        if not directory.is_dir():
            continue
        report_path = directory / "run.json"
        config_path = directory / "config.json"
        if not report_path.exists() and not config_path.exists():
            continue
        report = read_json(report_path, warnings) if report_path.exists() else {}
        config = report.get("config", {})
        if not config and config_path.exists():
            config = read_json(config_path, warnings)
        history = report.get("history", [])
        selected = report.get("best_checkpoint_metrics", {})
        monitor = report.get("checkpoint_metric", config.get("checkpoint_metric", "val_logloss"))
        if not selected and history:
            candidates = [epoch for epoch in history if isinstance(epoch.get(monitor), (int, float))]
            if candidates:
                select = min if monitor == "val_logloss" else max
                selected = select(candidates, key=lambda epoch: epoch[monitor])
        if not selected:
            selected = report.get("metrics", {})  # CatBoost reports have no epoch history.
        best_epoch = report.get("best_epoch", selected.get("epoch"))
        full = {}
        val_path = directory / "val_metrics.json"
        if val_path.exists():
            validation = read_json(val_path, warnings)
            # A report for another saved epoch must not be presented as current.
            if (validation.get("split") == "val" and
                    (best_epoch is None or validation.get("checkpoint_epoch") == best_epoch)):
                full = validation.get("metrics", {})
            elif validation:
                warnings.append(f"{val_path}: split/epoch does not match selected checkpoint; omitted")
        records.append({
            "directory": directory, "model": config.get("model_name", "catboost" if "trees" in selected else "baseline"),
            "config": config, "epochs": len(history), "best_epoch": best_epoch,
            "monitor": monitor, "selected": selected, "evaluation": full,
            "val_feeds": report.get("val_feeds", selected.get("val_feeds", config.get("val_feeds"))),
        })
    return records, warnings


def render_report(records, warnings, destination):
    def link(path, label):
        relative = quote(Path(os.path.relpath(path, destination.parent)).as_posix(), safe="/.")
        return f"[{label}]({relative})"

    def number(value):
        return f"{value:.6f}" if isinstance(value, (int, float)) else "—"

    def count(value):
        return "весь" if value == 0 else (str(value) if value is not None else "—")

    lines = ["# Каталог экспериментов", "",
             f"Снимок отчётов: {datetime.now(timezone.utc).isoformat()}. Обновление: `python -m tools.experiments`.", "",
             "Количество записанных эпох не является проверкой состояния процесса. Активный запуск может ещё обновляться.",
             "NDCG выбранной эпохи относится к val этого запуска; отдельная оценка может использовать другой объём val.",
             "Я сравниваю запуски на одинаковых выборках с одним определением метрик. Результаты сайта веду отдельно.", "",
             "В Git я сохраняю run.json с конфигом и историей эпох, а также отдельные val-отчёты.",
             "Полные параметры каждого запуска доступны по ссылке в таблице.", "",
             "| Запуск | Модель / H | Эпох записано / план | Лучшая эпоха | Train / val (лент) | Критерий выбора | NDCG выбранной эпохи | Отдельный val: NDCG / лент |",
             "|---|---|---|---|---|---|---|---|"]
    for record in records:
        directory, config = record["directory"], record["config"]
        history = f" / {config.get('history_length', '—')}" if record["model"].startswith("history") else ""
        selected, evaluation = record["selected"], record["evaluation"]
        report_path = directory / "run.json"
        run_cell = link(report_path, directory.name) if report_path.exists() else f"`{directory.name}`"
        lines.append(f"| {run_cell} | {record['model']}{history} | "
                     f"{record['epochs']} / {config.get('epochs', '—')} | {record['best_epoch'] or '—'} | "
                     f"{count(config.get('train_feeds'))} / {count(record['val_feeds'])} | "
                     f"{record['monitor']} | "
                     f"{number(selected.get('val_ndcg'))} | "
                     f"{number(evaluation.get('ndcg'))} / {count(evaluation.get('groups'))} |")
    lines.append("")
    if warnings:
        lines += ["## Не удалось прочитать или сопоставить", "",
                  "Файл мог обновляться во время чтения. В таком случае я повторяю команду после записи очередной эпохи.", "",
                  *[f"- {warning}" for warning in warnings], ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/experiments.md"))
    args = parser.parse_args()
    records, warnings = collect_runs(args.runs)
    content = render_report(records, warnings, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(content)
    temporary.replace(args.output)
    print(f"Saved {len(records)} runs to {args.output}; warnings: {len(warnings)}")


if __name__ == "__main__":
    main()
