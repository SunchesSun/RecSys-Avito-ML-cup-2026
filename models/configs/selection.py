"""Выбор конфига для команд обучения и оценки без дополнительных флагов."""

from importlib import import_module

# "lightning" — прежний эксперимент; "history_multiwindow" — несколько окон.
# "history_multiwindow_loss_control" — контроль BCE: 700 тыс. лент, 7 эпох.
# "history_multiwindow_feed_bce" — тот же бюджет, BCE с равным весом лент.
# "history_multiwindow_pairwise" — candidate BCE + 0.1 * pairwise, 16 отрицательных.
# "history_multiwindow_user_item" — pairwise 0.1 + явное сходство user–item.
# "history_multiwindow_event_types" — pairwise 0.1 + агрегаты истории по типам событий.
# "history_multiwindow_pairwise_w128" — pairwise 0.1, width=128, layers=2.
# "history_multiwindow_pairwise_full" — width=64, pairwise 0.1, полный train.
CONFIG_NAME = "history_multiwindow_pairwise_full"

TRAIN_CONFIG = import_module(f"models.configs.{CONFIG_NAME}").TRAIN_CONFIG
