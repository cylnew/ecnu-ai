"""训练进度查看器：实时显示所有实验的训练进度。

用法：
    python status.py              # 显示所有 runs/*/ 的进度
    python status.py --watch      # 每 30 秒刷新一次（Ctrl+C 退出）
    python status.py --watch 10   # 每 10 秒刷新一次

原理：Trainer.fit() 每个 epoch 结束后会写 progress.json，
本脚本读取该文件即可看到实时进度，不受 stdout 缓冲影响。
对于没有 progress.json 的旧实验（如本次 E1/E2），会回退到
history.json / best_model.pth 时间戳来推断状态。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")


def fmt_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def read_progress(exp_dir: str) -> dict:
    """读取单个实验的进度，返回统一格式的字典。"""
    name = os.path.basename(exp_dir)
    prog_path = os.path.join(exp_dir, "progress.json")
    hist_path = os.path.join(exp_dir, "history.json")
    summ_path = os.path.join(exp_dir, "summary.json")
    testm_path = os.path.join(exp_dir, "test_metrics.json")
    ckpt_path = os.path.join(exp_dir, "best_model.pth")

    def load_json(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    # 1. 已完成：有 summary.json（main.py）或 test_metrics.json（experiments.py）
    summ = load_json(summ_path)
    if summ is not None and "test_acc" in summ:
        return {
            "name": name,
            "status": "done",
            "detail": (f"完成 test_acc={summ.get('test_acc', 0):.4f} "
                       f"(best_val={summ.get('best_val_acc', 0):.4f} @ep{summ.get('best_epoch', '?')})"),
        }
    testm = load_json(testm_path)
    if testm is not None:
        # 格式 A：trainer.evaluate_test() 写入（含 test_acc 顶层键）
        if "test_acc" in testm:
            return {
                "name": name,
                "status": "done",
                "detail": (f"完成 test_acc={testm.get('test_acc', 0):.4f} "
                           f"(best_val={testm.get('best_val_acc', 0):.4f} @ep{testm.get('best_epoch', '?')})"),
            }
        # 格式 B：evaluate.save_report() 写入（含 overall/per_class）
        if "overall" in testm:
            ov = testm["overall"]
            return {
                "name": name,
                "status": "done",
                "detail": (f"完成 test_acc={ov.get('overall_accuracy', 0):.4f} "
                           f"({ov.get('num_correct', '?')}/{ov.get('num_samples', '?')})"),
            }

    # 2. 进行中：有 progress.json（新版 train.py 每个 epoch 写入）
    if os.path.exists(prog_path):
        try:
            with open(prog_path, encoding="utf-8") as f:
                p = json.load(f)
            last = p.get("last_epoch") or {}
            return {
                "name": name,
                "status": "running",
                "detail": (f"ep {p.get('epoch')}/{p.get('total_epochs')} | "
                           f"train acc {last.get('train_acc', 0):.4f} | "
                           f"val acc {last.get('val_acc', 0):.4f} | "
                           f"best {p.get('best_val_acc', 0):.4f}@ep{p.get('best_epoch', '?')} | "
                           f"更新于 {p.get('updated_at', '?')}"),
            }
        except (OSError, ValueError):
            pass

    # 3. 回退：有 history.json（训练结束但未评估，或旧版写入）
    if os.path.exists(hist_path):
        try:
            with open(hist_path, encoding="utf-8") as f:
                h = json.load(f)
            hist = h.get("history", [])
            n = len(hist)
            total = h.get("config", {}).get("epochs", "?")
            if n > 0:
                last = hist[-1]
                return {
                    "name": name,
                    "status": "running?",
                    "detail": (f"ep {n}/{total} | val acc {last.get('val_acc', 0):.4f} | "
                               f"best {h.get('best_val_acc', 0):.4f} "
                               f"(history.json，无 progress.json，可能是旧版训练)"),
                }
        except (OSError, ValueError):
            pass

    # 4. 只有 checkpoint：刚启动
    if os.path.exists(ckpt_path):
        return {
            "name": name,
            "status": "running?",
            "detail": f"best_model.pth 更新于 {fmt_time(os.path.getmtime(ckpt_path))}（训练中，进度未知）",
        }

    # 5. 空目录：刚创建
    return {"name": name, "status": "starting", "detail": "目录已创建，等待第一个 epoch"}


def show_once() -> None:
    print(f"=== 训练进度 ({datetime.now().strftime('%H:%M:%S')}) ===")
    if not os.path.isdir(RUNS_DIR):
        print("runs/ 目录尚不存在。")
        return
    exps = sorted(d for d in os.listdir(RUNS_DIR)
                  if os.path.isdir(os.path.join(RUNS_DIR, d)))
    if not exps:
        print("暂无实验。")
        return
    for name in exps:
        info = read_progress(os.path.join(RUNS_DIR, name))
        print(f"[{info['status']:^9}] {info['name']:<20} {info['detail']}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="查看训练进度")
    parser.add_argument("--watch", nargs="?", const=30, default=None, type=int,
                        help="每 N 秒刷新一次（默认 30 秒）")
    args = parser.parse_args()

    if args.watch is None:
        show_once()
        return

    interval = max(args.watch, 5)
    print(f"每 {interval} 秒刷新一次，按 Ctrl+C 退出。\n")
    try:
        while True:
            show_once()
            time.sleep(interval)
    except KeyboardInterrupt:
        print("已退出。")


if __name__ == "__main__":
    main()
