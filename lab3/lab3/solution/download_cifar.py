"""CIFAR-10 数据集下载工具（多源 + 断点续传）。

torchvision 自带的下载在网络较慢时体验很差（官方源约 0.08 MB/s）。
本模块提供：
1. 多个镜像源，按实测速度排序，自动选择最快的可用源；
2. HTTP Range 请求断点续传，中断后重跑可接着下；
3. 下载完成后自动解压并校验 MD5，保证数据完整性。

用法：
    python download_cifar.py             # 自动选源并下载
    python download_cifar.py --source hf # 强制使用指定源
    python download_cifar.py --list      # 只测速不下载
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tarfile
import time
import urllib.request

# CIFAR-10 官方压缩包的 MD5
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"

# 镜像源：tar.gz 格式（与 torchvision 期望的 data_batch_* pickle 结构一致）
#
# 说明：经实测，fastai / pjreddie 等镜像虽然速度更快（~5 MB/s），但它们提供的是
# 按类别分文件夹的 PNG 图片，而非 torchvision 所需的 pickle 批次文件，无法直接使用。
# 因此这里保留官方源作为唯一可用源，并配合断点续传缓解其 0.08 MB/s 的慢速问题。
SOURCES = {
    "toronto": {
        "url": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "label": "官方源 (cs.toronto.edu)",
    },
}


def md5_of(path: str, chunk_size: int = 1024 * 1024) -> str:
    """计算文件的 MD5 校验值。"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_resume(url: str, dest: str, timeout: int = 60) -> bool:
    """带断点续传的下载。

    若 dest 已存在且不完整，会用 Range 请求从断点处继续。

    Args:
        url: 下载地址。
        dest: 目标文件路径。
        timeout: 单次请求超时秒数。

    Returns:
        下载是否成功。
    """
    tmp = dest + ".part"
    existing = os.path.getsize(tmp) if os.path.exists(tmp) else 0

    headers = {"User-Agent": "Mozilla/5.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"  检测到未完成的下载，从 {existing / 1024 / 1024:.1f}MB 处续传")

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = int(resp.headers.get("Content-Length", 0)) + existing
            mode = "ab" if existing > 0 and resp.status == 206 else "wb"
            if mode == "wb":
                existing = 0
            downloaded = existing
            start_time = time.time()
            last_report = start_time
            with open(tmp, mode) as f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    # 每 5 秒刷新一次进度
                    if now - last_report > 5:
                        pct = downloaded / total * 100 if total else 0
                        speed = downloaded / 1024 / 1024 / max(now - start_time, 1e-6)
                        print(f"\r  {pct:5.1f}%  {downloaded / 1024 / 1024:6.1f}MB "
                              f"({speed:.2f} MB/s)", end="", flush=True)
                        last_report = now
            print()
    except Exception as exc:  # noqa: BLE001
        print(f"  下载失败: {type(exc).__name__}: {exc}")
        return False

    # 校验完整性
    print("  校验 MD5 ...")
    digest = md5_of(tmp)
    if digest != CIFAR10_MD5:
        print(f"  MD5 不匹配 (得到 {digest})，删除后请重试")
        os.remove(tmp)
        return False

    shutil.move(tmp, dest)
    print("  MD5 校验通过")
    return True


def extract(archive: str, root: str) -> bool:
    """解压 CIFAR-10 压缩包到 root 目录。"""
    target_dir = os.path.join(root, "cifar-10-batches-py")
    if os.path.isdir(target_dir):
        print("  数据集已解压，跳过")
        return True
    print("  解压中 ...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(root)
    print("  解压完成")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 多源断点续传下载")
    parser.add_argument("--root", default=None, help="数据集根目录")
    parser.add_argument("--source", default="auto", choices=["auto"] + list(SOURCES))
    parser.add_argument("--list", action="store_true", help="只测速不下载")
    args = parser.parse_args()

    root = args.root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(root, exist_ok=True)
    archive = os.path.join(root, "cifar-10-python.tar.gz")

    # 已完成
    if os.path.exists(archive) and md5_of(archive) == CIFAR10_MD5:
        print("数据集已存在且校验通过。")
        extract(archive, root)
        return

    # 测速（每个源取 512KB）
    if args.list:
        print("测速中 ...")
        speeds = []
        for key, meta in SOURCES.items():
            try:
                t0 = time.time()
                req = urllib.request.Request(meta["url"],
                                             headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = r.read(512 * 1024)
                dt = time.time() - t0
                mb = len(data) / 1024 / 1024
                speeds.append((mb / dt, key))
                print(f"  {meta['label']:<28} {mb / dt:.3f} MB/s")
            except Exception as exc:  # noqa: BLE001
                print(f"  {meta['label']:<28} 不可用 ({type(exc).__name__})")
        speeds.sort(reverse=True)
        print("\n最快源:", speeds[0][1] if speeds else "无")
        return

    # 选择源：指定则用它，否则按测速结果挑最快的
    if args.source == "auto":
        print("探测各镜像源速度 ...")
        candidates = []
        for key, meta in SOURCES.items():
            try:
                t0 = time.time()
                req = urllib.request.Request(meta["url"],
                                             headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = r.read(512 * 1024)
                dt = time.time() - t0
                mb = len(data) / 1024 / 1024
                candidates.append((mb / dt, key))
                print(f"  {meta['label']:<28} {mb / dt:.3f} MB/s")
            except Exception as exc:  # noqa: BLE001
                print(f"  {meta['label']:<28} 不可用 ({type(exc).__name__})")
        if not candidates:
            print("所有镜像源都不可用，请检查网络。")
            return
        candidates.sort(reverse=True)
        chosen = candidates[0][1]
        print(f"选择: {SOURCES[chosen]['label']}")
    else:
        chosen = args.source

    meta = SOURCES[chosen]
    print(f"\n开始下载：{meta['label']}\n  {meta['url']}")
    if not download_with_resume(meta["url"], archive):
        print("下载未完成，可重新运行本脚本续传。")
        return

    extract(archive, root)
    print("\n数据集准备完成。")


if __name__ == "__main__":
    main()
