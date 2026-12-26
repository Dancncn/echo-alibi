"""下载训练用的公开数据。先写成 .part，核对无误才改成正式文件名，所以有正式文件名的一定完整。断了重新运行会接着下。"""

from __future__ import annotations

import hashlib
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..attacks import Archive, _part

CHUNK, WORKERS = 16 << 20, 4


def _patient(read, name: str):
    """镜像忙时会拒绝，多等几次。"""
    for wait in (5, 20, 60, 0):
        try:
            return read()
        except (RuntimeError, OSError, zipfile.BadZipFile) as exc:
            problem = exc
            time.sleep(wait)
    raise RuntimeError(f"{name} 没有下载完。请先检查能不能上网；能上网就换一个代理（环境变量 HTTPS_PROXY），"
                       f"再运行一次，会接着下载。原因：{problem}") from problem


def fetch(path: Path, url: str, size: int, md5: str, log=print) -> None:
    """下载一个文件，已有就跳过。"""
    if path.is_file():
        return
    read = lambda start, end: _patient(lambda: _part(url, start, end), path.name)  # noqa: E731
    if (total := read(0, 1)[1]) != size:
        raise RuntimeError(f"{path.name} 的大小不对：应为 {size} 字节，网上是 {total} 字节。请换一个代理再试；"
                           f"还是不行，就是官方换了文件，需要更新本程序。地址：{url}")
    (partial := path.with_name(path.name + ".part")).parent.mkdir(parents=True, exist_ok=True)
    with partial.open("ab") as file, ThreadPoolExecutor(WORKERS) as pool:
        for at in range(file.tell(), size, WORKERS * CHUNK):  # 一次只排几块，不占内存
            log(f"下载 {path.name}：{at / 1e6:.0f}/{size / 1e6:.0f} MB")
            starts = range(at, min(size, at + WORKERS * CHUNK), CHUNK)
            for data, _ in pool.map(lambda start: read(start, min(size, start + CHUNK)), starts):
                file.write(data)
    with partial.open("rb") as file:
        found = hashlib.file_digest(file, "md5").hexdigest()
    if found != md5:
        partial.unlink()
        raise RuntimeError(f"{path.name} 下载后内容不对，已经删掉。请再运行一次；还是不行就换一个代理")
    partial.replace(path)


def fetch_members(url: str, choose, folder: Path, log=print) -> None:
    """只取网上 zip 里 choose 挑中的文件，不下载整包。读取时会核对 zip 自带的校验码。"""
    archive = _patient(lambda: Archive(url), "数据包目录")
    missing = [name for name in choose(archive.zip.namelist()) if not (folder / name).is_file()]
    for done, name in enumerate(missing):
        if done % 25 == 0:
            log(f"从 {url} 取文件：{done}/{len(missing)} 个")
        (partial := folder / f"{name}.part").parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(_patient(lambda: archive.read(name), name))
        partial.replace(folder / name)
