#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import struct
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

KITTI_BASE_URL = "https://avg-kitti.s3.eu-central-1.amazonaws.com"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch a tiny real KITTI tracking sample.")
    parser.add_argument("--root", type=Path, default=Path("data/raw/kitti_tracking_sample"))
    parser.add_argument("--sequence", default="0000")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--skip-velodyne", action="store_true")
    args = parser.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    downloads = args.root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    _download_small_zip("data_tracking_calib.zip", downloads / "data_tracking_calib.zip")
    _download_small_zip("data_tracking_label_2.zip", downloads / "data_tracking_label_2.zip")
    _unzip(downloads / "data_tracking_calib.zip", args.root)
    _unzip(downloads / "data_tracking_label_2.zip", args.root)
    _extract_tracking_images(args.root, args.sequence, args.frames)
    if not args.skip_velodyne:
        _extract_tracking_velodyne(args.root, args.sequence, args.frames)
    print(f"KITTI tracking sample ready at {args.root}")


def _download_small_zip(name: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    url = f"{KITTI_BASE_URL}/{name}"
    request = urllib.request.Request(url, headers={"User-Agent": "apl-fetch/0.1"})
    with _open_with_retry(request) as src, destination.open("wb") as out:
        shutil.copyfileobj(src, out)


def _unzip(path: Path, destination: Path) -> None:
    with ZipFile(path) as archive:
        archive.extractall(destination)


def _extract_tracking_images(root: Path, sequence: str, frames: int) -> None:
    url = f"{KITTI_BASE_URL}/data_tracking_image_2.zip"
    _extract_tracking_members(
        url=url,
        root=root,
        sequence=sequence,
        frames=frames,
        member_dir="image_02",
        suffix=".png",
    )


def _extract_tracking_velodyne(root: Path, sequence: str, frames: int) -> None:
    url = f"{KITTI_BASE_URL}/data_tracking_velodyne.zip"
    _extract_tracking_members(
        url=url,
        root=root,
        sequence=sequence,
        frames=frames,
        member_dir="velodyne",
        suffix=".bin",
    )


def _extract_tracking_members(
    url: str,
    root: Path,
    sequence: str,
    frames: int,
    member_dir: str,
    suffix: str,
) -> None:
    entries = _remote_zip_entries(url)
    selected_entries = sorted(
        [
            entry
            for entry in entries
            if entry.name.startswith(f"training/{member_dir}/{sequence}/")
            and entry.name.endswith(suffix)
        ],
        key=lambda entry: entry.name,
    )[:frames]
    if len(selected_entries) < frames:
        raise RuntimeError(
            f"Only found {len(selected_entries)} {member_dir} frames for KITTI sequence {sequence}."
        )
    out_dir = root / "training" / member_dir / sequence
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in selected_entries:
        data = _remote_zip_entry_bytes(url, entry)
        out = root / "training" / Path(entry.name).relative_to("training")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        print(f"wrote {out}")


class ZipEntry:
    def __init__(
        self, name: str, method: int, compressed_size: int, size: int, local_offset: int
    ) -> None:
        self.name = name
        self.method = method
        self.compressed_size = compressed_size
        self.size = size
        self.local_offset = local_offset


def _remote_zip_entries(url: str) -> list[ZipEntry]:
    total_size = _remote_size(url)
    tail_start = max(0, total_size - 262_144)
    tail = _range(url, tail_start, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        raise RuntimeError("Could not find ZIP end-of-central-directory record.")
    fields = struct.unpack("<IHHHHIIH", tail[eocd_pos : eocd_pos + 22])
    cd_size = int(fields[5])
    cd_offset = int(fields[6])
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        locator_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        if locator_pos < 0:
            raise RuntimeError("Could not find ZIP64 locator.")
        zip64_eocd_offset = struct.unpack("<IIQI", tail[locator_pos : locator_pos + 20])[2]
        zip64_eocd = _range(url, zip64_eocd_offset, zip64_eocd_offset + 55)
        zip64_fields = struct.unpack("<IQHHIIQQQQ", zip64_eocd)
        cd_size = int(zip64_fields[8])
        cd_offset = int(zip64_fields[9])
    central_directory = _range(url, cd_offset, cd_offset + cd_size - 1)
    return _parse_central_directory(central_directory)


def _parse_central_directory(data: bytes) -> list[ZipEntry]:
    entries: list[ZipEntry] = []
    offset = 0
    while offset < len(data):
        if data[offset : offset + 4] != b"PK\x01\x02":
            raise RuntimeError(f"Bad central-directory record at offset {offset}.")
        fields = struct.unpack("<IHHHHHHIIIHHHHHII", data[offset : offset + 46])
        method = fields[4]
        compressed_size = fields[8]
        size = fields[9]
        name_len = fields[10]
        extra_len = fields[11]
        comment_len = fields[12]
        local_offset = fields[16]
        name = data[offset + 46 : offset + 46 + name_len].decode("utf-8")
        extra = data[offset + 46 + name_len : offset + 46 + name_len + extra_len]
        size, compressed_size, local_offset = _read_zip64_extra(
            extra, size, compressed_size, local_offset
        )
        entries.append(ZipEntry(name, method, compressed_size, size, local_offset))
        offset += 46 + name_len + extra_len + comment_len
    return entries


def _read_zip64_extra(
    extra: bytes, size: int, compressed_size: int, local_offset: int
) -> tuple[int, int, int]:
    if size != 0xFFFFFFFF and compressed_size != 0xFFFFFFFF and local_offset != 0xFFFFFFFF:
        return size, compressed_size, local_offset
    cursor = 0
    while cursor + 4 <= len(extra):
        header_id, data_size = struct.unpack("<HH", extra[cursor : cursor + 4])
        cursor += 4
        block = extra[cursor : cursor + data_size]
        cursor += data_size
        if header_id != 0x0001:
            continue
        block_cursor = 0
        if size == 0xFFFFFFFF:
            size = struct.unpack("<Q", block[block_cursor : block_cursor + 8])[0]
            block_cursor += 8
        if compressed_size == 0xFFFFFFFF:
            compressed_size = struct.unpack("<Q", block[block_cursor : block_cursor + 8])[0]
            block_cursor += 8
        if local_offset == 0xFFFFFFFF:
            local_offset = struct.unpack("<Q", block[block_cursor : block_cursor + 8])[0]
        break
    return int(size), int(compressed_size), int(local_offset)


def _remote_zip_entry_bytes(url: str, entry: ZipEntry) -> bytes:
    header = _range(url, entry.local_offset, entry.local_offset + 29)
    if header[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Bad local ZIP header for {entry.name}.")
    fields = struct.unpack("<IHHHHHIIIHH", header)
    name_len = fields[9]
    extra_len = fields[10]
    data_start = entry.local_offset + 30 + name_len + extra_len
    compressed = _range(url, data_start, data_start + entry.compressed_size - 1)
    if entry.method == ZIP_STORED:
        data = compressed
    elif entry.method == ZIP_DEFLATED:
        data = zlib.decompress(compressed, -15)
    else:
        raise RuntimeError(f"Unsupported ZIP compression method {entry.method}.")
    if len(data) != entry.size:
        raise RuntimeError(f"Extracted size mismatch for {entry.name}.")
    return data


def _remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "apl-fetch/0.1"})
    with _open_with_retry(request) as response:
        return int(response.headers["Content-Length"])


def _range(url: str, start: int, end: int) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start}-{end}", "User-Agent": "apl-fetch/0.1"},
    )
    with _open_with_retry(request) as response:
        return response.read()


def _open_with_retry(request: urllib.request.Request) -> Any:
    last_error: Exception | None = None
    for attempt in range(6):
        try:
            return urllib.request.urlopen(request, timeout=90)
        except Exception as error:  # pragma: no cover - network retry path
            last_error = error
            time.sleep(1.5 * (attempt + 1))
    if last_error is not None:
        raise last_error
    raise RuntimeError("unreachable")


if __name__ == "__main__":
    main()
