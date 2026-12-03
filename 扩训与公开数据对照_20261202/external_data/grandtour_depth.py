"""Small GrandTour D435i range-read diagnostic. Writes aggregate statistics only.
Dependencies: requests, numpy, Pillow, PyYAML. The simulator and torch are not required.
"""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
import math

import numpy as np
from PIL import Image
import requests
import yaml


REPO = "leggedrobotics/grand_tour_dataset"
REV = "af6b6dd6f91696f8ec8c98134e195514834911b2"
CODE_REV = "ef8df8ab3a9452087ee02e0016a58f8a3db6da49"
MISSION = {
    "ETH-3": ("2024-10-01-12-00-49", "ETH Mainbuilding Outdoor"),
    "HÖB-2": ("2024-11-14-12-01-26", "Hoenggerberg Forest 2"),
    "SNOW-1": ("2024-11-03-07-52-45", "Jungfraujoch Snow 1"),
}
TAG = "depth_camera_front_upper"
ROS_TOPIC = "/anymal/depth_camera/front_upper/depth/image_rect_raw"
WINDOW_BYTES = 768 * 1024
FRACTIONS = (0.05, 0.18, 0.31, 0.44, 0.56, 0.69, 0.82, 0.95)
CAP = 35_000_000
SIM_FOV_DEG = (87.0, 58.0)
SIM_RANGE_M = (0.20, 4.0)


class PublicReader:
    def __init__(self, cache=None):
        self.cache = cache
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.received = 0
        self.cached = 0

    def read(self, url, byte_range=None, max_bytes=64_000):
        key = hashlib.sha256((url + repr(byte_range)).encode()).hexdigest()
        target = self.cache / key if self.cache is not None else None
        size = max_bytes if byte_range is None else byte_range[1] - byte_range[0] + 1
        if target is not None and target.is_file():
            buf = target.read_bytes()
            if len(buf) > size or (byte_range is not None and len(buf) != size):
                raise ValueError("Invalid private range cache")
            self.cached += len(buf)
            return buf
        if self.received + size > CAP:
            raise ValueError("Transfer budget exhausted")
        headers = {"Accept-Encoding": "identity"}
        params = {}
        if byte_range:
            start, end = byte_range
            headers["Range"] = f"bytes={start}-{end}"
            params["sample_start"] = start  # independent signed redirects for the requested range
        with self.session.get(url, params=params, headers=headers, stream=True, timeout=(12, 35)) as r:
            r.raise_for_status()
            if byte_range and (
                r.status_code != 206
                or not re.fullmatch(f"bytes {start}-{end}/[0-9]+", r.headers.get("Content-Range", ""))
            ):
                raise ValueError("Range unsupported or mismatched; declined a full archive download")
            announced = r.headers.get("Content-Length")
            if announced and int(announced) > size:
                raise ValueError("Unexpected response length")
            buf = r.raw.read(size + (0 if byte_range else 1))
            self.received += len(buf)
            if len(buf) > size or (byte_range and len(buf) != size):
                raise ValueError("Response exceeds the budget or is incomplete")
        if target is not None:
            target.write_bytes(buf)
        return buf


def first_complete_png(buf):
    for offset in range(0, len(buf) - 511, 512):
        head = buf[offset : offset + 512]
        if head[257:262] != b"ustar":
            continue
        try:
            info = tarfile.TarInfo.frombuf(head, "utf-8", "strict")
        except (tarfile.TarError, ValueError, UnicodeError):
            continue
        name = re.fullmatch(TAG + r"/([0-9]+)\.png", info.name)
        if not name or not info.isreg() or offset + 512 + info.size > len(buf):
            continue
        raw = buf[offset + 512 : offset + 512 + info.size]
        if raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[24:26] != bytes([16, 0]):
            raise ValueError("Expected a 16-bit grayscale PNG")
        with Image.open(BytesIO(raw)) as im:
            im.load()
            pixels = np.asarray(im)
        if pixels.ndim != 2 or pixels.dtype.kind not in "ui" or pixels.max() > 65535:
            raise ValueError("Unexpected depth encoding")
        return int(name.group(1)), hashlib.sha256(raw).hexdigest(), pixels
    raise ValueError("No complete depth member found in the fixed archive window")


def sensor_grid(camera, transform):
    w, h = camera["width"], camera["height"]
    mat = np.array(camera["P"], np.float64).reshape(3, 4)  # rectified image geometry
    if np.any(mat[:, 3]) or not np.allclose(mat[:, :3], np.asarray(camera["K"]).reshape(3, 3)):
        raise ValueError("Expected a zero-baseline rectified projection and consistent intrinsics")
    if any(camera["D"]):
        raise ValueError("Nonzero distortion requires an explicit rectification treatment")
    u = (2 * (np.arange(24) + 0.5) / 24 - 1) * math.tan(math.radians(SIM_FOV_DEG[0] / 2))
    v = (2 * (np.arange(12) + 0.5) / 12 - 1) * math.tan(math.radians(SIM_FOV_DEG[1] / 2))
    if transform["base_frame_id"] != "base" or transform["child_frame_id"] != TAG:
        raise ValueError("Unexpected D435i extrinsic frame convention")
    q = transform["rotation"]
    xq, yq, zq, wq = (q[k] for k in ("x", "y", "z", "w"))
    sk = np.array([[0.0, -zq, yq], [zq, 0.0, -xq], [-yq, xq, 0.0]])
    # Author elevation example, lines 427–430: invert the stored transform
    # when taking points from a depth image into the ANYmal base. We project
    # the reverse way, from a body-fixed Lite3 ray into the real optical frame.
    base_to_real = np.eye(3) + 2 * wq * sk + 2 * (sk @ sk)
    if not np.allclose(base_to_real.T @ base_to_real, np.eye(3), atol=1e-5) or base_to_real[2, 0] < 0.75:
        raise ValueError("Extrinsic rotation does not describe a forward optical axis")
    theta = np.deg2rad(20.0)
    u, v = np.meshgrid(u, v)
    body = np.stack((np.cos(theta) - v * np.sin(theta), -u, -np.sin(theta) - v * np.cos(theta)), axis=-1)
    real = body @ base_to_real.T
    rz = real[:, :, 2]
    xp = np.rint(mat[0, 0] * real[:, :, 0] / rz + mat[0, 2]).astype(int)
    yp = np.rint(mat[1, 1] * real[:, :, 1] / rz + mat[1, 2]).astype(int)
    inside = (rz > 0) & (xp >= 0) & (xp < w) & (yp >= 0) & (yp < h)
    # Clipping is solely for safe indexing; nonexistent rays are marked NaN.
    return (np.clip(yp, 0, h - 1), np.clip(xp, 0, w - 1)), rz, inside, base_to_real


def summarize_grid(grid):
    """All frames, equal weight; ranges are axial metres. Zero encodes missing."""
    d = np.asarray(grid, np.float32)
    ok = (d >= SIM_RANGE_M[0]) & (d <= SIM_RANGE_M[1])
    fractions = ok.mean(axis=(1, 2))
    lower = ok[:, -4:, 6:18].mean(axis=(1, 2))
    filtered = d[ok]
    # Sectors match adaptive_avg_pool2d(valid, (1,5)) in the model's sensor loss.
    sectors = [float(ok[:, :, i * 24 // 5 : ((i + 1) * 24 + 4) // 5].mean()) for i in range(5)]
    return dict(
        frames=len(d),
        rays=int(d.size),
        within_0p2_4m_fraction=float(ok.mean()),
        valid_fraction_frame_p10_p50_p90=np.quantile(fractions, [0.1, 0.5, 0.9]).tolist(),
        zero_fraction=float((d == 0.0).mean()),
        out_of_native_fov_fraction=float((~np.isfinite(d)).mean()),
        within_range_among_observable=float(ok.sum() / np.isfinite(d).sum()),
        lower_center_within_range_among_observable=float(
            ok[:, -4:, 6:18].sum() / np.isfinite(d[:, -4:, 6:18]).sum()
        ),
        positive_below_0p2m_fraction=float(((d > 0.0) & (d < 0.2)).mean()),
        beyond_4m_fraction=float((d > 4.0).mean()),
        lower_center_valid_fraction=float(lower.mean()),
        five_sector_valid_fraction=sectors,
        valid_depth_m_p10_p50_p90=(
            np.quantile(filtered, [0.1, 0.5, 0.9]).tolist() if filtered.size else None
        ),
        frames_below_input_coverage_threshold=int(((fractions < 0.12) | (lower < 0.18)).sum()),
    )


def sample_mission(reader, mission):
    stamp, title = MISSION[mission]
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{stamp}"
    listing = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{stamp}/images"
    items = json.loads(reader.read(listing))
    tar_bytes = next(entry["size"] for entry in items if entry["path"] == f"{stamp}/images/{TAG}.tar")
    source = yaml.safe_load(reader.read(f"{base}/metadata/{TAG}.yaml"))
    camera = yaml.safe_load(reader.read(f"{base}/metadata/{TAG}_caminfo.yaml"))["camera_info"]
    if source["topic"] != TAG or camera["frame_id"] != TAG:
        raise ValueError("Unexpected topic metadata")
    grid_index, axial_scale, observable, base_to_real = sensor_grid(camera, source["transform"])
    frames = []
    grids = []
    total_pixels = total_nonzero = total_in_band = 0
    for frac in FRACTIONS:
        start = (int(frac * tar_bytes) // 512) * 512
        end = min(start + WINDOW_BYTES, tar_bytes) - 1
        buf = reader.read(f"{base}/images/{TAG}.tar", (start, end))
        idx, digest, pixels = first_complete_png(buf)
        if pixels.shape != (camera["height"], camera["width"]):
            raise ValueError("PNG and camera_info dimensions disagree")
        # With aligned optical centres, z_real = z_virtual * rz for a
        # body-fixed ray. Translation/parallax at different robot mounts is not corrected.
        grid = np.where(
            observable, pixels[grid_index].astype(np.float64) * 0.001 / axial_scale, np.nan
        ).astype(np.float32)
        n = int(pixels.size)
        nz = int(np.count_nonzero(pixels))
        nb = int(np.count_nonzero((pixels >= 200) & (pixels <= 4000)))
        total_pixels += n
        total_nonzero += nz
        total_in_band += nb
        import_stats = summarize_grid(grid[None])
        frames.append(
            dict(
                source_frame=idx,
                png_sha256=digest,
                archive_range=[start, end],
                native_return_fraction=nz / n,
                native_in_band_fraction=nb / n,
                sampled_in_band_fraction=import_stats["within_0p2_4m_fraction"],
            )
        )
        grids.append(grid)
    if len({e["source_frame"] for e in frames}) != len(frames):
        raise ValueError("Fixed archive windows overlap in frame membership")
    data = np.asarray(grids)
    return (
        dict(
            mission_id=mission,
            name=title,
            recording=stamp,
            topic_tag=source["topic"],
            ros_topic=ROS_TOPIC,
            frame_id=camera["frame_id"],
            sensor="Intel RealSense D435i (ANYmal D)",
            unit="unsigned 16-bit axial millimetres, converted to metres using 1e-3",
            extrinsic_as_stored=source["transform"],
            base_to_native_optical_rotation=base_to_real.tolist(),
            virtual_rays_inside_native_fov=int(observable.sum()),
            virtual_lower_center_rays_inside_native_fov=int(observable[-4:, 6:18].sum()),
            width=camera["width"],
            height=camera["height"],
            K=camera["K"],
            P=camera["P"],
            D=camera["D"],
            native_return_fraction=total_nonzero / total_pixels,
            native_in_band_fraction=total_in_band / total_pixels,
            archive_total_bytes=tar_bytes,
            frame_samples=frames,
            grid=summarize_grid(data),
        ),
        data,
    )


def archived_dataset(kind, root, overlap):
    path = root / kind / "val.npz"
    with np.load(path, allow_pickle=False) as data:
        d = np.asarray(data["depth"], np.float32)
        if d.shape[1:] != (12, 24):
            raise ValueError("Expected 24x12 simulator depth")
        return {
            "split": "validation",
            "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "grid": summarize_grid(d),
            "common_fov_grid": summarize_grid(np.where(overlap[None], d, np.nan)),
        }


def compare_saved_reference(reference_path, sim_root):
    """Reconstruct common angular support from public calibration, with no remote I/O."""
    ref = json.loads(reference_path.read_text(encoding="utf-8"))
    if ref["repository"] != REPO or ref["revision"] != REV or set(ref["missions"]) != set(MISSION):
        raise ValueError("Real reference does not match the pinned GrandTour missions and revision")
    fovs = []
    for name, st in ref["missions"].items():
        if st["recording"] != MISSION[name][0] or len(st["frame_samples"]) != len(FRACTIONS):
            raise ValueError(f"Incomplete reference mission {name}")
        _, _, fov, _ = sensor_grid(st, st["extrinsic_as_stored"])
        fovs.append(fov)
    overlap = np.logical_and.reduce(fovs)
    if (
        int(overlap.sum()) != ref["common_fov_rays"]
        or int(overlap[-4:, 6:18].sum()) != ref["common_fov_lower_center_rays"]
    ):
        raise ValueError("Saved statistics and recomputed common angular support disagree")
    real = ref["common_fov_real"]
    sources = {}
    for kind in ("static", "rollout", "latency"):
        item = archived_dataset(kind, sim_root, overlap)
        with np.load(sim_root / kind / "val.npz", allow_pickle=False) as data:
            seeds = np.unique(data["layout_seed"])
            item["layout_count"] = int(len(seeds))
            item["layout_seed_range"] = [int(seeds.min()), int(seeds.max())]
            if "age_s" in data:
                ages, counts = np.unique(np.round(data["age_s"], 3), return_counts=True)
                item["depth_age_s_and_frame_counts"] = [
                    {"age_s": round(float(t), 3), "frames": int(n)} for t, n in zip(ages, counts)
                ]
        measured = item["common_fov_grid"]
        item["delta_vs_real"] = {
            "coverage_percentage_points": 100
            * (measured["within_range_among_observable"] - real["within_range_among_observable"]),
            "median_in_band_depth_m": measured["valid_depth_m_p10_p50_p90"][1]
            - real["valid_depth_m_p10_p50_p90"][1],
        }
        sources[kind] = item
    return dict(
        repository=REPO,
        revision=REV,
        real_aggregate_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        virtual_grid=[12, 24],
        common_fov_rays=int(overlap.sum()),
        common_fov_lower_center_rays=int(overlap[-4:, 6:18].sum()),
        valid_axial_depth_m=list(SIM_RANGE_M),
        common_fov_real=real,
        v3_validation=sources,
        network_payload_bytes=0,
        note="Compares archived depth inputs under a common camera-frame mask; no labels, transfer episodes or model outputs are read.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--saved-real",
        type=Path,
        help="Offline: compare saved real-calibration statistics to static, rollout and latency val.npz archives",
    )
    p.add_argument(
        "--sim-val-root",
        type=Path,
        help="Optional archive containing static/val.npz and rollout/val.npz",
    )
    p.add_argument(
        "--private-cache",
        type=Path,
        help="Optional private HTTP-range cache outside the public repository",
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh JSON output")
    if args.saved_real is not None:
        if args.sim_val_root is None:
            p.error("--saved-real requires --sim-val-root")
        result = compare_saved_reference(args.saved_real, args.sim_val_root)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        print("Compared all three validation streams using saved calibration; no remote I/O.")
        return
    reader = PublicReader(args.private_cache)
    stats = {}
    grids = []
    for mission in MISSION:
        stat, d = sample_mission(reader, mission)
        stats[mission] = stat
        grids.append(d)
    out = dict(
        repository=REPO,
        revision=REV,
        topic=ROS_TOPIC,
        missions=stats,
        source="ETH Zürich Robotic Systems Lab, GrandTour Dataset, Jonas Frey, Turcan Tuna et al.",
        data_license="Project website: CC BY-SA 4.0 for data and MIT for software. HF card tag: MIT.",
        method="First complete 16-bit PNG in each of 8 fixed, 512-byte-aligned TAR byte-fraction windows per mission. Not time-uniform sampling.",
        reprojection="Lite3 20-degree-down 24x12 body-frame rays -> GrandTour camera via mission extrinsics and rectified P. Nearest native pixels; axial depth re-expressed in the virtual camera. Out-of-FOV rays are distinguished from recorded zero depth; no translation or robot-motion correction.",
        archive_byte_fractions=FRACTIONS,
        requested_window_bytes=WINDOW_BYTES,
        network_payload_bytes=reader.received,
        private_cached_payload_bytes=reader.cached,
        cap_bytes=CAP,
        raw_data_in_report=False,
        overall_sensor_grid=summarize_grid(np.concatenate(grids)),
        sources={
            "dataset": f"https://huggingface.co/datasets/{REPO}/tree/{REV}",
            "authors_units": f"https://github.com/leggedrobotics/grand_tour_dataset/blob/{CODE_REV}/examples_hugging_face/scripts/generate_elevation_maps.py#L273",
            "authors_extrinsics": f"https://github.com/leggedrobotics/grand_tour_dataset/blob/{CODE_REV}/examples_hugging_face/scripts/generate_elevation_maps.py#L427-L430",
            "hardware_and_topics": "https://arxiv.org/html/2602.18164v1",
            "missions": "https://grand-tour.leggedrobotics.com/dataset",
            "license": "https://grand-tour.leggedrobotics.com/",
        },
    )
    # Non-observable rays carry NaN, whereas a sensor no-return carries 0.
    # Using the exact same angular support in both domains avoids confounding
    # sensor coverage with the unequal tilt/field of view.
    overlap = np.logical_and.reduce([np.isfinite(g).all(axis=0) for g in grids])
    out["common_fov_rays"] = int(overlap.sum())
    out["common_fov_lower_center_rays"] = int(overlap[-4:, 6:18].sum())
    out["common_fov_real"] = summarize_grid(np.where(overlap[None], np.concatenate(grids), np.nan))
    if args.sim_val_root:
        out["archived_simulation"] = {
            k: archived_dataset(k, args.sim_val_root, overlap) for k in ("static", "rollout")
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"Sampled {sum(map(len,grids))} real frames; response payload {reader.received} bytes; cached {reader.cached} bytes."
    )


if __name__ == "__main__":
    main()
