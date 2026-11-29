import argparse
import pathlib
import re

import numpy as np
import tifffile
from tqdm import tqdm

SUPPORTED_EXTS = {".stl", ".obj", ".ply", ".off", ".gltf", ".glb"}


def sanitize_name(name: str) -> str:
    """Replaces spaces and special characters so output directory names are path-safe."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")


def generate_gmm_field(
    h: int,
    w: int,
    rng: np.random.Generator,
    min_gaussians: int = 3,
    max_gaussians: int = 8,
) -> np.ndarray:
    """Generates a smooth 2D GMM field normalized to [0, 1]."""
    y, x = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )

    n_gaussians = rng.integers(min_gaussians, max_gaussians + 1)
    field = np.zeros((h, w), dtype=np.float32)

    for _ in range(n_gaussians):
        weight = rng.uniform(-1.0, 1.0)
        mu_x = rng.uniform(-0.75, 0.75)
        mu_y = rng.uniform(-0.75, 0.75)
        sigma_x = rng.uniform(0.15, 0.45)
        sigma_y = rng.uniform(0.15, 0.45)
        theta = rng.uniform(0.0, np.pi)

        dx = x - mu_x
        dy = y - mu_y
        rx = dx * np.cos(theta) + dy * np.sin(theta)
        ry = -dx * np.sin(theta) + dy * np.cos(theta)

        field += weight * np.exp(-0.5 * ((rx / sigma_x) ** 2 + (ry / sigma_y) ** 2))

    f_min, f_max = field.min(), field.max()
    return ((field - f_min) / (f_max - f_min + 1e-8)).astype(np.float32)


import trimesh


def load_and_normalize_mesh(mesh_path: pathlib.Path) -> trimesh.Trimesh:
    """Loads a CAD mesh, centers it at the origin, and scales it to fit inside a unit sphere."""
    mesh = trimesh.load(str(mesh_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"Mesh has no triangles: {mesh_path}")

    mesh.apply_translation(-mesh.centroid)
    max_extent = np.max(mesh.extents)
    if max_extent > 0:
        mesh.apply_scale(1.4 / max_extent)
    return mesh


def render_cad_depth(
    base_mesh: trimesh.Trimesh,
    h: int,
    w: int,
    rng: np.random.Generator,
    cam_dist: float = 2.5,
    fov_deg: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Applies a random 3D rotation to the CAD mesh and raycasts a depth map."""
    mesh = base_mesh.copy()
    angles = rng.uniform(0.0, 2.0 * np.pi, size=3)
    R = trimesh.transformations.euler_matrix(*angles)
    mesh.apply_transform(R)

    # Build pinhole camera rays from eye=[0, 0, cam_dist] looking toward -Z
    fov_rad = np.deg2rad(fov_deg)
    half_h = np.tan(fov_rad / 2.0)
    half_w = half_h * (w / h)

    ys, xs = np.meshgrid(
        np.linspace(half_h, -half_h, h, dtype=np.float32),
        np.linspace(-half_w, half_w, w, dtype=np.float32),
        indexing="ij",
    )
    dirs = np.stack([xs, ys, -np.ones_like(xs)], axis=-1).reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origins = np.broadcast_to(
        np.array([0.0, 0.0, cam_dist], dtype=np.float32), dirs.shape
    )

    locs, index_ray, _ = mesh.ray.intersects_location(
        ray_origins=origins, ray_directions=dirs, multiple_hits=False
    )

    t_hit = np.full(h * w, np.inf, dtype=np.float32)
    if len(index_ray) > 0:
        dists = np.linalg.norm(locs - origins[index_ray], axis=1)
        t_hit[index_ray] = dists

    t_hit = t_hit.reshape(h, w)
    hit_mask = np.isfinite(t_hit)

    cad_height = np.zeros((h, w), dtype=np.float32)
    if hit_mask.any():
        valid_t = t_hit[hit_mask]
        elev = valid_t.max() - valid_t
        elev_max = elev.max()
        cad_height[hit_mask] = elev / elev_max if elev_max > 1e-8 else 0.5

    return cad_height, hit_mask


def synthesize_fringes(
    height_norm: np.ndarray,
    rng: np.random.Generator,
    f0: float,
    n_phases: int = 4,
    phase_sensitivity: float = 6.0 * np.pi,
    noise_std: float = 0.015,
) -> np.ndarray:
    """
    Synthesizes N phase-shifted fringe images with GMM-modulated illumination A(x,y) and B(x,y).
    Returns shape (n_phases, H, W) in float32 [0, 1].
    """
    h, w = height_norm.shape
    x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    carrier = 2.0 * np.pi * f0 * x_norm
    delta_phi = phase_sensitivity * height_norm

    A = 0.42 + 0.16 * generate_gmm_field(h, w, rng, min_gaussians=2, max_gaussians=4)
    B = 0.30 + 0.15 * generate_gmm_field(h, w, rng, min_gaussians=2, max_gaussians=4)

    fringes = np.empty((n_phases, h, w), dtype=np.float32)
    for p in range(n_phases):
        shift = (2.0 * np.pi * p) / n_phases
        noise = rng.normal(0.0, noise_std, size=(h, w)).astype(np.float32)
        img = A + B * np.cos(carrier + delta_phi + shift) + noise
        fringes[p] = np.clip(img, 0.0, 1.0)

    return fringes


def generate_split(
    cad_files: list[pathlib.Path],
    output_root: pathlib.Path,
    mode: str,
    samples_per_object: int,
    h: int,
    w: int,
    n_phases: int,
    freq_min: float,
    freq_max: float,
    gmm_bg_weight: float,
    seed: int,
):
    rng = np.random.default_rng(seed)
    mode_dir = output_root / mode

    for obj_idx, cad_path in enumerate(tqdm(cad_files, desc=f"Generating {mode}")):
        try:
            base_mesh = load_and_normalize_mesh(cad_path)
        except Exception as e:
            print(f"Skipping {cad_path}: {e}")
            continue

        obj_name = f"{obj_idx:04d}_{sanitize_name(cad_path.stem)}"
        obj_dir = mode_dir / obj_name
        depths_dir = obj_dir / "depths"
        images_dir = obj_dir / "images"
        depths_dir.mkdir(parents=True, exist_ok=True)
        images_dir.mkdir(parents=True, exist_ok=True)

        for sample_idx in range(samples_per_object):
            stripped_id = f"{obj_idx}_{sample_idx}"
            f0 = rng.uniform(freq_min, freq_max)

            cad_height, hit_mask = render_cad_depth(base_mesh, h, w, rng)
            gmm_bg = generate_gmm_field(h, w, rng) * gmm_bg_weight

            combined = np.where(
                hit_mask,
                gmm_bg_weight + (1.0 - gmm_bg_weight) * cad_height,
                gmm_bg,
            )
            c_min, c_max = combined.min(), combined.max()
            height_norm = (combined - c_min) / (c_max - c_min + 1e-8)

            # Inverse of evaluate_absolute: depths_abs = (74.0 - depths_abs) / 14.0
            depth_raw = (74.0 - 14.0 * height_norm).astype(np.float32)
            np.save(depths_dir / f"depth_{stripped_id}.npy", depth_raw)

            fringes = synthesize_fringes(height_norm, rng, f0=f0, n_phases=n_phases)
            sample_img_dir = images_dir / stripped_id
            sample_img_dir.mkdir(parents=True, exist_ok=True)

            for p in range(n_phases):
                tifffile.imwrite(sample_img_dir / f"phase_{p:02d}.tif", fringes[p])


def main():
    parser = argparse.ArgumentParser(
        description="Generate CAD + GMM FPP dataset from data/stl/{train,val,test}"
    )
    parser.add_argument(
        "--cad_dir", type=pathlib.Path, default=pathlib.Path("data/stl")
    )
    parser.add_argument(
        "--output_root",
        type=pathlib.Path,
        default=pathlib.Path("data/cad_gmm_phase_data2"),
    )
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--n_phases", type=int, default=4)
    parser.add_argument("--freq_min", type=float, default=12.0)
    parser.add_argument("--freq_max", type=float, default=18.0)
    parser.add_argument("--samples_per_object", type=int, default=20)
    parser.add_argument("--gmm_bg_weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for idx, mode in enumerate(["train", "val", "test"]):
        split_dir = args.cad_dir / mode
        if not split_dir.is_dir():
            print(f"Warning: {split_dir} not found, skipping {mode}.")
            continue

        cad_files = sorted(
            p
            for p in split_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        )
        if not cad_files:
            print(f"Warning: no CAD files found in {split_dir}, skipping {mode}.")
            continue

        generate_split(
            cad_files=cad_files,
            output_root=args.output_root,
            mode=mode,
            samples_per_object=args.samples_per_object,
            h=args.height,
            w=args.width,
            n_phases=args.n_phases,
            freq_min=args.freq_min,
            freq_max=args.freq_max,
            gmm_bg_weight=args.gmm_bg_weight,
            seed=args.seed + idx,
        )


if __name__ == "__main__":
    main()
