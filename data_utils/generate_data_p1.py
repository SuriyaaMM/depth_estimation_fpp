import argparse
import gc
import math
import os
import pathlib
import random
import sys

import numpy as np

if "--" in sys.argv:
    import bpy

    INSIDE_BLENDER = True
else:
    INSIDE_BLENDER = False

DATA_SPLITS = ["train", "test", "val"]
ROTATION_RANGE = (0, 358)
NUM_PHASES = 4
PROJECTOR_STRENGTH = (
    0.25  # base emission strength; tune so fringes peak at ~0.8-0.9 of full scale
)


if not INSIDE_BLENDER:
    import glob
    import queue
    import re
    import subprocess
    import threading
    import zlib

    import cv2

    # ------------------------------------------------------------------
    # Sensor model (applied to the rendered fringe TIFFs, outside Blender)
    # All magnitudes are multiplied by --imperfection_scale (0 disables).
    # ------------------------------------------------------------------
    FULL_WELL_E = 4000.0  # electrons at saturation (lower = noisier)
    ADC_BITS = 12  # camera bit depth; output is rescaled to 16-bit
    READ_NOISE_E = 3.0  # std of read noise in electrons (heavy-tailed, see below)

    def make_camera(model_seed, h, w, s):
        """Fixed-pattern properties of the 'camera': identical for every frame of a model."""
        rng = np.random.default_rng([model_seed, 0])

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        vignette = 1.0 - s * rng.uniform(0.02, 0.08) * r2

        # PRNU: pixel-to-pixel gain (white) + smooth low-frequency gain variation
        prnu = 1.0 + s * 0.004 * rng.standard_normal((h, w))
        low = cv2.GaussianBlur(
            rng.standard_normal((h, w)).astype(np.float32), (0, 0), 40
        )
        low /= low.std() + 1e-8
        prnu = prnu + s * 0.01 * low

        # Dark current: log-normal map + a few hot pixels + column offsets
        dark = s * 2.0 * rng.lognormal(0.0, 1.0, (h, w))
        hot = rng.random((h, w)) < 1e-4 * s
        dark = dark + hot * rng.exponential(60.0, (h, w))
        dark = dark + s * rng.normal(0.0, 1.5, (1, w))

        return {
            "gain": (vignette * prnu).astype(np.float32),
            "dark": dark.astype(np.float32),
            "ambient_frac": s
            * rng.uniform(0.005, 0.03),  # ambient light as fraction of full well
        }

    def apply_sensor(img01, cam, model_seed, frame_idx, s):
        """img01: float32 in [0,1], returns uint16 image."""
        h, w = img01.shape
        pose_rng = np.random.default_rng([model_seed, 1, frame_idx // NUM_PHASES])
        rng = np.random.default_rng([model_seed, 2, frame_idx])

        x = img01.astype(np.float32)

        # Optical blur (defocus): shared by the 4 phase frames of a pose
        sigma_blur = s * pose_rng.uniform(0.0, 0.6)
        if sigma_blur > 0.05:
            x = cv2.GaussianBlur(x, (0, 0), sigma_blur)

        # Sub-pixel vibration between frames (different for every frame)
        dx, dy = s * rng.normal(0.0, 0.08, 2)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        x = cv2.warpAffine(
            x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

        # Photon budget: larger imperfection scale = fewer electrons = more shot noise
        full_well = FULL_WELL_E / max(s, 0.25)

        exposure = 1.0 + s * rng.normal(0.0, 0.003)  # exposure/gain jitter
        ambient = cam["ambient_frac"] * full_well * (1.0 + s * rng.normal(0.0, 0.02))
        signal = x * full_well * cam["gain"] * exposure + cam["dark"] + ambient
        signal = np.clip(signal, 0.0, None)

        # Shot noise (Poisson, signal dependent -> not Gaussian)
        electrons = rng.poisson(signal).astype(np.float32)

        # Read noise: heavy-tailed (Student-t, df=4) scaled to the requested std
        df = 4.0
        read = (
            s * READ_NOISE_E * rng.standard_t(df, (h, w)) * math.sqrt((df - 2.0) / df)
        )
        # Row banding (temporal, per frame)
        row = s * rng.normal(0.0, 1.0, (h, 1))
        # Random telegraph / impulsive noise on a sparse set of pixels
        telegraph = (
            (rng.random((h, w)) < 3e-4 * s)
            * rng.choice([-1.0, 1.0], (h, w))
            * rng.exponential(20.0, (h, w))
        )
        electrons = electrons + read + row + telegraph

        # ADC: clip, quantize to ADC_BITS, rescale to 16-bit
        adc = np.clip(electrons / full_well, 0.0, 1.0)
        levels = 2**ADC_BITS - 1
        adc = np.round(adc * levels) / levels
        return np.round(adc * 65535.0).astype(np.uint16)

    def postprocess_model(images_dir, model_name, seed, s):
        if s <= 0:
            return
        files = sorted(glob.glob(os.path.join(images_dir, "*deformed_*.tif*")))
        if not files:
            print(f"[sensor] no fringe images found in {images_dir}")
            return

        model_seed = (seed * 1_000_003 + zlib.crc32(model_name.encode())) % (2**32)
        cam = None
        for f in files:
            m = re.search(r"deformed_(\d+)", os.path.basename(f))
            if not m:
                continue
            frame_idx = int(m.group(1))

            img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"[sensor] could not read {f}")
                continue
            if img.ndim == 3:
                img = img[..., 0]
            if np.issubdtype(img.dtype, np.integer):
                img01 = img.astype(np.float32) / np.iinfo(img.dtype).max
            else:
                img01 = np.clip(img.astype(np.float32), 0.0, 1.0)

            if cam is None:
                cam = make_camera(model_seed, img01.shape[0], img01.shape[1], s)

            out = apply_sensor(img01, cam, model_seed, frame_idx, s)
            cv2.imwrite(f, out)

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    def gpu_worker(
        blender_bin: pathlib.Path,
        blend_file: pathlib.Path,
        dir_out: pathlib.Path,
        plane_name: str,
        camera_name: str,
        projector_name: str,
        resolution: int,
        scale: float,
        loc_x: float,
        loc_y: float,
        degree_step: int,
        seed: int,
        imperfection: float,
        gpu_id: int,
        task_queue: queue.Queue,
    ):
        while not task_queue.empty():
            try:
                split, stl_path = task_queue.get_nowait()
            except queue.Empty:
                break

            model_name = pathlib.Path(stl_path).stem
            print(f"gpu : {gpu_id} | started: {model_name} ({split})")

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

            cmd = [
                os.path.expanduser(str(blender_bin)),
                "-b",
                str(blend_file),
                "--python-exit-code",
                "1",
                "-P",
                os.path.abspath(sys.argv[0]),
                "--",
                split,
                stl_path,
                os.path.abspath(dir_out),
                str(plane_name),
                str(camera_name),
                str(projector_name),
                str(resolution),
                str(scale),
                str(loc_x),
                str(loc_y),
                str(degree_step),
                str(seed),
                str(imperfection),
            ]

            result = subprocess.run(cmd, env=env)

            if result.returncode == 0:
                images_dir = os.path.join(
                    os.path.abspath(dir_out), split, model_name, "images1"
                )
                try:
                    postprocess_model(images_dir, model_name, seed, imperfection)
                except Exception as e:
                    print(
                        f"gpu : {gpu_id} | sensor post-process failed for {model_name}: {e}"
                    )
            else:
                print(
                    f"gpu : {gpu_id} | Blender failed for {model_name} (exit {result.returncode}); skipping post-process"
                )

            print(f"gpu : {gpu_id} | finished: {model_name} ({split})")

    def main_orchestrator(args):
        print(f"initialise cluster | num_gpus = {args.num_gpus}")

        task_queue = queue.Queue()
        for split in DATA_SPLITS:
            input_dir = os.path.join(args.dir_stl, split)
            if not os.path.exists(input_dir):
                continue

            for f in os.listdir(input_dir):
                if f.lower().endswith(".stl"):
                    task_queue.put((split, os.path.join(input_dir, f)))

        total_tasks = task_queue.qsize()
        print(f"total .stl models queued : {total_tasks}\n")

        threads = []
        for i in range(args.num_gpus):
            t = threading.Thread(
                target=gpu_worker,
                args=(
                    pathlib.Path(args.blender_bin),
                    pathlib.Path(args.blend_file),
                    pathlib.Path(args.dir_out),
                    args.blend_plane_name,
                    args.blend_camera_name,
                    args.blend_projector_name,
                    args.blend_resolution,
                    args.blend_scale,
                    args.blend_camera_location_x,
                    args.blend_camera_location_y,
                    args.degree_step,
                    args.seed,
                    args.imperfection_scale,
                    i,
                    task_queue,
                ),
            )
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

        print("Dataset generation complete.")

    if __name__ == "__main__":
        parser = argparse.ArgumentParser()
        parser.add_argument("--dir_stl", type=str, default="./data/stl")
        parser.add_argument(
            "--dir_out",
            type=str,
            default="./data/fringe_dataset_blender_emulation_added_noisy_environment",
        )
        parser.add_argument(
            "--blend_file", type=str, default="./data/phase_shifted_dataset.blend"
        )
        parser.add_argument(
            "--blender_bin",
            type=str,
            default="~/Downloads/blender-5.2.0-linux-x64/blender",
        )
        parser.add_argument("--num_gpus", type=int, default=4)
        parser.add_argument("--blend_plane_name", type=str, default="Screen")
        parser.add_argument("--blend_camera_name", type=str, default="Camera")
        parser.add_argument("--blend_projector_name", type=str, default="PosSpot")
        parser.add_argument("--blend_resolution", type=int, default=640)
        parser.add_argument("--blend_scale", type=float, default=0.1)
        parser.add_argument("--blend_camera_location_x", type=float, default=-9.87)
        parser.add_argument("--blend_camera_location_y", type=float, default=9.71)
        parser.add_argument("--degree_step", type=int, default=15)
        parser.add_argument(
            "--seed",
            type=int,
            default=0,
            help="base seed; every model derives its own reproducible stream",
        )
        parser.add_argument(
            "--imperfection_scale",
            type=float,
            default=1.0,
            help="multiplier on all simulated imperfections (0 = ideal, clean data)",
        )

        args = parser.parse_args()
        main_orchestrator(args)

else:
    import glob

    # ------------------------------------------------------------------
    # Scene helpers
    # ------------------------------------------------------------------
    def enable_blinded_gpu():
        scene = bpy.context.scene
        scene.cycles.device = "GPU"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for compute_type in ["OPTIX", "CUDA"]:
            try:
                prefs.compute_device_type = compute_type
                break
            except TypeError:
                continue
        prefs.get_devices()
        for device in prefs.devices:
            device.use = device.type != "CPU"

    def set_origin_to_mass_center(obj):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.origin_set(type="ORIGIN_CENTER_OF_VOLUME")

    def project_and_elevate_accurate(obj, plane_name, target_xy, gap=0.001):
        plane = bpy.data.objects.get(plane_name)
        if not plane:
            return
        bpy.context.view_layer.update()
        num_verts = len(obj.data.vertices)
        verts_local = np.zeros(num_verts * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", verts_local)
        verts_local = verts_local.reshape((num_verts, 3))
        mw = np.array(obj.matrix_world)
        verts_4d = np.c_[verts_local, np.ones(num_verts)]
        verts_world = np.dot(verts_4d, mw.T)
        min_x, max_x = np.min(verts_world[:, 0]), np.max(verts_world[:, 0])
        min_y, max_y = np.min(verts_world[:, 1]), np.max(verts_world[:, 1])
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        obj.location.x += target_xy[0] - center_x
        obj.location.y += target_xy[1] - center_y
        lowest_z = np.min(verts_world[:, 2])
        target_z = plane.location.z + gap
        obj.location.z += target_z - lowest_z
        bpy.context.view_layer.update()

    def setup_procedural_projector(light_data):
        """
        Wave texture -> Power (projector gamma) -> Emission.
        Returns the nodes that are modified per pose / per frame.
        """
        light_data.use_nodes = True
        tree = light_data.node_tree
        tree.nodes.clear()

        node_tc = tree.nodes.new(type="ShaderNodeTexCoord")
        node_wave = tree.nodes.new(type="ShaderNodeTexWave")
        node_wave.wave_type = "BANDS"
        node_wave.bands_direction = "X"
        node_wave.wave_profile = "SIN"

        node_gamma = tree.nodes.new(type="ShaderNodeMath")
        node_gamma.operation = "POWER"
        node_gamma.use_clamp = False
        node_gamma.inputs[1].default_value = 1.0

        node_emission = tree.nodes.new(type="ShaderNodeEmission")
        node_emission.inputs["Strength"].default_value = PROJECTOR_STRENGTH

        node_output = tree.nodes.new(type="ShaderNodeOutputLight")

        tree.links.new(node_tc.outputs["Normal"], node_wave.inputs["Vector"])
        tree.links.new(node_wave.outputs["Fac"], node_gamma.inputs[0])
        tree.links.new(node_gamma.outputs[0], node_emission.inputs["Color"])
        tree.links.new(node_emission.outputs["Emission"], node_output.inputs["Surface"])

        return {"wave": node_wave, "gamma": node_gamma, "emission": node_emission}

    # ------------------------------------------------------------------
    # File Output node helpers (Blender 4.x / 5.x compatible)
    # ------------------------------------------------------------------
    def ensure_output_item(node, item_name):
        """Make sure a new File Output node has at least one input item."""
        if hasattr(node, "file_output_items"):  # Blender 5.x
            if len(node.file_output_items) == 0:
                for sock_type in ("FLOAT", "COLOR", "RGBA"):
                    try:
                        node.file_output_items.new(sock_type, item_name)
                        break
                    except Exception:
                        continue
            if len(node.file_output_items) > 0:
                node.file_output_items[0].name = item_name
        elif hasattr(node, "file_slots"):  # Blender 4.x
            if len(node.file_slots) == 0:
                node.file_slots.new(item_name)

    def set_output_dir(node, path):
        if hasattr(node, "directory"):  # Blender 5.x
            node.directory = path
        else:
            node.base_path = path

    def is_multilayer(node):
        return node.format.file_format == "OPEN_EXR_MULTILAYER"

    def set_output_name(node, name):
        """
        Single-layer formats (e.g. Fringe_Output TIFF): the item name is the file prefix.
        Multilayer EXR: the node's file_name is the file prefix; the item name is a
        layer inside the file and stays fixed.
        """
        if is_multilayer(node):
            if hasattr(node, "file_name"):
                node.file_name = name
            elif hasattr(node, "base_path"):
                node.file_slots[0].path = name
        else:
            if hasattr(node, "file_output_items"):
                node.file_output_items[0].name = name
            else:
                node.file_slots[0].path = name

    def first_input(node):
        return node.inputs[0]

    # ------------------------------------------------------------------
    # Compositor
    # ------------------------------------------------------------------
    def build_compositor_tree(scene):
        tree = scene.compositing_node_group

        out_image = next(
            (
                n
                for n in tree.nodes
                if n.name == "Fringe_Output" or n.label == "Fringe_Output"
            ),
            None,
        )
        if not out_image:
            raise Exception(
                "CRITICAL: 'Fringe_Output' node not found! Please do not delete it from your .blend file."
            )

        out_image.format.file_format = "TIFF"
        out_image.format.color_mode = "BW"
        out_image.format.color_depth = "16"

        try:
            out_image.format.color_management = "OVERRIDE"
            out_image.format.view_settings.view_transform = "Standard"
            out_image.format.view_settings.look = "None"
        except Exception as e:
            print("Could not override output color management:", e)

        render_layers = next((n for n in tree.nodes if n.type == "R_LAYERS"), None)
        if not render_layers:
            render_layers = tree.nodes.new("CompositorNodeRLayers")

        # Remove leftovers (other File Output nodes, old ID masks)
        for node in list(tree.nodes):
            if (
                node.type == "OUTPUT_FILE" and node != out_image
            ) or node.type == "ID_MASK":
                tree.nodes.remove(node)

        # New File Output nodes are locked to EXR multilayer in this build,
        # so do NOT try to change their file_format.
        out_depth = tree.nodes.new("CompositorNodeOutputFile")
        out_mask = tree.nodes.new("CompositorNodeOutputFile")

        for n, item in ((out_depth, "Depth"), (out_mask, "Mask")):
            try:
                n.format.color_depth = "32"
            except Exception:
                pass
            ensure_output_item(n, item)

        id_mask = tree.nodes.new("CompositorNodeIDMask")
        id_mask.inputs[1].default_value = 1

        img_out = render_layers.outputs.get("Image")
        depth_out = render_layers.outputs.get("Depth") or render_layers.outputs.get("Z")
        idx_out = (
            render_layers.outputs.get("Object Index")  # Blender 5.x
            or render_layers.outputs.get("Index Object")
            or render_layers.outputs.get("IndexOB")
        )

        avail = list(render_layers.outputs.keys())
        if not idx_out:
            raise Exception(
                f"CRITICAL: Object Index pass not found! Available sockets: {avail}"
            )
        if not depth_out:
            raise Exception(
                f"CRITICAL: Depth pass not found! Available sockets: {avail}"
            )

        tree.links.new(img_out, first_input(out_image))
        tree.links.new(depth_out, first_input(out_depth))
        tree.links.new(idx_out, id_mask.inputs[0])
        tree.links.new(
            id_mask.outputs.get("Alpha") or id_mask.outputs[0], first_input(out_mask)
        )

        return out_image, out_depth, out_mask

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------
    def main_blender_worker():
        if "--" not in sys.argv:
            sys.exit(1)

        args = sys.argv[sys.argv.index("--") + 1 :]
        split = args[0]
        stl_path = args[1]
        OUTPUT_BASE = args[2]
        PLANE_NAME = args[3]
        CAMERA_NAME = args[4]
        PROJECTOR_NAME = args[5]
        RESOLUTION = int(args[6])
        SCALE = float(args[7])
        LOC_X = float(args[8])
        LOC_Y = float(args[9])
        DEGREE_STEP = int(args[10])
        SEED = int(args[11]) if len(args) > 11 else 0
        S = float(args[12]) if len(args) > 12 else 1.0  # imperfection scale

        model_name = pathlib.Path(stl_path).stem
        rng = random.Random(f"{SEED}-{model_name}")  # reproducible per model

        scene = bpy.context.scene
        scene.render.engine = "CYCLES"

        # Linear, un-tonemapped output so intensities are proportional to light
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0

        enable_blinded_gpu()

        view_layer = bpy.context.view_layer
        view_layer.use_pass_z = True
        view_layer.use_pass_object_index = True

        scene.render.resolution_x = RESOLUTION
        scene.render.resolution_y = RESOLUTION
        scene.frame_set(1)

        if CAMERA_NAME in bpy.data.objects:
            scene.camera = bpy.data.objects[CAMERA_NAME]

        out_image_node, out_depth_node, out_mask_node = build_compositor_tree(scene)

        proj = bpy.data.objects[PROJECTOR_NAME]
        pnodes = setup_procedural_projector(proj.data)
        wave_node = pnodes["wave"]
        gamma_node = pnodes["gamma"]
        emission_node = pnodes["emission"]

        images_dir = os.path.join(OUTPUT_BASE, split, model_name, "images1")
        depths_dir = os.path.join(OUTPUT_BASE, split, model_name, "depths1")
        masks_dir = os.path.join(OUTPUT_BASE, split, model_name, "masks1")

        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(depths_dir, exist_ok=True)
        os.makedirs(masks_dir, exist_ok=True)

        set_output_dir(out_image_node, images_dir)
        set_output_dir(out_depth_node, depths_dir)
        set_output_dir(out_mask_node, masks_dir)

        bpy.ops.object.select_all(action="DESELECT")
        bpy.ops.wm.stl_import(filepath=stl_path)

        obj = bpy.context.selected_objects[0]
        obj.scale = (SCALE, SCALE, SCALE)
        bpy.ops.object.transform_apply(scale=True)
        set_origin_to_mass_center(obj)

        obj.pass_index = 1

        if not obj.data.materials:
            mat = bpy.data.materials.new(name="Mat")
            obj.data.materials.append(mat)
        obj.data.materials[0].use_nodes = True

        global_img_idx = 0

        def rename_output(directory, prefix, target_name):
            # "*" in front: Blender 5.x may prepend the node's file_name to the item name
            matches = sorted(glob.glob(os.path.join(directory, f"*{prefix}*.*")))
            if matches:
                dst = os.path.join(directory, target_name)
                if os.path.exists(dst):
                    os.remove(dst)
                os.rename(matches[0], dst)

        for axis in ("X", "Y", "Z"):
            for i in range(
                int((ROTATION_RANGE[1] - ROTATION_RANGE[0]) / DEGREE_STEP) + 1
            ):
                angle = ROTATION_RANGE[0] + i * DEGREE_STEP
                obj.rotation_euler = (0, 0, 0)
                obj.location = (LOC_X, LOC_Y, 0)
                setattr(obj.rotation_euler, axis.lower(), math.radians(angle))
                project_and_elevate_accurate(obj, PLANE_NAME, (LOC_X, LOC_Y))

                # ---- per-pose properties (shared by the 4 phase frames) ----
                base_freq = rng.uniform(12.0, 18.0)
                # Projector gamma residual -> harmonic distortion of the sinusoid
                pose_gamma = 1.0 + S * rng.uniform(-0.08, 0.12)
                # Phase-step miscalibration (steps are not exactly 90 deg)
                step_scale = 1.0 + S * rng.gauss(0.0, 0.01)
                gamma_node.inputs[1].default_value = pose_gamma

                pose_idx = global_img_idx

                for phase_step in range(NUM_PHASES):
                    ideal_phase = (2.0 * math.pi * phase_step) / NUM_PHASES

                    # ---- per-frame differences ----
                    freq = base_freq * (
                        1.0 + S * rng.gauss(0.0, 0.002)
                    )  # small frequency shifts
                    phase_offset = ideal_phase * step_scale + S * rng.gauss(
                        0.0, 0.02
                    )  # ~1 deg jitter
                    strength = PROJECTOR_STRENGTH * (
                        1.0 + S * rng.gauss(0.0, 0.01)
                    )  # lamp flicker

                    wave_node.inputs["Scale"].default_value = freq
                    wave_node.inputs["Phase Offset"].default_value = phase_offset
                    emission_node.inputs["Strength"].default_value = strength
                    bpy.context.view_layer.update()

                    set_output_name(out_image_node, f"deformed_{global_img_idx:04d}_")
                    set_output_name(out_depth_node, f"depth_{pose_idx:04d}_")
                    set_output_name(out_mask_node, f"mask_{pose_idx:04d}_")

                    out_depth_node.mute = phase_step != 0
                    out_mask_node.mute = phase_step != 0

                    bpy.ops.render.render(write_still=False)

                    rename_output(
                        images_dir,
                        f"deformed_{global_img_idx:04d}_",
                        f"deformed_{global_img_idx:04d}.tiff",
                    )

                    if phase_step == 0:
                        rename_output(
                            depths_dir,
                            f"depth_{pose_idx:04d}_",
                            f"depth_{pose_idx:04d}.exr",
                        )
                        rename_output(
                            masks_dir,
                            f"mask_{pose_idx:04d}_",
                            f"mask_{pose_idx:04d}.exr",
                        )

                    global_img_idx += 1

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.ops.object.delete()
        for block in bpy.data.meshes:
            if block.users == 0:
                bpy.data.meshes.remove(block)
        gc.collect()

    if __name__ == "__main__":
        main_blender_worker()
