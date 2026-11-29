import math
import os

import bpy

# ==============================================================================
# CONFIGURATION
# ==============================================================================
STL_FILEPATH = "/mnt/DATA/EE23B054/BTP/fpp/data/stl/test/alien.stl"
OUTPUT_DIR = "./blender_synth_dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FREQUENCIES = [5.0, 15.0, 25.0]
PHASES_DEG = [0.0, 90.0, 180.0, 270.0]

# Generate sequential poses (X loop, then Y loop, then Z loop)
poses = []
for x in range(0, 360, 15):
    poses.append((x, 0, 0))
for y in range(15, 360, 15):
    poses.append((0, y, 0))
for z in range(15, 360, 15):
    poses.append((0, 0, z))

# ==============================================================================
# SCENE SETUP
# ==============================================================================
# Clean scene
bpy.ops.object.select_all(action="DESELECT")
for obj in bpy.context.scene.objects:
    obj.select_set(True)
bpy.ops.object.delete()

# Render Settings
bpy.context.scene.render.engine = "CYCLES"
bpy.context.scene.cycles.device = "GPU"
bpy.context.scene.cycles.samples = 32
bpy.context.scene.render.resolution_x = 1920
bpy.context.scene.render.resolution_y = 1080
bpy.context.scene.render.image_settings.file_format = "TIFF"
bpy.context.scene.render.image_settings.color_depth = "16"
bpy.context.scene.render.image_settings.color_mode = "BW"

# Black background
world = bpy.context.scene.world
bg_node = world.node_tree.nodes.get("Background")
if bg_node:
    bg_node.inputs[0].default_value = (0, 0, 0, 1)

# ==============================================================================
# OBJECT SETUP
# ==============================================================================
if os.path.exists(STL_FILEPATH):
    try:
        bpy.ops.wm.stl_import(filepath=STL_FILEPATH)
    except AttributeError:
        bpy.ops.import_mesh.stl(filepath=STL_FILEPATH)
else:
    bpy.ops.mesh.primitive_monkey_add(size=2.0)

target_obj = bpy.context.active_object
bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
target_obj.location = (0, 0, 0)
max_dim = max(target_obj.dimensions)
if max_dim > 0:
    target_obj.scale = (1.8 / max_dim, 1.8 / max_dim, 1.8 / max_dim)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
bpy.ops.object.shade_smooth()

# Material
mat = bpy.data.materials.new(name="TargetMaterial")
bsdf = mat.node_tree.nodes.get("Principled BSDF")
if bsdf:
    bsdf.inputs["Base Color"].default_value = (1, 1, 1, 1)
    bsdf.inputs["Roughness"].default_value = 1.0
target_obj.data.materials.append(mat)

# ==============================================================================
# CAMERA & PROJECTOR SETUP
# ==============================================================================
cam_data = bpy.data.cameras.new("MainCamera")
cam_obj = bpy.data.objects.new("MainCamera", cam_data)
bpy.context.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj
cam_obj.location = (0.0, -5.0, 0.0)
cam_obj.rotation_euler = (math.radians(90), 0.0, 0.0)

light_data = bpy.data.lights.new(name="ProjectorLight", type="SPOT")
light_data.energy = 1500.0
light_data.spot_size = math.radians(60)
light_obj = bpy.data.objects.new("ProjectorLight", light_data)
bpy.context.collection.objects.link(light_obj)
light_obj.location = (1.5, -5.0, 0.0)
light_obj.rotation_euler = (math.radians(90), 0.0, math.radians(15))

nodes = light_data.node_tree.nodes
links = light_data.node_tree.links
nodes.clear()
node_tex_coord = nodes.new("ShaderNodeTexCoord")
node_mapping = nodes.new("ShaderNodeMapping")
node_wave = nodes.new("ShaderNodeTexWave")
node_emission = nodes.new("ShaderNodeEmission")
node_output = nodes.new("ShaderNodeOutputLight")
node_wave.wave_type = "BANDS"
node_wave.wave_profile = "SIN"
links.new(node_tex_coord.outputs["Normal"], node_mapping.inputs["Vector"])
links.new(node_mapping.outputs["Vector"], node_wave.inputs["Vector"])
links.new(node_wave.outputs["Color"], node_emission.inputs["Color"])
links.new(node_emission.outputs["Emission"], node_output.inputs["Surface"])

# ==============================================================================
# COMPOSITOR (Blender 5.0+ API)
# ==============================================================================
# Enable the Z-Depth Pass on the View Layer (Required for the 'Depth' socket)
bpy.context.view_layer.use_pass_z = True

if not bpy.context.scene.compositing_node_group:
    bpy.context.scene.compositing_node_group = bpy.data.node_groups.new(
        name="CompositorTree", type="CompositorNodeTree"
    )
tree = bpy.context.scene.compositing_node_group
tree.nodes.clear()

rl_node = tree.nodes.new(type="CompositorNodeRLayers")
depth_out = tree.nodes.new(type="CompositorNodeOutputFile")
depth_out.directory = OUTPUT_DIR
depth_out.format.file_format = "OPEN_EXR_MULTILAYER"
depth_out.format.color_depth = "32"
tree.links.new(rl_node.outputs["Depth"], depth_out.inputs[0])

# ==============================================================================
# RENDER LOOP
# ==============================================================================
print(f"\n--- Starting Generation ({len(poses)} poses) ---")
for rx, ry, rz in poses:
    target_obj.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))
    bpy.context.view_layer.update()

    pose_str = f"rx{rx:03d}_ry{ry:03d}_rz{rz:03d}"

    # 1. Depth Map
    light_obj.hide_render = True
    depth_out.file_output_items[0].name = f"depth_{pose_str}_"
    bpy.ops.render.render(write_still=False)

    # 2. Fringes
    light_obj.hide_render = False
    for freq in FREQUENCIES:
        node_mapping.inputs["Scale"].default_value = (freq, freq, freq)
        for phase in PHASES_DEG:
            node_wave.inputs["Phase Offset"].default_value = math.radians(phase)
            bpy.context.view_layer.update()

            filepath = os.path.join(
                OUTPUT_DIR, f"fringe_{pose_str}_f{int(freq)}_p{int(phase)}.tif"
            )
            bpy.context.scene.render.filepath = filepath
            bpy.ops.render.render(write_still=True)

    print(f"Done pose: {pose_str}")
print("\n--- Dataset Generation Complete! ---")
