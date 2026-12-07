"""Built-in presets: materials, project/scene presets, lighting presets and camera sensors.

Served by the API (``GET /api/presets``) so the frontend and the backend share one definition.
Each preset is a *partial* dict merged onto the corresponding pydantic model.
"""
from __future__ import annotations

import copy
from typing import Any

MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "Matte plastic": {"base_color": "#d0d0d0", "metallic": 0.0, "roughness": 0.6, "specular": 0.5},
    "Glossy plastic": {"base_color": "#d03030", "metallic": 0.0, "roughness": 0.15, "specular": 0.5, "coat": 0.3},
    "Translucent plastic": {"base_color": "#3a78e0", "metallic": 0.0, "roughness": 0.2, "transmission": 0.6,
                            "ior": 1.49},
    "Rubber": {"base_color": "#202020", "metallic": 0.0, "roughness": 0.9, "specular": 0.3},
    "Brushed metal": {"base_color": "#b8b8bc", "metallic": 1.0, "roughness": 0.35},
    "Polished metal": {"base_color": "#d8d8dc", "metallic": 1.0, "roughness": 0.05},
    "Painted metal": {"base_color": "#2a5caa", "metallic": 0.3, "roughness": 0.35, "coat": 0.5},
    "Glass": {"base_color": "#ffffff", "metallic": 0.0, "roughness": 0.0, "transmission": 1.0, "ior": 1.5},
    "Frosted glass": {"base_color": "#f0f4f8", "metallic": 0.0, "roughness": 0.35, "transmission": 1.0, "ior": 1.5},
    "Wood": {"base_color": "#8b5a2b", "metallic": 0.0, "roughness": 0.65,
             "randomization": {"cc_texture": {"enabled": True, "filters": ["Wood"], "probability": 1.0}}},
    "Ceramic": {"base_color": "#f4f1ea", "metallic": 0.0, "roughness": 0.1, "coat": 0.8, "coat_roughness": 0.05},
    "Cardboard": {"base_color": "#a77d4f", "metallic": 0.0, "roughness": 0.85,
                  "randomization": {"cc_texture": {"enabled": True, "filters": ["Cardboard"], "probability": 1.0}}},
    "Paper": {"base_color": "#f2efe6", "metallic": 0.0, "roughness": 0.9, "subsurface": 0.05},
    "Fabric": {"base_color": "#5a6b7d", "metallic": 0.0, "roughness": 0.95, "sheen": 0.6,
               "randomization": {"cc_texture": {"enabled": True, "filters": ["Fabric"], "probability": 1.0}}},
    "Emissive": {"base_color": "#ffffff", "emission_color": "#ffd080", "emission_strength": 5.0, "roughness": 0.5},
}

SENSOR_PRESETS: dict[str, dict[str, Any]] = {
    "Generic 640x480": {"width": 640, "height": 480, "mode": "fov", "fov_deg": 60.0},
    "Generic 1080p": {"width": 1920, "height": 1080, "mode": "fov", "fov_deg": 70.0},
    "Intel RealSense D435 (color 1280x720)": {"width": 1280, "height": 720, "mode": "K",
                                              "K": [[909.0, 0, 640.0], [0, 909.0, 360.0], [0, 0, 1]]},
    "Intel RealSense D435 (640x480)": {"width": 640, "height": 480, "mode": "K",
                                       "K": [[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1]]},
    "Intel RealSense D415 (color 1280x720)": {"width": 1280, "height": 720, "mode": "K",
                                              "K": [[925.0, 0, 640.0], [0, 925.0, 360.0], [0, 0, 1]]},
    "Azure Kinect (color 1280x720)": {"width": 1280, "height": 720, "mode": "K",
                                      "K": [[612.0, 0, 638.0], [0, 612.0, 367.0], [0, 0, 1]]},
    "Azure Kinect (depth NFOV 640x576)": {"width": 640, "height": 576, "mode": "K",
                                          "K": [[504.0, 0, 320.0], [0, 504.0, 288.0], [0, 0, 1]]},
    "Zivid 2 (1944x1200)": {"width": 1944, "height": 1200, "mode": "K",
                            "K": [[1780.0, 0, 972.0], [0, 1780.0, 600.0], [0, 0, 1]]},
    "Full-frame 50mm (1920x1280)": {"width": 1920, "height": 1280, "mode": "focal", "focal_mm": 50.0,
                                    "sensor_width_mm": 36.0},
}

LIGHTING_PRESETS: dict[str, dict[str, Any]] = {
    "Studio": {"hdri_lighting": True, "world_strength_scale": 0.6, "lights": [
        {"type": "AREA", "count": {"min": 1, "max": 1}, "distance": {"min": 1.0, "max": 1.0},
         "elevation": {"min": 45, "max": 45}, "azimuth": {"min": -45, "max": -45}, "energy": {"min": 150, "max": 150},
         "color_mode": "temperature", "temperature": {"min": 5600, "max": 5600}, "size": 0.8},
        {"type": "AREA", "count": {"min": 1, "max": 1}, "distance": {"min": 1.2, "max": 1.2},
         "elevation": {"min": 30, "max": 30}, "azimuth": {"min": 135, "max": 135}, "energy": {"min": 60, "max": 60},
         "color_mode": "temperature", "temperature": {"min": 6500, "max": 6500}, "size": 1.0}]},
    "Random": {"hdri_lighting": True, "world_strength_scale": 1.0, "lights": [
        {"type": "POINT", "count": {"min": 0, "max": 3}, "distance": {"min": 0.8, "max": 2.0},
         "elevation": {"min": 15, "max": 85}, "azimuth": {"min": -180, "max": 180},
         "energy": {"min": 20, "max": 400}, "color_mode": "temperature", "temperature": {"min": 2700, "max": 9000},
         "size": 0.1}]},
    "Harsh single light": {"hdri_lighting": True, "world_strength_scale": 0.15, "lights": [
        {"type": "SPOT", "count": {"min": 1, "max": 1}, "distance": {"min": 1.0, "max": 1.5},
         "elevation": {"min": 40, "max": 70}, "azimuth": {"min": -180, "max": 180}, "energy": {"min": 400, "max": 800},
         "color_mode": "temperature", "temperature": {"min": 5000, "max": 6000}, "size": 0.0, "spot_angle": 40}]},
    "Soft ambient": {"hdri_lighting": True, "world_strength_scale": 1.3, "lights": []},
}

# Project presets only touch scene/lighting/camera/output; objects are kept.
PROJECT_PRESETS: dict[str, dict[str, Any]] = {
    "Tabletop upright objects": {
        "pose_mode": "upright",
        "scene": {"support": {"type": "plane", "size_x": 1.2, "size_y": 1.2,
                              "material": {"mode": "random_cc_texture", "filters": ["Wood", "Plastic", "Fabric",
                                                                                     "Marble", "Tiles", "Paper"]}},
                  "background": {"mode": "random_hdri"},
                  "distractors": {"enabled": False}},
        "lighting": LIGHTING_PRESETS["Random"],
        "camera": {"mode": "shell", "distance": {"min": 0.5, "max": 0.9}, "elevation": {"min": 20, "max": 60},
                   "azimuth": {"min": -180, "max": 180}, "roll": {"min": -5, "max": 5}, "look_at": "object_centroid"},
    },
    "Bin picking": {
        "pose_mode": "physics",
        "scene": {"support": {"type": "bin", "size_x": 0.5, "size_y": 0.4, "height": 0.15, "wall_thickness": 0.01,
                              "material": {"mode": "random_color"}},
                  "background": {"mode": "random_hdri"},
                  "distractors": {"enabled": False}},
        "lighting": LIGHTING_PRESETS["Harsh single light"],
        "camera": {"mode": "shell", "distance": {"min": 0.7, "max": 1.0}, "elevation": {"min": 70, "max": 89},
                   "azimuth": {"min": -180, "max": 180}, "roll": {"min": -180, "max": 180},
                   "look_at": "scene_center", "look_at_jitter": 0.02, "min_visible_objects": 1},
        "instances": {"min": 4, "max": 8},
    },
    "Flying objects on random backgrounds": {
        "pose_mode": "free",
        "scene": {"support": {"type": "none"}, "background": {"mode": "random_hdri"},
                  "distractors": {"enabled": True, "pose_mode": "free", "count": {"min": 3, "max": 8}}},
        "lighting": LIGHTING_PRESETS["Random"],
        "camera": {"mode": "shell", "distance": {"min": 0.6, "max": 1.2}, "elevation": {"min": -60, "max": 80},
                   "azimuth": {"min": -180, "max": 180}, "roll": {"min": -180, "max": 180},
                   "look_at": "random_object", "look_at_jitter": 0.05},
    },
}


def deep_merge(base: dict, patch: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_project_preset(project: dict, name: str) -> dict:
    """Apply a project preset to a Project dict (returns a new dict)."""
    pre = PROJECT_PRESETS[name]
    p = copy.deepcopy(project)
    for key in ("scene", "camera"):
        if key in pre:
            p[key] = deep_merge(p[key], pre[key])
    if "lighting" in pre:
        p["lighting"] = deep_merge(p["lighting"], {k: v for k, v in pre["lighting"].items() if k != "lights"})
        p["lighting"]["lights"] = copy.deepcopy(pre["lighting"]["lights"])
    for o in p["objects"]:
        if "pose_mode" in pre:
            o["pose"]["mode"] = pre["pose_mode"]
        if "instances" in pre:
            o["instances"] = dict(pre["instances"])
    return p


def all_presets() -> dict:
    return {"materials": MATERIAL_PRESETS, "sensors": SENSOR_PRESETS, "lighting": LIGHTING_PRESETS,
            "projects": {k: {kk: vv for kk, vv in v.items()} for k, v in PROJECT_PRESETS.items()}}
