"""Pydantic configuration schema — the single source of truth.

* Projects are validated and stored with these models (see :mod:`itaca_data_gen.projects`).
* ``JobConfig.model_dump()`` (with every default filled in) is written to ``job.json`` and read by the
  Blender-side runner (``itaca_data_gen/blender/render_job.py``) as a plain dict, because pydantic is not available in
  Blender's bundled Python.
* ``itaca-datagen schema`` prints the JSON schema (the dashboard generates its TypeScript types from it).

Conventions
-----------
* World frame = Blender frame: metres, **+Z up**. The support surface top is at z = 0.
* Object frame ("canonical frame"): metres, +Z up, -Y front, origin as chosen at upload
  (bottom-centre by default). The backend bakes units/axes/recentering into ``model.glb``.
* Angles in the UI/config are **degrees**; colours are ``#rrggbb`` hex strings (sRGB).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1


class Model(BaseModel):
    """Base model: forbid unknown keys so typos in hand-edited JSON are caught."""

    model_config = ConfigDict(extra="forbid", validate_assignment=False,
                              json_schema_serialization_defaults_required=True)


# --------------------------------------------------------------------------------------------- basics
class Range(Model):
    """Closed interval [min, max]. A fixed value is expressed with min == max."""

    min: float = 0.0
    max: float = 0.0

    @model_validator(mode="after")
    def _order(self) -> Range:
        if self.min > self.max:
            raise ValueError(f"range min ({self.min}) must be <= max ({self.max})")
        return self


class IntRange(Model):
    min: int = 1
    max: int = 1

    @model_validator(mode="after")
    def _order(self) -> IntRange:
        if self.min > self.max:
            raise ValueError(f"range min ({self.min}) must be <= max ({self.max})")
        return self


def R(a: float, b: float | None = None) -> Range:
    """Shorthand used for defaults."""
    return Range(min=a, max=a if b is None else b)


def IR(a: int, b: int | None = None) -> IntRange:
    return IntRange(min=a, max=a if b is None else b)


HexColor = str  # "#rrggbb"
Vec3 = tuple[float, float, float]


# ------------------------------------------------------------------------------------------ materials
class Toggle(Model):
    enabled: bool = False


class HsvJitter(Toggle):
    """Jitter around the base colour, in HSV space. hue in [0,1] turns, s/v as absolute offsets."""

    hue: float = Field(0.05, ge=0, le=0.5, description="± hue shift (fraction of the colour wheel)")
    saturation: float = Field(0.15, ge=0, le=1, description="± saturation offset")
    value: float = Field(0.15, ge=0, le=1, description="± value/brightness offset")


class PaletteRandom(Toggle):
    """Pick a random colour from a palette (empty palette = fully random colour)."""

    colors: list[HexColor] = Field(default_factory=list)


class RangeRandom(Toggle):
    range: Range = Field(default_factory=lambda: R(0.0, 1.0))


class CCTextureRandom(Toggle):
    """Replace the material with a random CC0 texture whose name contains one of `filters`."""

    filters: list[str] = Field(default_factory=list, description="name substrings, e.g. ['Wood', 'Metal']")
    probability: float = Field(1.0, ge=0, le=1, description="chance per instance that a texture is applied")


class MaterialRandomization(Model):
    hsv: HsvJitter = Field(default_factory=HsvJitter)
    palette: PaletteRandom = Field(default_factory=PaletteRandom)
    roughness: RangeRandom = Field(default_factory=lambda: RangeRandom(range=R(0.2, 0.8)))
    metallic: RangeRandom = Field(default_factory=lambda: RangeRandom(range=R(0.0, 1.0)))
    cc_texture: CCTextureRandom = Field(default_factory=CCTextureRandom)


MaterialMode = Literal["principled", "original", "cc_texture"]


class MaterialSpec(Model):
    """Approximates Blender 4.x Principled BSDF. Socket mapping (Blender 4.2):

    base_color→"Base Color", metallic→"Metallic", roughness→"Roughness", ior→"IOR",
    specular→"Specular IOR Level", transmission→"Transmission Weight", alpha→"Alpha",
    emission_color→"Emission Color", emission_strength→"Emission Strength", coat→"Coat Weight",
    coat_roughness→"Coat Roughness", subsurface→"Subsurface Weight", sheen→"Sheen Weight".
    """

    mode: MaterialMode = "principled"
    preset: str | None = None
    base_color: HexColor = "#b0b0b0"
    metallic: float = Field(0.0, ge=0, le=1)
    roughness: float = Field(0.5, ge=0, le=1)
    ior: float = Field(1.45, ge=1.0, le=3.0)
    specular: float = Field(0.5, ge=0, le=1)
    transmission: float = Field(0.0, ge=0, le=1)
    alpha: float = Field(1.0, ge=0, le=1)
    emission_color: HexColor = "#000000"
    emission_strength: float = Field(0.0, ge=0)
    coat: float = Field(0.0, ge=0, le=1)
    coat_roughness: float = Field(0.03, ge=0, le=1)
    subsurface: float = Field(0.0, ge=0, le=1)
    sheen: float = Field(0.0, ge=0, le=1)
    # textures (paths relative to the project dir, or CC texture names)
    base_color_texture: str | None = None
    normal_texture: str | None = None
    roughness_texture: str | None = None
    normal_strength: float = Field(1.0, ge=0, le=5)
    cc_texture: str | None = Field(None, description="CC0 texture name when mode == 'cc_texture'")
    texture_scale: float = Field(1.0, gt=0, description="UV scale for textures (higher = more repeats)")
    randomization: MaterialRandomization = Field(default_factory=MaterialRandomization)


# ---------------------------------------------------------------------------------------- objects
class PartSpec(Model):
    id: str
    name: str
    visible: bool = True
    material: MaterialSpec = Field(default_factory=MaterialSpec)
    face_count: int = 0
    has_uv: bool = False
    original_color: HexColor | None = None


class StablePose(Model):
    """A resting pose: 4x4 transform (row-major) placing the object on z=0, plus its probability."""

    transform: list[list[float]]
    probability: float


class MeshCheck(Model):
    level: Literal["info", "warning", "error"]
    code: str
    message: str


PoseMode = Literal["free", "upright", "stable", "physics", "fixed"]


class PhysicsSpec(Model):
    friction: float = Field(0.5, ge=0, le=2)
    mass: float | None = Field(None, ge=0, description="kg; None = from bounding box volume × density")
    density: float = Field(500.0, gt=0, description="kg/m³ used when mass is None")
    collision_shape: Literal["CONVEX_HULL", "MESH", "BOX"] = "CONVEX_HULL"
    min_sim_time: float = Field(2.0, ge=0.1)
    max_sim_time: float = Field(10.0, ge=0.1)
    drop_height: Range = Field(default_factory=lambda: R(0.1, 0.35))


class PoseSpec(Model):
    mode: PoseMode = "upright"
    # position ranges (metres, world frame). For surface modes x/y are relative to the support centre.
    x: Range = Field(default_factory=lambda: R(-0.2, 0.2))
    y: Range = Field(default_factory=lambda: R(-0.2, 0.2))
    z: Range = Field(default_factory=lambda: R(0.05, 0.4), description="free mode: height above surface")
    yaw: Range = Field(default_factory=lambda: R(-180, 180), description="rotation about world Z, degrees")
    uniform_rotation: bool = Field(True, description="free mode: uniform on SO(3); else per-axis ranges")
    roll: Range = Field(default_factory=lambda: R(-180, 180), description="free mode: rotation about X")
    pitch: Range = Field(default_factory=lambda: R(-180, 180), description="free mode: rotation about Y")
    stable_pose_ids: list[int] = Field(default_factory=list, description="allowed stable poses (empty = all)")
    fixed_location: Vec3 = (0.0, 0.0, 0.0)
    fixed_rotation: Vec3 = Field((0.0, 0.0, 0.0), description="XYZ Euler degrees")
    physics: PhysicsSpec = Field(default_factory=PhysicsSpec)


class ObjectSpec(Model):
    id: str
    name: str
    class_id: int = Field(1, ge=1, description="category id written to annotations (0 = background)")
    class_name: str = "object"
    include: bool = True
    instances: IntRange = Field(default_factory=lambda: IR(1))
    source_file: str = ""
    model_file: str = Field("", description="canonical GLB (relative to project dir)")
    # import settings
    units: Literal["m", "cm", "mm", "in"] = "m"
    up_axis: Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"] = "+Y"
    front_axis: Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"] = "+Z"
    recenter: Literal["none", "bbox_center", "bottom_center"] = "bottom_center"
    keep_original_materials: bool = False
    # derived (filled by the backend)
    dimensions: Vec3 = (0.0, 0.0, 0.0)
    bbox_min: Vec3 = (0.0, 0.0, 0.0)
    bbox_max: Vec3 = (0.0, 0.0, 0.0)
    hull_points: list[Vec3] = Field(default_factory=list, description="≤256 convex-hull points, canonical frame")
    stable_poses: list[StablePose] = Field(default_factory=list)
    checks: list[MeshCheck] = Field(default_factory=list)
    face_count: int = 0
    parts: list[PartSpec] = Field(default_factory=list)
    pose: PoseSpec = Field(default_factory=PoseSpec)


# ------------------------------------------------------------------------------------------ scene
SurfaceMaterialMode = Literal["color", "random_color", "cc_texture", "random_cc_texture"]


class SurfaceMaterial(Model):
    mode: SurfaceMaterialMode = "random_cc_texture"
    color: HexColor = "#808080"
    roughness: float = Field(0.6, ge=0, le=1)
    cc_texture: str | None = None
    filters: list[str] = Field(default_factory=list, description="name substrings for random CC textures")


class SupportSpec(Model):
    type: Literal["none", "plane", "box", "bin"] = "plane"
    size_x: float = Field(1.0, gt=0, description="metres")
    size_y: float = Field(1.0, gt=0)
    height: float = Field(0.05, gt=0, description="box: thickness; bin: wall height")
    wall_thickness: float = Field(0.01, gt=0)
    material: SurfaceMaterial = Field(default_factory=SurfaceMaterial)


class CollisionSpec(Model):
    enabled: bool = True
    max_retries: int = Field(100, ge=1)
    min_gap: float = Field(0.005, ge=0, description="metres between bounding circles/spheres")


class DistractorSpec(Model):
    enabled: bool = False
    count: IntRange = Field(default_factory=lambda: IR(2, 5))
    shapes: list[Literal["cube", "sphere", "cylinder", "cone", "torus"]] = Field(
        default_factory=lambda: ["cube", "sphere", "cylinder"])
    size: Range = Field(default_factory=lambda: R(0.02, 0.08), description="edge length / diameter, metres")
    pose_mode: Literal["upright", "free", "physics"] = "upright"
    material: SurfaceMaterial = Field(default_factory=lambda: SurfaceMaterial(mode="random_color"))


class BackgroundSpec(Model):
    mode: Literal["hdri", "random_hdri", "color", "random_color", "transparent", "composite"] = "random_hdri"
    hdri: str | None = Field(None, description="HDRI asset name for mode 'hdri'")
    hdri_filters: list[str] = Field(default_factory=list, description="substrings for random HDRIs")
    strength: Range = Field(default_factory=lambda: R(0.6, 1.4))
    rotation: Range = Field(default_factory=lambda: R(0, 360), description="HDRI rotation about Z, degrees")
    color: HexColor = "#303030"
    composite_folder: str = Field("", description="folder of background images for mode 'composite'")
    visible_to_camera: bool = Field(True, description="False: HDRI only lights the scene, camera sees colour")


class SceneSpec(Model):
    support: SupportSpec = Field(default_factory=SupportSpec)
    collision: CollisionSpec = Field(default_factory=CollisionSpec)
    distractors: DistractorSpec = Field(default_factory=DistractorSpec)
    background: BackgroundSpec = Field(default_factory=BackgroundSpec)


# --------------------------------------------------------------------------------------- lighting
class LightGroup(Model):
    type: Literal["POINT", "SUN", "AREA", "SPOT"] = "POINT"
    count: IntRange = Field(default_factory=lambda: IR(1))
    distance: Range = Field(default_factory=lambda: R(1.0, 2.0), description="shell radius around scene, m")
    elevation: Range = Field(default_factory=lambda: R(30, 80), description="degrees")
    azimuth: Range = Field(default_factory=lambda: R(-180, 180), description="degrees")
    energy: Range = Field(default_factory=lambda: R(50, 300), description="W (point/area/spot) or W/m² (sun)")
    color_mode: Literal["temperature", "rgb"] = "temperature"
    temperature: Range = Field(default_factory=lambda: R(4000, 7000), description="Kelvin")
    color_min: HexColor = "#ffffff"
    color_max: HexColor = "#ffffff"
    size: float = Field(0.2, ge=0, description="area: edge length; point/spot: radius (soft shadows)")
    spot_angle: float = Field(45.0, gt=0, le=180)


class LightingSpec(Model):
    preset: str | None = None
    lights: list[LightGroup] = Field(default_factory=lambda: [LightGroup()])
    hdri_lighting: bool = Field(True, description="world/HDRI contributes light")
    world_strength_scale: float = Field(1.0, ge=0, description="multiplier on background strength")


# ----------------------------------------------------------------------------------------- camera
class CameraPose(Model):
    location: Vec3 = (0.6, -0.6, 0.5)
    look_at: Vec3 = (0.0, 0.0, 0.05)
    roll: float = 0.0


class Intrinsics(Model):
    preset: str | None = "Generic 640x480"
    width: int = Field(640, ge=16, le=8192)
    height: int = Field(480, ge=16, le=8192)
    mode: Literal["fov", "focal", "K"] = "fov"
    fov_deg: float = Field(60.0, gt=1, lt=179, description="horizontal field of view")
    focal_mm: float = Field(35.0, gt=0)
    sensor_width_mm: float = Field(36.0, gt=0)
    K: list[list[float]] = Field(default_factory=lambda: [[554.26, 0, 320], [0, 554.26, 240], [0, 0, 1]])
    clip_start: float = Field(0.01, gt=0)
    clip_end: float = Field(100.0, gt=0)


class DepthOfField(Model):
    enabled: bool = False
    fstop: float = Field(2.8, gt=0)
    # focus distance = distance to the look-at point


class CameraSpec(Model):
    mode: Literal["shell", "fixed"] = "shell"
    distance: Range = Field(default_factory=lambda: R(0.6, 1.0), description="m, camera to look-at point")
    elevation: Range = Field(default_factory=lambda: R(25, 70), description="deg above the horizontal plane")
    azimuth: Range = Field(default_factory=lambda: R(-180, 180), description="deg around Z (0 = +X)")
    roll: Range = Field(default_factory=lambda: R(-10, 10), description="in-plane rotation, deg")
    look_at: Literal["scene_center", "object_centroid", "random_object"] = "object_centroid"
    look_at_jitter: float = Field(0.03, ge=0, description="m, uniform jitter of the look-at point")
    fixed_poses: list[CameraPose] = Field(default_factory=lambda: [CameraPose()])
    poses_per_scene: int = Field(5, ge=1, le=1000)
    min_visible_objects: int = Field(1, ge=0)
    min_height: float = Field(0.05, ge=-10, description="min camera height above the surface, m")
    max_retries: int = Field(200, ge=1)
    intrinsics: Intrinsics = Field(default_factory=Intrinsics)
    dof: DepthOfField = Field(default_factory=DepthOfField)

    @model_validator(mode="before")
    @classmethod
    def _drop_orbit(cls, data):
        """Projects from before the removal of the orbit mode: an orbit becomes a random shell with as many
        poses (narrow the shell ranges to get the same views)."""
        if isinstance(data, dict) and ("orbit_count" in data or data.get("mode") == "orbit"):
            data = dict(data)
            n = data.pop("orbit_count", None)
            if data.get("mode") == "orbit":
                data["mode"] = "shell"
                if n is not None:
                    data["poses_per_scene"] = n
        return data


# ----------------------------------------------------------------------------------------- output
class OutputToggles(Model):
    rgb: bool = True
    depth: bool = True
    normals: bool = False
    instance_segmentation: bool = True
    class_segmentation: bool = True
    bbox_2d: bool = True
    bbox_2d_oriented: bool = Field(False, description="minimum-area rotated 2D boxes (cv2.minAreaRect on the masks)")
    bbox_3d: bool = True
    pose_6d: bool = True
    nocs: bool = False
    diffuse: bool = False


class PartFilter(Model):
    """Which parts (solids) of a multi-part object count for its ground truth. None = all parts."""

    segmentation: list[str] | None = Field(
        None, description="part ids in the instance/class masks, visibility and COCO masks (None = all)")
    bbox: list[str] | None = Field(
        None, description="part ids enclosed by the axis-aligned 2D boxes (modal, amodal, COCO bbox) (None = all)")
    bbox_oriented: list[str] | None = Field(
        None, description="part ids enclosed by the oriented 2D boxes (modal, amodal) (None = all)")

    @model_validator(mode="before")
    @classmethod
    def _oriented_follows_bbox(cls, data):
        """Before the separate oriented-box selection, ``bbox`` applied to both kinds of boxes."""
        if isinstance(data, dict) and "bbox_oriented" not in data:
            data = {**data, "bbox_oriented": data.get("bbox")}
        return data


class GtGroup(Model):
    """A ground-truth group of an object: one annotation per instance, with its own class, covering a set of
    the object's parts (solids). An object with groups is annotated once per group (see ``gt.py``)."""

    name: str = "group"
    class_id: int = Field(1, ge=1, description="category id of this group (BOP obj_id, COCO category_id)")
    class_name: str = "object"
    parts: list[str] | None = Field(None, description="part ids of the group (None = the entire object)")
    segmentation: bool = Field(True, description="write the group's mask (COCO segmentation, class/instance maps)")
    bbox: bool = Field(True, description="write the group's axis-aligned 2D boxes")
    bbox_oriented: bool = Field(True, description="write the group's oriented 2D boxes")


class DepthNoise(Model):
    model: Literal["none", "gaussian", "kinect_azure"] = "none"
    sigma: float = Field(0.002, ge=0, description="gaussian: std-dev in metres")


class RenderQuality(Model):
    samples: int = Field(64, ge=1, le=16384)
    noise_threshold: float = Field(0.05, ge=0, description="adaptive sampling threshold (0 = off)")
    denoiser: Literal["NONE", "INTEL", "OPTIX"] = "INTEL"
    max_bounces: int = Field(4, ge=0, le=64)
    image_format: Literal["PNG", "JPEG"] = "PNG"
    color_depth: Literal[8, 16] = 8
    jpg_quality: int = Field(95, ge=1, le=100)
    motion_blur: bool = False
    motion_blur_length: float = Field(0.5, gt=0)


class DatasetSpec(Model):
    name: str = "dataset"
    num_scenes: int = Field(10, ge=1)
    seed: int = 0
    val_fraction: float = Field(0.1, ge=0, le=0.9)


class OutputSpec(Model):
    outputs: OutputToggles = Field(default_factory=OutputToggles)
    part_filters: dict[str, PartFilter] = Field(
        default_factory=dict, description="per object id: parts used for masks / 2D boxes / oriented boxes "
                                          "(missing = all); ignored for objects with GT groups")
    gt_groups: dict[str, list[GtGroup]] = Field(
        default_factory=dict, description="per object id: ground-truth groups (missing or empty = the object as a "
                                          "whole, with its own class)")
    formats: list[Literal["bop", "coco", "hdf5", "png"]] = Field(default_factory=lambda: ["bop", "coco", "png"])
    depth_noise: DepthNoise = Field(default_factory=DepthNoise)
    quality: RenderQuality = Field(default_factory=RenderQuality)
    dataset: DatasetSpec = Field(default_factory=DatasetSpec)
    workers: int = Field(1, ge=1, le=32)
    device: Literal["auto", "cpu", "gpu"] = "auto"
    gpu_ids: list[int] = Field(default_factory=list)
    cpu_threads: int = Field(0, ge=0, description="0 = all cores (divided between workers)")


# ---------------------------------------------------------------------------------------- project
class Project(Model):
    schema_version: int = SCHEMA_VERSION
    id: str
    name: str
    description: str = ""
    created: float = 0.0
    updated: float = 0.0
    objects: list[ObjectSpec] = Field(default_factory=list)
    scene: SceneSpec = Field(default_factory=SceneSpec)
    lighting: LightingSpec = Field(default_factory=LightingSpec)
    camera: CameraSpec = Field(default_factory=CameraSpec)
    output: OutputSpec = Field(default_factory=OutputSpec)


class ProjectSettings(Model):
    """The editable, object-independent part of a project (what presets store)."""

    scene: SceneSpec = Field(default_factory=SceneSpec)
    lighting: LightingSpec = Field(default_factory=LightingSpec)
    camera: CameraSpec = Field(default_factory=CameraSpec)
    output: OutputSpec = Field(default_factory=OutputSpec)


# -------------------------------------------------------------------------------------------- jobs
JobKind = Literal["layout", "preview", "full"]


class AssetPaths(Model):
    """Absolute paths resolved by the backend for the runner."""

    root: str
    hdris: list[str] = Field(default_factory=list, description="candidate HDRI files after filtering")
    cc_textures_dir: str = ""
    cc_textures: list[str] = Field(default_factory=list, description="all CC texture names available")
    composite_images: list[str] = Field(default_factory=list)


class JobConfig(Model):
    """Everything the runner needs. Written to <job_dir>/job.json."""

    job_id: str
    kind: JobKind = "full"
    project: Project
    project_dir: str
    output_dir: str
    assets: AssetPaths
    scene_indices: list[int] = Field(default_factory=list, description="global scene indices for this worker")
    worker_id: int = 0
    device: str = "CPU"
    cpu_threads: int = 0
    package_root: str = Field("", description="folder containing the itaca_data_gen package (sys.path in Blender)")


class SceneRecord(Model):
    """Shape of the per-frame annotation JSON written by the runner (frames/<s>_<f>.json)."""

    scene: int
    frame: int
    width: int
    height: int
    K: list[list[float]]
    cam2world: list[list[float]]
    objects: list[dict] = Field(default_factory=list)
