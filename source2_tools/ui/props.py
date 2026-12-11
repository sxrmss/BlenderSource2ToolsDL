"""UI state: one ``Scene.source2`` property group (options, lists shown in the sidebar) and the settings fields,
which read and write the add-on's settings file directly."""
from __future__ import annotations

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)

from ..core import physics as _phys
from . import state

_PHYS_KINDS = tuple((k, _phys.KIND_LABELS[k], "") for k in _phys.KINDS)
SETTING_KEYS = (("deadlock_root", "Deadlock folder", "DIR_PATH"),
                ("cs2_root", "CS2 folder (Workshop Tools)", "DIR_PATH"),
                ("source2viewer", "Source2Viewer-CLI", "FILE_PATH"),
                ("workspace", "Workspace folder", "DIR_PATH"))


def _setting_prop(key, label, subtype):
    def get(_self):
        return str(state.settings().get(key) or "")

    def set_(_self, value):
        st = state.settings()
        st.set(key, bpy.path.abspath(value) if value else "")
        st.save()
    return StringProperty(name=label, subtype=subtype, get=get, set=set_)


def _update_check_get(_self):
    return bool(state.settings().get("update_check", True))


def _update_check_set(_self, value):
    st = state.settings()
    st.set("update_check", bool(value))
    st.save()


class S2HeroItem(bpy.types.PropertyGroup):
    code: StringProperty()
    display: StringProperty()


class S2MeshRow(bpy.types.PropertyGroup):
    mesh: StringProperty()
    file: StringProperty()
    replace: BoolProperty(name="Replace", default=True)


class S2Clip(bpy.types.PropertyGroup):
    clip: StringProperty()


class S2Issue(bpy.types.PropertyGroup):
    severity: StringProperty()
    message: StringProperty()
    items: StringProperty()          # JSON list of things to select


class S2Mod(bpy.types.PropertyGroup):
    pak: StringProperty()
    mod: StringProperty()


class S2SceneProps(bpy.types.PropertyGroup):
    # settings (stored in the settings file, not the .blend)
    deadlock_root: _setting_prop(*SETTING_KEYS[0])
    cs2_root: _setting_prop(*SETTING_KEYS[1])
    source2viewer: _setting_prop(*SETTING_KEYS[2])
    workspace: _setting_prop(*SETTING_KEYS[3])
    update_check: BoolProperty(name="Check for updates when Blender starts", get=_update_check_get,
                               set=_update_check_set)
    # hero
    hero_filter: StringProperty(name="Search", description="Filter heroes by name", options={"TEXTEDIT_UPDATE"})
    heroes: CollectionProperty(type=S2HeroItem)
    hero_index: IntProperty(default=-1)
    # model
    import_fit: BoolProperty(name="Fit to the hero", default=True,
                             description="Turn, size and place the model like the hero (recommended)")
    omit_outline: BoolProperty(name="Omit outline shell", default=False,
                               description="Skip faces assigned to materials named OL or Outline during import")
    # fit / bind
    fit_scale: BoolProperty(name="Scale model to the hero", default=True,
                            description="FIT also scales the model to the hero's proportions")
    bind_method: EnumProperty(name="Weights", default="retarget", items=(
        ("retarget", "Model's own weights", "Carry over the weights your model came with (best start)"),
        ("hero_transfer", "Copy from the hero", "Borrow the weights from the hero's body"),
        ("auto", "Blender auto-weights", "Let Blender compute weights from scratch")))
    match_proportions: BoolProperty(name="Match the hero's bone lengths", default=False,
                                    description="Reshape the model to the hero's limb lengths. Off: the model keeps "
                                                "its own shape and only the skeleton is fitted")
    keep_physics: BoolProperty(name="Keep hair & cloth bones (physics)", default=True,
                               description="FIT keeps your model's own hair, skirt, coat and jiggle bones as extra "
                                           "bones; Build turns them into Deadlock cloth chains")
    keep_shape: BoolProperty(name="Keep the model's proportions", default=True,
                             description="In game the model keeps its own bone lengths and only follows the hero's "
                                         "rotations. Off: it takes the hero's bone lengths (necks, limbs stretch)")
    jiggle_mode: EnumProperty(name="Jiggle", default="chain", items=(
        ("chain", "Cloth chain", "Soft-body bones swing as short cloth chains (works like Deadlock's own heroes)"),
        ("jiggle", "Jiggle bone", "Soft-body bones use ModelDoc jiggle bones")))
    phys_stiffness: FloatProperty(name="Stiffness", default=1.0, min=0.2, max=3.0,
                                  description="How strongly hair and cloth hold their shape (1 = default)")
    preview_speed: FloatProperty(name="Running speed", default=0.0, min=0.0, soft_max=600.0, step=1000, precision=0,
                                 description="How fast the hero moves forward in the physics preview, in game units "
                                             "a second (most animations run on the spot)")
    smooth_cloth: IntProperty(name="Smooth cloth weights", default=2, min=0, max=8,
                              description="BIND blends the weights of skirts, coats and sleeves between their "
                                          "chains this many times, so they bend as one surface (0 = off)")
    cloth_collision: BoolProperty(name="Skirt & coat collide with the legs", default=True,
                                  description="Build fits collision capsules to your model's legs (they replace "
                                              "the hero's own cloth capsules)")
    wind: FloatProperty(name="Wind", default=0.0, min=0.0, max=30.0, precision=0, step=100,
                        description="Wind across the map, in miles an hour: hair and cloth keep moving while the hero "
                                    "stands still (0 = none, try 5 to 10). The preview doesn't show it")
    body_collision: BoolProperty(name="Hair & capes hit the body", default=False,
                                 description="Hair, capes, tails and ribbons rest on the chest, head and arms instead "
                                             "of passing through them")
    cloth_sheets: BoolProperty(name="Skirt & coat move as one sheet", default=False,
                               description="Neighbouring skirt and coat bones are simulated as one surface, like "
                                           "Deadlock's own heroes. Off: every chain swings on its own")
    wide_chains: BoolProperty(name="Twist-free tails & ribbons", default=False,
                              description="Give tails, ribbons and accessories a width, so they swing without "
                                          "twisting around themselves")
    phys_kind: EnumProperty(name="Kind", default="hair", items=_PHYS_KINDS)
    phys_count: IntProperty(name="Bones", default=3, min=1, max=12, description="Bones in a new chain")
    phys_length: FloatProperty(name="Length", default=0.0, min=0.0, soft_max=2.0, subtype="DISTANCE",
                               description="Length of a new chain (0 = auto from the kind and the model's height)")
    phys_to_cursor: BoolProperty(name="To 3D cursor", default=False,
                                 description="A new chain runs from the selected bone to the 3D cursor: put the "
                                             "cursor at the tip of the hair, tail or cloth first")
    loose_hands: BoolProperty(name="Loose hands", default=False,
                              description="Fingers follow the hand instead of the hero's finger animation "
                                          "(for hands hidden in long sleeves, mittens...)")
    mirror_dir: EnumProperty(name="Mirror", default="L->R", items=(("L->R", "Left to right", ""),
                                                                    ("R->L", "Right to left", "")))
    prune_threshold: FloatProperty(name="Prune below", default=0.02, min=0.0, max=0.5)
    smooth_strength: FloatProperty(name="Smooth strength", default=0.5, min=0.0, max=1.0)
    # animation
    clip_filter: StringProperty(name="Search", options={"TEXTEDIT_UPDATE"})
    clips: CollectionProperty(type=S2Clip)
    clip_index: IntProperty(default=-1)
    anim_mode: EnumProperty(name="Mode", default="game", items=(
        ("game", "Game-accurate", "Exactly what you'll see in Deadlock"),
        ("rotation", "Rotation only", "Keeps your model's proportions (spot weight problems)")))
    own_length: BoolProperty(name="Keep its own length (menus)", default=False,
                             description="The replaced animation lasts as long as yours instead of being stretched "
                                         "to the game's. Only for menu animations such as ui_shop: in a match the "
                                         "game counts on the original length")
    # checks
    issues: CollectionProperty(type=S2Issue)
    issue_index: IntProperty(default=-1)
    # build
    mod_name: StringProperty(name="Mod name")
    mesh_rows: CollectionProperty(type=S2MeshRow)
    part_index: IntProperty(default=-1)
    install: BoolProperty(name="Install into Deadlock", default=True)
    export_dir: StringProperty(name="Save files to", subtype="DIR_PATH",
                               description="Also save the model's source (.vmdl, .dmx, .vmat, textures) and "
                                           "compiled files (.vmdl_c, .vmat_c, .vtex_c) here. Empty: don't")
    mods: CollectionProperty(type=S2Mod)
    mod_index: IntProperty(default=-1)


_FEEL_TEXT = {"softness": ("Softness", "Higher: slow and soft. Lower: quick and stiff"),
              "bounce": ("Bounce", "Higher: keeps swinging. Lower: settles at once"),
              "swing": ("Swing", "How far it may move")}
for _kind in _phys.KINDS:
    for _feel in _phys.FEELS:
        S2SceneProps.__annotations__["phys_%s_%s" % (_feel, _kind)] = FloatProperty(
            name=_FEEL_TEXT[_feel][0], description=_FEEL_TEXT[_feel][1] + " (1 = default)", default=1.0, min=0.25, max=3.0)


def _mat_get(key, default):
    def get(self):
        from ..bl import materials_export as me
        v = me.get_s2_settings(self.id_data).get(key)
        return default if v is None else v
    return get


def _mat_set(key):
    def set_(self, value):
        from ..bl import materials_export as me
        me.set_s2_setting(self.id_data, key, value)
    return set_


def _alpha_get(self):
    from ..bl import materials_export as me
    v = me.get_s2_settings(self.id_data).get("s2_alpha_test")
    return 0 if v is None else (1 if v else 2)


def _alpha_set(self, value):
    from ..bl import materials_export as me
    me.set_s2_setting(self.id_data, "s2_alpha_test", None if value == 0 else value == 1)


class S2MaterialProps(bpy.types.PropertyGroup):
    """Deadlock look of one material (stored as ``s2_*`` custom properties, read by Build)."""
    transparency: EnumProperty(name="Transparency", get=_alpha_get, set=_alpha_set, items=(
        ("AUTO", "Automatic", "Cut-out when the colour texture has see-through parts", 0),
        ("ON", "Cut-out", "Alpha test on (hair, lace...)", 1),
        ("OFF", "Off", "Always solid", 2)))
    double_sided: BoolProperty(name="Double-sided", get=_mat_get("s2_double_sided", False),
                               set=_mat_set("s2_double_sided"))
    roughness: FloatProperty(name="Roughness", min=0.0, max=1.0, get=_mat_get("s2_roughness", 0.75),
                             set=_mat_set("s2_roughness"), description="Lower = shinier")
    metalness: FloatProperty(name="Metal", min=0.0, max=1.0, get=_mat_get("s2_metalness", 0.0),
                             set=_mat_set("s2_metalness"))
    outline_tint: bpy.props.FloatVectorProperty(name="Outline colour", subtype="COLOR", size=3, min=0.0, max=1.0,
                                                get=_mat_get("s2_outline_tint", (0.05, 0.03, 0.05)),
                                                set=_mat_set("s2_outline_tint"))
    outline_strength: FloatProperty(name="Outline strength", min=0.0, max=1.0,
                                    get=_mat_get("s2_outline_strength", 0.85), set=_mat_set("s2_outline_strength"))
    rim_light: FloatProperty(name="Rim light", min=0.0, max=1.0, get=_mat_get("s2_rim_light", 0.15),
                             set=_mat_set("s2_rim_light"))
    self_illum: StringProperty(name="Glow mask", subtype="FILE_PATH", get=_mat_get("s2_self_illum", ""),
                               set=_mat_set("s2_self_illum"), description="Image of the parts that glow")


CLASSES = (S2HeroItem, S2MeshRow, S2Clip, S2Issue, S2Mod, S2SceneProps, S2MaterialProps)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.source2 = PointerProperty(type=S2SceneProps)
    bpy.types.Material.source2 = PointerProperty(type=S2MaterialProps)


def unregister():
    del bpy.types.Material.source2
    del bpy.types.Scene.source2
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
