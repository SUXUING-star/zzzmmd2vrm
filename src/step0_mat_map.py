# --- START OF FILE step0_mat_map.py ---

import os
import re

_NON_BASE_NODE_PREFIXES = ("mmd_toon_tex", "mmd_sphere_tex", "mmd_sub_tex")
_NON_BASE_IMG_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.])(spa|sph|toon\d*|toons?|hair\s*hi\s*light|alphamc|bodymc|mc12)(?:$|[_\-\s\.])"
)
_NON_COLOR_MAP_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s\.])(normal|norm|nm|bump|rough|roughness|metal|metallic|specular|spec|ao|mask|lightmap|lm|shadow|shd)(?:$|[_\-\s\.])"
)
_TOON_BMP_STEMS = {"hair", "skin", "toon", "toon_defo", "defo", "shadow"}
_SKIP_SOCKET_NAMES = {
    "fac",
    "factor",
    "normal",
    "bump",
    "roughness",
    "metallic",
    "specular",
    "specular ior level",
    "alpha",
    "base alpha",
    "toon tex",
    "toon alpha",
    "sphere tex",
    "sphere alpha",
    "sub tex",
    "shadow",
}


def _is_toon_or_sphere_image(img) -> bool:
    if not img:
        return True
    name_low = img.name.lower()
    fp_norm = (img.filepath or "").replace("\\", "/").lower()

    if any(seg in fp_norm for seg in ("/spa/", "/sph/", "/toon/", "/toons/")):
        return True
    if fp_norm.endswith((".spa", ".sph")) or name_low.endswith((".spa", ".sph")):
        return True

    clean_name = re.sub(r"\.\d{3}$", "", name_low)
    stem = os.path.splitext(clean_name)[0]
    ext = os.path.splitext(clean_name)[1]

    if _NON_BASE_IMG_TOKEN_RE.search(stem):
        return True
    if ext == ".bmp" and (stem in _TOON_BMP_STEMS or stem.startswith("toon")):
        return True
    return False


def _is_non_color_data_image(img) -> bool:
    if not img:
        return True
    clean_name = re.sub(r"\.\d{3}$", "", img.name.lower())
    stem = os.path.splitext(clean_name)[0]
    if _NON_COLOR_MAP_TOKEN_RE.search(stem):
        return True
    return False


def _iter_color_inputs(node):
    if node.type == "OUTPUT_MATERIAL":
        surf = node.inputs.get("Surface")
        return [surf] if surf else []

    if node.name == "mmd_shader" or "Base Tex" in node.inputs:
        bt = node.inputs.get("Base Tex")
        return [bt] if bt else []

    if node.type == "BSDF_PRINCIPLED":
        bc = node.inputs.get("Base Color")
        return [bc] if bc else []

    if node.type in ("BSDF_DIFFUSE", "EMISSION", "BSDF_TOON", "BACKGROUND"):
        col = node.inputs.get("Color")
        return [col] if col else []

    if node.type in ("MIX_SHADER", "ADD_SHADER"):
        return [inp for inp in node.inputs if inp.type == "SHADER"]

    if node.type in ("MIX", "MIX_RGB"):
        return [
            inp
            for inp in node.inputs
            if inp.name.lower() not in ("fac", "factor")
            and inp.type in ("RGBA", "VECTOR")
        ]

    return [
        inp
        for inp in node.inputs
        if inp.name.lower() not in _SKIP_SOCKET_NAMES and inp.type != "VALUE"
    ]


def _find_upstream_tex_image(node, depth=0, visited=None, allow_non_color=False):
    if not node or depth > 8 or getattr(node, "mute", False):
        return None
    if visited is None:
        visited = set()
    ptr = node.as_pointer()
    if ptr in visited:
        return None
    visited.add(ptr)

    if node.type == "TEX_IMAGE" and node.image:
        if node.name.lower().startswith(_NON_BASE_NODE_PREFIXES):
            return None
        if allow_non_color:
            return node.image
        if not _is_toon_or_sphere_image(node.image) and not _is_non_color_data_image(
            node.image
        ):
            return node.image
        return None

    for inp in _iter_color_inputs(node):
        if inp.is_linked:
            for link in inp.links:
                if getattr(link, "is_muted", False):
                    continue
                res = _find_upstream_tex_image(
                    link.from_node, depth + 1, visited, allow_non_color=allow_non_color
                )
                if res:
                    return res
    return None


def _trace_any_upstream_image(node, depth=0, visited=None):
    """专门用于追踪 Alpha / Fac / Emission / Sphere 等插槽上游连接的图像"""
    if not node or depth > 6 or getattr(node, "mute", False):
        return None
    if visited is None:
        visited = set()
    ptr = node.as_pointer()
    if ptr in visited:
        return None
    visited.add(ptr)

    if node.type == "TEX_IMAGE" and node.image:
        return node.image

    for inp in getattr(node, "inputs", ()):
        if inp.is_linked:
            for link in inp.links:
                if getattr(link, "is_muted", False):
                    continue
                res = _trace_any_upstream_image(link.from_node, depth + 1, visited)
                if res:
                    return res
    return None


def _scan_shader_graph(node, info, depth=0, visited=None):
    if not node or depth > 8 or getattr(node, "mute", False):
        return
    if visited is None:
        visited = set()
    ptr = node.as_pointer()
    if ptr in visited:
        return
    visited.add(ptr)

    if node.type == "OUTPUT_MATERIAL":
        surf = node.inputs.get("Surface")
        if surf and surf.is_linked:
            for lk in surf.links:
                if not getattr(lk, "is_muted", False):
                    _scan_shader_graph(lk.from_node, info, depth + 1, visited)
        return

    if node.type == "BSDF_TRANSPARENT":
        info["uses_transparent_bsdf"] = True
        return

    if node.type == "ADD_SHADER":
        info["uses_additive_shader"] = True
        for inp in node.inputs:
            if inp.is_linked:
                for lk in inp.links:
                    if not getattr(lk, "is_muted", False):
                        _scan_shader_graph(lk.from_node, info, depth + 1, visited)
        return

    if node.type == "MIX_SHADER":
        has_transp = False
        for inp in node.inputs:
            if inp.type == "SHADER" and inp.is_linked:
                for lk in inp.links:
                    if getattr(lk, "is_muted", False):
                        continue
                    if lk.from_node.type == "BSDF_TRANSPARENT":
                        has_transp = True
                    _scan_shader_graph(lk.from_node, info, depth + 1, visited)
        if has_transp:
            info["uses_transparent_bsdf"] = True
            fac_inp = node.inputs.get("Fac")
            if fac_inp:
                if fac_inp.is_linked:
                    info["base_alpha_linked"] = True
                    a_img = _trace_any_upstream_image(fac_inp.links[0].from_node)
                    if a_img and a_img != info["base_img"]:
                        info["alpha_img"] = a_img
                else:
                    info["alpha"] = min(info["alpha"], float(fac_inp.default_value))
        return

    if node.type == "EMISSION":
        col_inp = node.inputs.get("Color")
        if col_inp and col_inp.is_linked:
            e_img = _find_upstream_tex_image(col_inp.links[0].from_node)
            if e_img and info["emissive_img"] is None:
                info["emissive_img"] = e_img
            if info["base_img"] is None and e_img is not None:
                info["base_img"] = e_img
        return

    if node.name == "mmd_shader" or "Base Tex" in node.inputs:
        bt = node.inputs.get("Base Tex")
        if bt and bt.is_linked and info["base_img"] is None:
            info["base_img"] = _find_upstream_tex_image(bt.links[0].from_node)

        ba = node.inputs.get("Base Alpha")
        if ba and ba.is_linked:
            info["base_alpha_linked"] = True
            a_img = _trace_any_upstream_image(ba.links[0].from_node)
            if a_img and a_img != info["base_img"] and info["alpha_img"] is None:
                info["alpha_img"] = a_img

        al = node.inputs.get("Alpha")
        if al:
            if al.is_linked:
                info["base_alpha_linked"] = True
                a_img = _trace_any_upstream_image(al.links[0].from_node)
                if a_img and a_img != info["base_img"] and info["alpha_img"] is None:
                    info["alpha_img"] = a_img
            elif info["alpha"] >= 0.999:
                info["alpha"] = float(al.default_value)

        st = node.inputs.get("Sphere Tex")
        if st and st.is_linked:
            s_img = _trace_any_upstream_image(st.links[0].from_node)
            if s_img and info["sphere_img"] is None:
                info["sphere_img"] = s_img
            sma = node.inputs.get("Sphere Mul/Add")
            if sma and info["sphere_type"] == "0":
                info["sphere_type"] = "2" if float(sma.default_value) >= 0.5 else "1"
        return

    if node.type == "BSDF_PRINCIPLED":
        bc = node.inputs.get("Base Color")
        if bc:
            if bc.is_linked and info["base_img"] is None:
                info["base_img"] = _find_upstream_tex_image(bc.links[0].from_node)
            elif not bc.is_linked and not info["has_mmd_mat"]:
                c = bc.default_value
                info["diffuse"] = (float(c[0]), float(c[1]), float(c[2]))

        al = node.inputs.get("Alpha")
        if al:
            if al.is_linked:
                info["base_alpha_linked"] = True
                a_img = _trace_any_upstream_image(al.links[0].from_node)
                if a_img and a_img != info["base_img"] and info["alpha_img"] is None:
                    info["alpha_img"] = a_img
            elif not info["has_mmd_mat"]:
                info["alpha"] = min(info["alpha"], float(al.default_value))

        em = node.inputs.get("Emission Color") or node.inputs.get("Emission")
        if em and em.is_linked and info["emissive_img"] is None:
            info["emissive_img"] = _find_upstream_tex_image(em.links[0].from_node)
        return


def inspect_mmd_material_wiring(mat):
    """直接读取 Blender 材质节点接线与 mmd_material 原生参数，零猜测"""
    info = {
        "has_mmd_mat": False,
        "base_img": None,
        "alpha_img": None,
        "base_alpha_linked": False,
        "uses_transparent_bsdf": False,
        "uses_additive_shader": False,
        "emissive_img": None,
        "diffuse": (1.0, 1.0, 1.0),
        "ambient": (0.5, 0.5, 0.5),
        "alpha": 1.0,
        "double_sided": False,
        "sphere_type": "0",
        "sphere_img": None,
        "blend_method": getattr(mat, "blend_method", None) if mat else None,
        "surface_method": getattr(mat, "surface_render_method", None) if mat else None,
    }
    if not mat:
        return info

    mmd_mat = getattr(mat, "mmd_material", None)
    if mmd_mat:
        try:
            info["has_mmd_mat"] = True
            dc = mmd_mat.diffuse_color
            info["diffuse"] = (float(dc[0]), float(dc[1]), float(dc[2]))
            ac = getattr(mmd_mat, "ambient_color", (0.5, 0.5, 0.5))
            info["ambient"] = (float(ac[0]), float(ac[1]), float(ac[2]))
            info["alpha"] = float(mmd_mat.alpha)
            info["double_sided"] = bool(mmd_mat.is_double_sided)
            info["sphere_type"] = str(getattr(mmd_mat, "sphere_texture_type", "0"))
        except Exception:
            pass

    if mat.use_nodes and mat.node_tree:
        nodes = mat.node_tree.nodes
        outputs = [n for n in nodes if n.type == "OUTPUT_MATERIAL"]
        active_out = next(
            (n for n in outputs if getattr(n, "is_active_output", False)), None
        )
        if active_out is None and outputs:
            active_out = outputs[0]
        if active_out:
            _scan_shader_graph(active_out, info)

        # 若 Output 扫描未命中，按 mmd_shader -> BSDF_PRINCIPLED -> mmd_base_tex 补充
        if info["base_img"] is None:
            mmd_shader = nodes.get("mmd_shader")
            if mmd_shader:
                _scan_shader_graph(mmd_shader, info)
        if info["base_img"] is None:
            for n in nodes:
                if n.type == "BSDF_PRINCIPLED":
                    _scan_shader_graph(n, info)
                    if info["base_img"] is not None:
                        break
        if info["base_img"] is None:
            base_node = nodes.get("mmd_base_tex")
            if (
                base_node
                and base_node.type == "TEX_IMAGE"
                and base_node.image
                and not getattr(base_node, "mute", False)
            ):
                if not _is_toon_or_sphere_image(
                    base_node.image
                ) and not _is_non_color_data_image(base_node.image):
                    info["base_img"] = base_node.image

        # 兜底读取 sphere 节点
        if info["sphere_img"] is None:
            sp_node = nodes.get("mmd_sphere_tex")
            if sp_node and sp_node.type == "TEX_IMAGE" and sp_node.image:
                info["sphere_img"] = sp_node.image

        # 若节点连线完全失败，最后扫描非黑/非遮罩 TEX_IMAGE
        if info["base_img"] is None:
            for node in nodes:
                if (
                    node.type == "TEX_IMAGE"
                    and node.image
                    and not getattr(node, "mute", False)
                ):
                    if node.name.lower().startswith(_NON_BASE_NODE_PREFIXES):
                        continue
                    if _is_toon_or_sphere_image(node.image) or _is_non_color_data_image(
                        node.image
                    ):
                        continue
                    info["base_img"] = node.image
                    break

    return info


def extract_material_base_image(mat):
    return inspect_mmd_material_wiring(mat)["base_img"]


def _clean_blender_suffix(name: str) -> str:
    return re.sub(r"\.\d{3}$", "", name.strip().lower())


def _has_token(text: str, pattern: str) -> bool:
    return bool(re.search(rf"(^|[_\-\s\.\d\+])({pattern})($|[_\-\s\.\d\+])", text))


def classify_material_role(mat_name: str, img_name: str = "") -> str:
    m = _clean_blender_suffix(mat_name)
    i = _clean_blender_suffix(img_name)
    s = f"{m} {i}"

    # 1. 特效 / 高光 / 腮红 / 表情贴片 / 镜片
    if (
        any(
            kw in m
            for kw in (
                "目光",
                "目影",
                "眼影",
                "eyeshadow",
                "eye_shadow",
                "eyehi",
                "eye hi",
                "eyelight",
                "eye_light",
                "emo",
                "cheek",
                "blush",
                "照れ",
                "tere",
                "heng",
                "boli",
                "glass",
                "lens",
                "镜片",
                "鏡片",
                "玻璃",
                "yeti",
                "liquid",
                "液体",
                "fx",
                "effect",
                "特效",
                "光效",
                "光环",
                "halo",
                "腮红",
                "腮紅",
                "红晕",
                "紅暈",
                "脸红",
                "臉紅",
                "颜赤",
                "顔赤",
                "顏赤",
                "赤面",
                "颜+",
                "顔+",
                "顏+",
                "高光",
                "gaoguang",
                "saihong",
                "泪",
                "淚",
                "yanlei",
                "sticker",
                "贴纸",
                "貼紙",
                "decal",
                "半透",
                "biaoq",
            )
        )
        or any(
            kw in i
            for kw in (
                "eyehi",
                "eyelight",
                "eyeshadow",
                "cheek",
                "blush",
                "照れ",
                "tere",
                "sticker",
                "decal",
                "颜赤",
                "顔赤",
                "顏赤",
            )
        )
        or _has_token(m, r"(hi\d*|bq\d*)")
        or (
            _has_token(i, r"hi\d*")
            and "hair" not in i
            and "bangs" not in i
            and "发" not in i
            and "髮" not in i
        )
    ):
        return "fx_overlay"

    # 2. 眉毛 / 睫毛
    if any(
        kw in m
        for kw in (
            "lash",
            "mayu",
            "brow",
            "eyeline",
            "futae",
            "kuchisen",
            "二重",
            "双眼皮",
            "雙眼皮",
            "睫",
            "眉",
            "眼线",
            "眼線",
            "口线",
            "口線",
            "唇线",
            "唇線",
            "jiemao",
            "meimao",
            "yanxian",
        )
    ) or re.match(r"^(mei|jie)\d*$", m):
        return "lash_brow"

    # 3. 口腔
    if any(
        kw in m
        for kw in (
            "teeth",
            "tooth",
            "tongue",
            "mouth_in",
            "口舌",
            "口腔",
            "口内",
            "口內",
            "口中",
            "舌",
            "歯",
            "牙",
            "齿",
            "齒",
            "kounei",
        )
    ) or re.match(r"^(she|chi|ya)\d*$", m):
        return "mouth_inner"

    # 4. 眼睛
    if any(
        kw in m
        for kw in (
            "eye",
            "iris",
            "sclera",
            "hitomi",
            "目白",
            "白目",
            "眼白",
            "瞳",
            "目",
            "眼",
            "yanbai",
            "tongkong",
        )
    ) or ("eye" in i and "emo" not in i and "shadow" not in i and "hi" not in i):
        return "eye"

    # 5. 透明裁剪（翅膀/羽毛/蕾丝/镂空/头发高光片）
    is_hair_plus_tex = ("发+" in m or "髮+" in m or "hair+" in m) and (
        "发+" in i or "髮+" in i or "hair+" in i or "_hi" in i or "sp" in i
    )
    if (
        is_hair_plus_tex
        or any(
            kw in re.sub(r"no_?alpha\d*", "", s)
            for kw in (
                "alpha",
                "cutout",
                "lace",
                "fur",
                "frill",
                "feather",
                "wing",
                "翅膀",
                "羽毛",
                "蕾丝",
                "蕾絲",
                "镂空",
                "鏤空",
                "网纱",
                "網紗",
                "薄纱",
                "薄紗",
                "毛绒",
                "毛絨",
                "流苏",
                "流蘇",
            )
        )
        or (("hair" in i or "bangs" in i) and "_hi" in i)
    ):
        return "cutout_cloth"

    # 6. 脸部
    is_face_accessory = any(kw in m for kw in ("颜饰", "顔飾", "顏飾", "面饰", "面飾"))
    if not is_face_accessory and (
        any(
            kw in m
            for kw in (
                "face",
                "kao",
                "nose",
                "颜",
                "顔",
                "顏",
                "脸",
                "臉",
                "面部",
                "鼻",
                "lian",
            )
        )
        or (
            any(kw in i for kw in ("face", "kao", "颜", "顔", "顏"))
            and "emo" not in i
            and "cheek" not in i
            and "赤" not in i
        )
    ):
        return "face"

    # 7. 身体皮肤
    is_hand_skin = (m.startswith("手") or m.startswith("指")) and not any(
        ex in m for ex in ("套", "环", "鏈", "链", "饰", "飾", "甲", "护", "護", "2")
    )
    is_skin_tex = any(kw in i for kw in ("肌", "skin", "hada", "jifu", "pifu"))
    if (
        is_hand_skin
        or is_skin_tex
        or "指甲" in m
        or "nail" in m
        or any(
            kw in m
            for kw in (
                "skin",
                "hada",
                "naked",
                "sink",
                "肌",
                "素体",
                "素體",
                "皮肤",
                "皮膚",
                "jifu",
                "pifu",
            )
        )
    ):
        return "skin"

    # 8. 头发
    is_hair_accessory = any(
        kw in m
        for kw in (
            "发饰",
            "髪飾",
            "髮饰",
            "髮飾",
            "发卡",
            "髮卡",
            "发夹",
            "髮夾",
            "发带",
            "髮帶",
            "发圈",
            "髮圈",
            "发簪",
            "髮簪",
            "发冠",
            "髮冠",
            "发箍",
            "髮箍",
            "发结",
            "髮結",
        )
    )
    if not is_hair_accessory and any(
        kw in s
        for kw in (
            "hair",
            "bangs",
            "kami",
            "ahoge",
            "twintail",
            "ponytail",
            "髪",
            "髮",
            "头发",
            "頭髮",
            "前发",
            "前髮",
            "后发",
            "後髮",
            "侧发",
            "側髮",
            "刘海",
            "劉海",
            "呆毛",
            "鬓",
            "鬢",
            "马尾",
            "馬尾",
            "辫",
            "辮",
            "toufa",
            "liuhai",
            "发",
        )
    ):
        return "hair"

    # 9. 金属
    if any(
        kw in m
        for kw in (
            "金属",
            "金屬",
            "metal",
            "武器",
            "weapon",
            "镜框",
            "鏡框",
            "拉链",
            "拉鏈",
            "铁",
            "鐵",
            "钢",
            "鋼",
            "铜",
            "銅",
            "徽章",
        )
    ) or any(kw in i for kw in ("金属", "金屬", "metal", "weapon")):
        return "metal"

    return "cloth"


def classify_surface_for_normals(
    obj_name: str, mat_name: str, img_name: str = ""
) -> str:
    role = classify_material_role(mat_name, img_name)
    m = _clean_blender_suffix(mat_name)

    if role == "face":
        if "nose" in m or "鼻" in m or "zhou" in m:
            return "other"
        return "face_skin"

    if role == "skin":
        if (
            m.startswith("手")
            or "hand" in m
            or "finger" in m
            or "指甲" in m
            or "nail" in m
        ):
            return "other"
        return "body_skin"

    if role in (
        "fx_overlay",
        "lash_brow",
        "mouth_inner",
        "eye",
        "cutout_cloth",
        "hair",
        "metal",
    ):
        return "other"

    if any(
        kw in m
        for kw in (
            "披风",
            "披風",
            "娃娃",
            "鞋",
            "靴",
            "袜",
            "襪",
            "链",
            "鏈",
            "穗",
            "花",
            "辫",
            "辮",
            "金属",
            "金屬",
            "手",
            "头",
            "頭",
            "饰",
            "飾",
            "戒指",
            "袖",
        )
    ):
        return "other"

    s = f"{m} {_clean_blender_suffix(img_name)}"
    if (
        m in ("体", "體", "体上", "体下", "体2", "身体", "身體")
        or any(
            kw in s
            for kw in (
                "bdy",
                "body",
                "karada",
                "体上",
                "体下",
                "连衣裙",
                "連衣裙",
                "上衣",
                "下装",
                "下裝",
            )
        )
        or _has_token(s, r"(up|down)\d*")
    ):
        return "body_mixed"

    return "other"
