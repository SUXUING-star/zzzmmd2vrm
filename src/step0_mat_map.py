# --- START OF FILE step0_mat_map.py ---

import os
import re

_NON_BASE_NODE_PREFIXES = ("mmd_toon_tex", "mmd_sphere_tex", "mmd_sub_tex")
_NON_BASE_IMG_KEYWORDS = (
    "spa",
    "sph",
    "toon",
    "hair hi light",
    "alphamc",
    "bodymc",
    "mc12",
)
_TOON_BMP_STEMS = {"hair", "skin", "toon", "toon_defo", "defo", "shadow"}


def _is_toon_or_sphere_image(img) -> bool:
    if not img:
        return True
    name_low = img.name.lower()
    fp_norm = (img.filepath or "").replace("\\", "/").lower()

    if any(seg in fp_norm for seg in ("/spa/", "/sph/", "/toon/", "/toons/")):
        return True
    if fp_norm.endswith((".spa", ".sph")) or name_low.endswith((".spa", ".sph")):
        return True
    if any(kw in name_low for kw in _NON_BASE_IMG_KEYWORDS):
        return True

    stem = os.path.splitext(re.sub(r"\.\d{3}$", "", name_low))[0]
    ext = os.path.splitext(re.sub(r"\.\d{3}$", "", name_low))[1]
    if ext == ".bmp" and (stem in _TOON_BMP_STEMS or stem.startswith("toon")):
        return True
    return False


def _find_upstream_tex_image(node, depth=0):
    if not node or depth > 3:
        return None
    if node.type == "TEX_IMAGE" and node.image:
        if not _is_toon_or_sphere_image(node.image):
            return node.image
        return None
    for inp in getattr(node, "inputs", ()):
        if inp.is_linked:
            res = _find_upstream_tex_image(inp.links[0].from_node, depth + 1)
            if res:
                return res
    return None


def extract_material_base_image(mat):
    """准确提取 mmd_tools 或 Principled BSDF 中的 Base 贴图（避开 spa/sph/toon .bmp）"""
    if not mat or not mat.use_nodes or not mat.node_tree:
        return None
    nodes = mat.node_tree.nodes

    base_node = nodes.get("mmd_base_tex")
    if base_node and base_node.type == "TEX_IMAGE" and base_node.image:
        if not _is_toon_or_sphere_image(base_node.image):
            return base_node.image

    mmd_shader = nodes.get("mmd_shader")
    if mmd_shader and "Base Tex" in mmd_shader.inputs:
        inp = mmd_shader.inputs["Base Tex"]
        if inp.is_linked:
            img = _find_upstream_tex_image(inp.links[0].from_node)
            if img:
                return img

    for node in nodes:
        if node.type == "BSDF_PRINCIPLED":
            inp = node.inputs.get("Base Color")
            if inp and inp.is_linked:
                img = _find_upstream_tex_image(inp.links[0].from_node)
                if img:
                    return img

    for node in nodes:
        if node.type == "TEX_IMAGE" and node.image:
            if node.name.lower().startswith(_NON_BASE_NODE_PREFIXES):
                continue
            if _is_toon_or_sphere_image(node.image):
                continue
            return node.image
    return None


def _clean_blender_suffix(name: str) -> str:
    return re.sub(r"\.\d{3}$", "", (name or "").strip().lower())


def _strip_engine_prefix(name: str) -> str:
    """剥离 UE4/UE5/Unity 常见的 MI_ / M_ / Mat_ / T_ 前缀，保留核心词根"""
    s = _clean_blender_suffix(name)
    s = re.sub(r"^(?:mi|m|mat|mtl|t|tex)_[a-z0-9]*_", "", s)
    s = re.sub(r"^(?:mi|m|mat|mtl|t|tex)_+", "", s)
    return s


def _has_token(text: str, pattern: str) -> bool:
    return bool(re.search(rf"(^|[_\-\s\.\d\+])({pattern})($|[_\-\s\.\d\+])", text))


def classify_material_role(mat_name: str, img_name: str = "") -> str:
    """
    结合材质名与贴图名，一次性通杀：
    绝区零(ZZZ) / 鸣潮(WW) / 星穹铁道(HSR) / 原神(GI) / 碧蓝 / 蔚蓝档案 / 传统日系 MMD
    支持 简 / 繁 / 日 / 英 / 拼音 / UE(MI_) / Unity(Mat_) 命名规范
    """
    m = _clean_blender_suffix(mat_name)
    i = _clean_blender_suffix(img_name)
    m_clean = _strip_engine_prefix(mat_name)
    i_clean = _strip_engine_prefix(img_name)
    s = f"{m} {i} {m_clean} {i_clean}"

    # 剔除 "noalpha" / "no_alpha" 干扰，防止 "alpha" 子串误匹配 *_D_noalpha.png
    s_no_na = re.sub(r"no_?alpha\d*", "", s)

    # -------------------------------------------------------------------------
    # 1. 眼部高光 / 眼影 / 腮红红晕(含 颜赤/顔赤/顏赤/照れ) / 表情贴片 / 玻璃 / 镜片 / 特效
    # -------------------------------------------------------------------------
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
                "液體",
                "fx",
                "effect",
                "特效",
                "光效",
                "光环",
                "光環",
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
                "脸+",
                "臉+",
                "高光",
                "gaoguang",
                "saihong",
                "泪",
                "淚",
                "涙",
                "yanlei",
                "namida",
                "汗",
                "sweat",
                "sticker",
                "贴纸",
                "貼紙",
                "decal",
                "半透",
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
        or _has_token(m, r"hi\d*")
        or _has_token(m_clean, r"hi\d*")
        or (
            _has_token(i, r"hi\d*")
            and "hair" not in i
            and "bangs" not in i
            and "发" not in i
            and "髮" not in i
            and "髪" not in i
        )
    ):
        return "fx_overlay"

    # -------------------------------------------------------------------------
    # 2. 眉毛 / 睫毛 / 双眼皮线 / 眼线 / 口线
    # -------------------------------------------------------------------------
    if any(
        kw in m
        for kw in (
            "lash",
            "matsuge",
            "mayu",
            "brow",
            "eyeline",
            "eye_line",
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
    ) or re.match(r"^(mei|jie|mayu|lash|brow)\d*$", m_clean):
        return "lash_brow"

    # -------------------------------------------------------------------------
    # 3. 口腔内 / 舌头 / 牙齿
    # -------------------------------------------------------------------------
    if any(
        kw in m
        for kw in (
            "teeth",
            "tooth",
            "tongue",
            "mouth_in",
            "mouthin",
            "oral",
            "kuchi",
            "shita",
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
            "yachi",
            "shetou",
        )
    ) or re.match(r"^(she|chi|ya|ha|tooth|teeth|tongue)\d*$", m_clean):
        return "mouth_inner"

    # -------------------------------------------------------------------------
    # 4. 眼睛 / 眼白 / 瞳孔
    # -------------------------------------------------------------------------
    if any(
        kw in m
        for kw in (
            "eye",
            "iris",
            "sclera",
            "pupil",
            "hitomi",
            "shirame",
            "hakume",
            "目白",
            "白目",
            "眼白",
            "瞳",
            "目",
            "眼",
            "yanbai",
            "tongkong",
            "yanjing",
        )
    ) or (
        "eye" in i
        and "emo" not in i
        and "shadow" not in i
        and "hi" not in i
        and "lash" not in i
        and "brow" not in i
    ):
        return "eye"

    # -------------------------------------------------------------------------
    # 5. 头发高光叠层（如 发+ / 髮+ / MI_Bangs1+ / MI_Hair1+）优先进 cutout_cloth
    # -------------------------------------------------------------------------
    is_hair_plus_overlay = ("+" in m or "+" in i) and any(
        k in s for k in ("发", "髮", "髪", "hair", "bangs", "刘海", "劉海")
    )
    if is_hair_plus_overlay or (("hair" in i or "bangs" in i) and "_hi" in i):
        return "cutout_cloth"

    # -------------------------------------------------------------------------
    # 6. 脸部 / 头部皮肤 / 鼻子（必须在 cutout_cloth 的通用 alpha 判断之前！）
    #    兼容 颜/顔/顏/脸/臉/Face/Kao/Head/头/頭，排除 面饰/头饰/头环/头发
    # -------------------------------------------------------------------------
    is_face_or_head_accessory = any(
        kw in m
        for kw in (
            "颜饰",
            "顔飾",
            "顏飾",
            "面饰",
            "面飾",
            "面具",
            "面纱",
            "面紗",
            "眼罩",
            "头饰",
            "頭飾",
            "头环",
            "頭環",
            "头箍",
            "頭箍",
            "头冠",
            "頭冠",
            "头花",
            "頭花",
            "头纱",
            "頭紗",
            "头巾",
            "頭巾",
            "头带",
            "頭帶",
            "头盔",
            "頭盔",
            "头角",
            "頭角",
            "headband",
            "headwear",
            "headgear",
            "headdress",
            "hair",
            "bangs",
            "发",
            "髮",
            "髪",
        )
    )
    is_head_as_face = (
        m_clean in ("head", "头", "頭", "头部", "頭部")
        or re.match(r"^head\d*$", m_clean)
        or _has_token(i_clean, r"head\d*")
    )
    if not is_face_or_head_accessory and (
        is_head_as_face
        or any(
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
                "脸部",
                "臉部",
                "鼻",
                "lian",
                "mianbu",
            )
        )
        or (
            any(kw in i for kw in ("face", "kao", "颜", "顔", "顏", "脸", "臉"))
            and "emo" not in i
            and "cheek" not in i
            and "blush" not in i
            and "赤" not in i
        )
    ):
        return "face"

    # -------------------------------------------------------------------------
    # 7. 身体纯皮肤（必须在 cutout_cloth 之前！包含 肌/皮肤/素体/胳膊/脖/手 等裸露部位）
    # -------------------------------------------------------------------------
    is_body_part_accessory = any(
        ex in m
        for ex in (
            "套",
            "环",
            "環",
            "鏈",
            "链",
            "饰",
            "飾",
            "甲",
            "护",
            "護",
            "衣",
            "服",
            "袖",
            "领",
            "領",
            "袜",
            "襪",
            "鞋",
            "靴",
            "裤",
            "褲",
            "裙",
            "带",
            "帶",
            "绑",
            "綁",
            "绳",
            "繩",
            "扣",
            "表",
            "錶",
            "镯",
            "鐲",
            "戒",
        )
    ) and not any(k in m for k in ("指甲", "趾甲", "nail", "裤肌", "褲肌"))

    is_hand_or_limb_skin = not is_body_part_accessory and (
        (
            (m_clean.startswith("手") or m_clean.startswith("指"))
            and not m_clean.endswith("2")
        )
        or m_clean
        in (
            "胳膊",
            "手臂",
            "手腕",
            "手掌",
            "手指",
            "脖",
            "脖子",
            "颈",
            "頸",
            "锁骨",
            "鎖骨",
            "胸肌",
            "腹",
            "肚子",
            "背",
            "后背",
            "後背",
            "腋",
            "腿",
            "大腿",
            "小腿",
            "脚",
            "腳",
            "足",
        )
    )
    is_skin_tex = any(
        kw in i for kw in ("肌", "skin", "hada", "jifu", "pifu", "素体", "素體")
    )
    if (
        is_hand_or_limb_skin
        or is_skin_tex
        or "指甲" in m
        or "趾甲" in m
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
                "肉",
                "jifu",
                "pifu",
            )
        )
    ):
        return "skin"

    # -------------------------------------------------------------------------
    # 8. 头发 / 刘海（同时兼容 髪 / 髮 / 发 / MI_Hair / MI_Bangs，排除发饰类）
    # -------------------------------------------------------------------------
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
            "发花",
            "髮花",
            "辫子花",
            "辮子花",
            "hairpin",
            "hairband",
            "hairclip",
            "hairtie",
        )
    )
    if not is_hair_accessory and any(
        kw in s
        for kw in (
            "hair",
            "bangs",
            "kami",
            "maegami",
            "ushirogami",
            "ahoge",
            "twintail",
            "ponytail",
            "sideburn",
            "momiage",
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

    # -------------------------------------------------------------------------
    # 9. 需要透明裁剪的翅膀 / 羽毛 / 蕾丝 / 镂空 / 薄纱（使用剔除 noalpha 后的 s_no_na）
    # -------------------------------------------------------------------------
    if any(
        kw in s_no_na
        for kw in (
            "alpha",
            "cutout",
            "lace",
            "fur",
            "frill",
            "feather",
            "wing",
            "gauze",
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
    ):
        return "cutout_cloth"

    # -------------------------------------------------------------------------
    # 10. 金属 / 武器 / 镜框 / 拉链
    # -------------------------------------------------------------------------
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
            "金",
            "银",
            "銀",
            "徽章",
            "铠",
            "鎧",
        )
    ) or any(kw in i for kw in ("金属", "金屬", "metal", "weapon")):
        return "metal"

    return "cloth"


def classify_surface_for_normals(
    obj_name: str, mat_name: str, img_name: str = ""
) -> str:
    """用于步骤 0 皮肤法线光滑分类（通杀 ZZZ / 鸣潮 MI_ / 崩铁 / 原神 / 传统 MMD）"""
    role = classify_material_role(mat_name, img_name)
    m = _clean_blender_suffix(mat_name)
    i = _clean_blender_suffix(img_name)
    m_clean = _strip_engine_prefix(mat_name)
    i_clean = _strip_engine_prefix(img_name)
    s = f"{m} {i} {m_clean} {i_clean}"

    # 1. 脸部皮肤 -> 4轮焊接平滑 + 椭球面部法线混合
    if role == "face":
        if "nose" in m or "鼻" in m or "zhou" in m:
            return "other"
        return "face_skin"

    # 2. 纯身体皮肤（肌 / 胳膊 / 脖 / 腿 / 素体）-> 4轮焊接平滑（排除手指细节防糊）
    if role == "skin":
        if (
            m_clean.startswith("手")
            or m_clean.startswith("指")
            or "hand" in m
            or "finger" in m
            or "指甲" in m
            or "趾甲" in m
            or "nail" in m
        ):
            return "other"
        return "body_skin"

    # 3. 非服装/非身体类直接跳过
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

    # 4. 独立硬质饰品/鞋袜/披风跳过（注意：移除了会误杀 MI_Head 的 "头"/"頭"，仅排除 "头饰"/"头环" 等）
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
            "头饰",
            "頭飾",
            "头环",
            "頭環",
            "头箍",
            "頭箍",
            "头冠",
            "頭冠",
            "头盔",
            "頭盔",
            "饰",
            "飾",
            "戒指",
            "袖",
        )
    ):
        return "other"

    # 5. 身体混合材质（皮肤与衣服共用同一张贴图/材质槽，如 ZZZ 的 "体"、鸣潮的 "MI_Up1"/"MI_Down1"/"MI_Body"）
    if (
        m_clean
        in (
            "体",
            "體",
            "体上",
            "体下",
            "体1",
            "体2",
            "身体",
            "身體",
            "body",
            "bdy",
            "up",
            "down",
            "up1",
            "up2",
            "down1",
            "down2",
            "upperbody",
            "lowerbody",
            "torso",
        )
        or any(
            kw in s
            for kw in (
                "bdy",
                "body",
                "karada",
                "shenti",
                "torso",
                "upperbody",
                "lowerbody",
                "体上",
                "体下",
                "连衣裙",
                "連衣裙",
                "上衣",
                "下装",
                "下裝",
            )
        )
        or _has_token(s, r"(up|down|body|bdy)\d*")
    ):
        return "body_mixed"

    return "other"
