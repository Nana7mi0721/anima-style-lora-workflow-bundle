"""The wash (洗标) rule engine -- deterministic, zero-token caption normalisation.

Implements the rules of `Anima_style_LoRA_打标指南.md`:

  §3   hard constraints   single line, lowercase, spaces (no underscores;
                          score_* dropped), ", " separator, no leading comma, 20-45 tags,
                          trigger word first and unique
  §7.2 alias / deprecated table
  §7.3 colour downgrade + multicolored hair
  §7.4 implication folding (drop a parent tag when a child is present)
  §7.5 zero tolerance for negative forms (`no panties` / `no bra` are real tags)
  §7.6 descriptor whitelist (lighting / composition words that are not booru tags)
  §7.7 hallucinated tags (post_count == 0) are dropped
  §4   seven-slot ordering

Everything here runs offline against the local danbooru dictionaries; the only
optional network step is `verify --online`.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from pathlib import Path

from . import curate, dicts, manifest as manifest_mod, net, state

# --------------------------------------------------------------------------
# default rules -- mirrors the guide's §7.2 / §7.6 tables
# --------------------------------------------------------------------------
NEGATION_RX = r"^(no|without|not|never)\b"

DEFAULT_RULES: dict = {
    "trigger": "",
    # 指南 §2.3「该删的」+ §2.4「该保留的」：判据不是出现频率，而是「有没有固定视觉对应物」。
    # ⇒ 水印/签名/logo **不在这里禁**（有像素对应），改由 watermark_tags + 修补状态决定（见 cmd_wash）。
    "drop_exact": [
        # quality / meta 常量（无视觉对应物）
        "best quality", "high quality", "masterpiece", "amazing quality", "very aesthetic",
        "absurdres", "highres", "hi res", "lowres", "commentary", "commentary request",
        "translated", "translation request", "bad id", "bad source", "third party edit",
        "uncensored", "photoshop", "digital version", "digital media", "artist revision",
        "detexted", "wallpaper", "url",
        # 文字族：danbooru 已废弃整族，改由 speech bubble / sound effects / logo 承载（§2.3）
        "text", "japanese text", "english text", "chinese text", "korean text",
        # booru bookkeeping（描述的是帖子本身，不是画面）
        "tagme", "tag me", "artist request", "character request", "copyright request",
        "bad pixiv id", "bad twitter id", "bad link",
        "resized", "downscaled", "sample", "image sample", "jpeg artifacts",
        "check commentary", "english commentary",
        # 评级词：**按用户拍板保留**（`safe`/`sensitive`/`questionable`/`explicit`/`nsfw`/`general`，
        # 含 `rating safe` 这类空格形）。指南 §4.3 的官方段 [quality/meta/year/safety] 是「一般不写」，
        # 但用户既有数据集整族都带评级词，保持形态一致优先。冒号形 `rating:safe` 与 `score_*`
        # 仍在 drop_regex 里当结构性噪声丢掉（不是标签形态）。
        # 自证词 / 模型自造词（§2.3 meta）
        "detailed", "beautiful", "anime style", "anime", "illustration", "art", "artwork",
        "digital art", "picture", "image", "visible",
        # 已废弃且无别名（§7.2「删除」）
        "areola", "areolae", "bangs",
        #
        # ⚠️ 下面这些**故意不在**名单里，改动前先读指南：
        #   `looking at viewer` / `open mouth` / `closed mouth` / `solo focus`
        #     —— 指南 §11.1 的成品示例里就有它们（表情/视线是 §4.2 归槽位 2 的「变化因素」）
        #   `topless` → `breasts out`、`slender` → `skinny`、`smiling` → `smile`、
        #   `group shot` → `group picture`、`on all fours` → `all fours`、
        #   `hair clip` → `hairclip`、`hairy arms` → `arm hair`、`looking away` → `looking to the side`、
        #   `front/back/side view` → `straight-on`/`from behind`/`from side`、
        #   `left side ponytail` → `side ponytail`、`eyes closed` → `closed eyes`、
        #   `mouth open` → `open mouth`、`from front` → `straight-on`
        #     —— §7.2/§7.6/§7.7 要求**换成现行形**，不是丢弃；它们都在 aliases 里。
        #     曾经它们同时躺在 drop_exact 里，而 drop_exact 检查在别名之前 ⇒ 别名成了死代码，
        #     真实的"变化因素"被静默丢掉（63 张真实 caption 审计：`looking at viewer` 命中 58 次）。
    ],
    "drop_regex": [
        NEGATION_RX,   # §7.5
        r"^(rating:\s*|score_\d|score_)",
        r"^\d{4}$",                       # bare year tags
        r"^(19|20)\d{2}$",
        r"\bnot\s+\w+",                   # "tongue not out"
        r"visible$",                      # "X visible"
        r"^slightly\s",                   # "slightly X"
        r"^twin tails$",
        r"^(very|really|extremely)\s+",
        r"^[a-z]+_?style$",               # "anime_style"
        r"^\([a-z]+\)$",                  # 模板占位符残留 "(series)" / "(artist)"
        r"^[a-z]$",                       # 单字母碎片；词典认识的 `v`/`w` 不受影响
    ],
    # 画风 LoRA 专用：这些是媒介/笔触/上色描述，不是画面内容。留在 caption 里会把
    # 画风特征从触发词手里吸走（Anima Base v1.0 调研 §2「共性画风与媒介词」）。
    # 只对 kind=style 生效，数据集仍可在 wash_rules.json 里追加或清空这张表。
    "style_tags_drop": [
        "painterly", "cel shading", "anime coloring", "flat color", "no lineart",
        "thick outlines", "soft shading", "oil painting", "watercolor", "pastel colors",
        "vibrant", "anime screencap", "anime screenshot", "traditional media",
        "digital painting", "lineart", "line art", "sketch style",
    ],
    # `anime screencap` 会先经 aliases 归一为 `anime screenshot`。两条同时列出，
    # 是为了让 kind=style 无论输入新旧写法都丢弃；非 style 数据集则保留归一后的
    # `anime screenshot`（规则本身合理，不要误以为重复项是笔误）。
    "aliases": {
        "pantsu": "panties", "seifuku": "serafuku", "megane": "glasses", "naked": "nude",
        "topless": "breasts out", "ass grab": "grabbing another's ass",
        "ass_grab": "grabbing another's ass", "breast grab": "grabbing another's breast",
        "breast_grab": "grabbing another's breast", "breast hold": "grabbing own breast",
        "breast_hold": "grabbing own breast", "tan lines": "tanlines", "tan_lines": "tanlines",
        "bunny ears": "rabbit ears", "bunny_ears": "rabbit ears", "swimsuits": "swimsuit",
        "bikini top": "bikini top only", "bikini_top": "bikini top only",
        "semen": "cum",
        "looking away": "looking to the side", "cowgirl": "cowgirl position",
        "smiling": "smile", "slender": "skinny", "group shot": "group picture",
        "on all fours": "all fours", "hair clip": "hairclip", "hairy arms": "arm hair",
        "reverse cowgirl": "reverse cowgirl position", "tights": "pantyhose", "sofa": "couch",
        "indoor background": "indoors", "outdoor background": "outdoors",
        "low angle": "from below", "high angle": "from above", "thigh-highs": "thighhighs",
        "thigh highs": "thighhighs", "hand on face": "hand on own face",
        "hand on cheek": "hand on own cheek", "nopan": "no panties",
        "shimapan": "striped panties", "twin tails": "twintails", "twintail": "twintails",
        "barefeet": "barefoot",
        # §7.2 表里其余条目 + §6.3 的"口语形"→现行形（逐条核过词典：目标标签都真实存在）
        "eyes closed": "closed eyes", "mouth open": "open mouth",
        "front view": "straight-on", "back view": "from behind", "side view": "from side",
        "from front": "straight-on", "left side ponytail": "side ponytail",
        "bikini pull": ["clothes pull", "one breast out"],   # §7.2：废弃后拆成两个现行标签
        # §7.7「不存在的标签」：词典没有这些写法，但同义现行标签存在（逐个核过词典）
        "bunny girl": "playboy bunny", "gluteal fold": "gluteal sulcus", "aftersex": "after sex",
        # 站点拼写差异（yande.re 的标签拼法比 danbooru 松，实测遇到）
        "chinadress": "china dress", "garter": "garter belt", "nekomimi": "cat ears",
        "thighhigh": "thighhighs",
        # 用户真实数据里出现过、实测词典查无此行形的写法（dict-check 会报"词典里没有"，
        # 这里给出可以照写的现行形；目标标签都逐个核过词典）
        "see through": "transparent", "see-through": "transparent",
        #   —— danbooru 把 see-through 并进了 transparent（词典里只有 see-through_hat 这类派生）
        "fate": "fate (series)",
        #   —— 裸 fate 不存在；映射成 IP 系列名后会被 category=3 的"IP 永不添加"规则丢掉（正解）
        "erect nipples": "nipples",
        #   —— danbooru 没有 erect nipples / hard nipples 这种标签；保留可见特征本身
        "onomatopoeia": "sound effects",
        #   —— danbooru 现行形为 sound_effects（mikaze #14）
        # Anima 模型卡只收录新写法 `anime screenshot`；旧词会静默失效。
        "anime screencap": "anime screenshot",
        # `rating:safe` / `rating safe` 是打标器/站点导出的常见形态；Anima 训练侧用裸值。
        "rating:safe": "safe", "rating: safe": "safe", "rating safe": "safe",
        "rating:sensitive": "sensitive", "rating: sensitive": "sensitive",
        "rating sensitive": "sensitive",
        "rating:questionable": "questionable", "rating: questionable": "questionable",
        "rating questionable": "questionable",
        "rating:nsfw": "nsfw", "rating: nsfw": "nsfw", "rating nsfw": "nsfw",
        "rating:explicit": "explicit", "rating: explicit": "explicit",
        "rating explicit": "explicit",
        "rating:general": "general", "rating: general": "general", "rating general": "general",
    },
    "alias_extra": [],          # [{from:..., to:...}] per-dataset additions
    "drop_parent_when_child": True,
    "keep_parent_tags": ["solo", "1girl", "1boy", "breasts", "hair", "clothes"],
    "color_downgrade": {
        "light blue": "blue", "pale blue": "blue", "sky blue": "blue", "dark blue": "blue",
        "navy blue": "blue", "silver": "white", "platinum": "white", "snow white": "white",
        "golden": "yellow", "gold": "yellow", "amber": "yellow", "blonde": "blonde",
        "ash": "grey", "gray": "grey", "charcoal": "black", "jet black": "black",
        "crimson": "red", "scarlet": "red", "maroon": "red", "rose": "pink",
        "magenta": "pink", "violet": "purple", "lavender": "purple", "lilac": "purple",
        "emerald": "green", "mint": "green", "olive": "green", "teal": "blue",
        "turquoise": "blue", "cyan": "blue", "aqua": "blue", "cream": "white",
        "beige": "brown", "tan": "brown", "chocolate": "brown", "chestnut": "brown",
        "auburn": "brown", "ginger": "orange", "rainbow": "multicolored",
    },
    "hair_colors": ["black", "blonde", "blue", "brown", "green", "grey", "orange", "pink",
                    "purple", "red", "white", "multicolored", "two-tone", "gradient"],
    "eye_colors": ["black", "blue", "brown", "green", "grey", "orange", "pink", "purple",
                   "red", "white", "yellow", "multicolored", "heterochromia", "two-tone"],
    # 评级词：**用户拍板保留**（指南 §4.3 的官方段 [quality/meta/year/safety]「一般不写」，
    # 但用户既有数据集整族带评级词，形态一致优先）。它们不是 danbooru 的 tag 而是 rating 值，
    # 所以词典查不到 —— 单独一张表，既免于被记成 unknown，也让 classify() 把它们排到
    # **触发词之后、主体之前**（就是官方段的位置），而不是掉进槽位 0。
    "rating_tags": ["safe", "sensitive", "questionable", "explicit", "nsfw", "general",
                    "rating safe", "rating questionable", "rating explicit"],
    "descriptor_whitelist": [
        "warm tone", "cool tone", "soft lighting", "soft light", "bright lighting",
        "natural lighting", "warm lighting", "dim lighting", "cinematic lighting",
        "soft shadows", "side lighting", "strong light", "strong shadows",
        "hard shadow pattern", "low contrast", "cool-warm mixed", "bright indoor light",
        "sunlight from left", "sunlight through blinds", "soft body highlight",
        "diagonal composition", "multi-figure composition", "eye level",
        "foreground focus on hips",
        "blue watermark", "red watermark",
    ],
    "framing_tags": [
        "upper body", "lower body", "full body", "cowboy shot", "close-up", "portrait",
        "from above", "from below", "from behind", "from side", "straight-on",
        "wide shot", "dutch angle", "profile", "head out of frame", "feet out of frame",
        "foreground", "depth of field", "blurry background", "backlighting", "silhouette",
    ],
    # 水印区（槽位 7，指南 §8.1/§11.1）：**仅含画师/站点标识类**（修补后可随图丢弃）。
    # mikaze #3：画面元素类文字标签（speech bubble / sound effects / thought bubble / text focus）
    # 必须与水印标识解耦——patched 只说明文字被修过，不代表气泡或拟声词没了，绝不能无条件整族删！
    "watermark_tags": [
        "watermark", "sample watermark", "blue watermark", "red watermark", "color watermark",
        "signature", "logo", "artist logo", "artist name", "web address",
        "twitter username", "pixiv username", "patreon username", "skeb username",
        "fanbox username",
    ],
    "scene_text_tags": [
        "speech bubble", "thought bubble", "sound effects", "text focus",
    ],
    "people_tags": ["1girl", "2girls", "3girls", "4girls", "5girls", "6+girls", "1boy", "2boys",
                    "3boys", "4boys", "5boys", "6+boys", "solo", "multiple girls", "multiple boys",
                    "male focus", "female focus", "everyone", "hetero", "yuri", "yaoi", "group",
                    "no humans", "1other", "2others", "3others", "multiple others", "other focus"],
    # 指南 §8.3：关系标签同归槽位 1（人数 + 关系 + 角色名）。这些词按 danbooru 的 l1 会掉进
    # 槽位 3/6（`solo focus` 曾掉进 6、`group sex` 掉进 3、`bisexual` 无 l1 掉进 0），
    # 所以单独成表、在槽位判定最前面命中。
    "relation_tags": ["solo focus", "faceless male", "bisexual", "group sex", "threesome",
                      "ffm threesome", "mmf threesome", "orgy", "multiple views"],
    "sex_tags": [
        "sex", "vaginal", "anal", "oral", "fellatio", "cunnilingus", "paizuri", "handjob",
        "masturbation", "penetration", "cum", "cum in pussy", "cum on body", "nipples",
        "pussy", "penis", "anus", "ass", "testicles", "pubic hair", "nude", "bottomless",
        "topless", "breasts out", "pussy juice", "saliva", "ahegao", "orgasm",
        "missionary", "doggystyle", "cowgirl position", "reverse cowgirl position",
        "spread legs", "on back", "all fours", "standing sex", "suspended congress",
        "mating press", "prone bone", "against wall", "sex from behind", "fellatio",
        # §8.4 的性描写词汇里 l1=身体/表情、会被误判成槽位 2 的（cumdrip 实测掉进 2）
        "cumdrip", "cum on breasts", "cum on ass", "cum on clothes", "cum on face",
        "squirting", "clitoris", "clitoral stimulation", "large insertion",
        "imminent penetration", "after sex", "after fellatio", "after vaginal",
    ],
    # Markers that an actual sex act is happening.  Nudity alone (`nipples`,
    # `nude`, `bottomless`) is NOT one: a clothed shirt-lift pin-up does not need
    # a vision pass for "position", and flagging it would burn a subagent run.
    "act_tags": [
        "sex", "vaginal", "anal", "penetration", "fellatio", "cunnilingus", "paizuri",
        "handjob", "masturbation", "sex from behind", "standing sex", "mating press",
        "prone bone", "suspended congress", "missionary", "doggystyle",
        "cowgirl position", "reverse cowgirl position", "cum in pussy", "pussy juice",
        "ahegao", "penis", "testicles",
    ],
    "position_known_tags": [
        "missionary", "doggystyle", "cowgirl position", "reverse cowgirl position",
        "mating press", "prone bone", "suspended congress", "standing sex",
        "sex from behind", "spread legs", "on back", "all fours",
    ],
    "slot_overrides": {},          # tag -> slot, highest priority
    # 词典 category 整类丢弃（指南 §2.3）：1=artist（由触发词承载）、3=copyright（IP 系列名
    # 「永不添加」）、5=meta（无视觉对应物的常量）。实测 watermark / signature / logo /
    # speech bubble / sound effects / censored / mosaic censoring 在 danbooru 口径下都是
    # general(0)，不会被整类丢弃误伤；category_keep 是逃生门，命中者不参与整类丢弃。
    "category_drop": [1, 3, 5],
    "category_keep": [
        "watermark", "sample watermark", "blue watermark", "red watermark", "signature",
        "logo", "artist logo", "artist name", "web address", "twitter username",
        "pixiv username", "patreon username", "skeb username", "fanbox username",
        "speech bubble", "sound effects", "censored", "mosaic censoring", "bar censor",
        "traditional media", "sketch", "monochrome", "lineart",
        # `original`：danbooru 把它归在 copyright 类，但它不是 IP 系列名，而是"原创非二创"这一
        # 事实陈述（§2.3 禁的是 `touhou`/`blue_archive` 这类系列名）。用户自己的 63 张 arata
        # caption 里 52 张都写了它 ⇒ 丢掉等于替用户改口径。要跟随 §2.3 的严格读法，
        # 把它从这里删掉即可（或在 wash_rules.json 里设 category_keep 整体覆盖）。
        "original",
    ],
    # 角色名频率门槛。指南 §8.2 建议 4（低频角色学不会，只会把画风打散成噪声；阈值演变
    # 10 → 5 → 4），但**本预设按用户拍板取消**：0 = 不限制，出现几次都保留。
    # 想跟随指南就把它改成 4（wash 会打印「[wash] 角色阈值 §8.2：…」确认已生效）。
    "character_min_images": 0,
    "unknown_policy": "report",    # report | drop | keep | alias-to-canonical
    # 词典不认识的写法 → 现行形（unknown_policy=alias-to-canonical 时启用）。
    # 与 aliases 的分工：aliases 是**无条件**展开（词典认识的也换），这里只在"查无此标签"
    # 时兜底归一，避免像旧行为那样把整类废弃写法静默丢掉（复盘痛点 10）。
    "canonical_map": {},
    # 外部标识整族（§8.1）。图**没被修补**时这些标签是该写的——水印有固定像素对应，
    # 标了模型才把那片像素归因到 watermark 而不是画风；所以默认保留。
    # `--drop-marks` 把整族当 banned 丢，给 clean/ 这种已 PS 去签名的桶用（复盘痛点 9）。
    "mark_tags": [
        "watermark", "blue watermark", "red watermark", "white watermark", "black watermark",
        "signature", "artist name", "artist logo", "twitter username", "web address",
        "sample watermark", "logo", "text", "english text", "chinese text",
        "korean text", "japanese text",
    ],
    # 冲突族覆盖表（空 = 用内置 CONFLICT_GROUPS）；prefer 是并集冲突时的裁决方
    "conflict_groups": {},
    "prefer": "",                  # "" | "A"（图源标签）| "C"（既有 caption）
    "min_tags": 20,
    "max_tags": 45,
    # 指南 §3.1：实测成品是纯标签串，混排自然语言「可选，非默认」。要保留来源 caption 里
    # 的散文尾巴（空间布局/光照方向/材质氛围）就在这里改 true。
    "keep_natural_language": False,
    # 评级词是否丢弃（默认 False 保留；若自动打标产出的 explicit/nsfw/safe/sensitive 不需要，
    # 可在 wash_rules.json 设 true 或传 --drop-rating）
    "drop_rating_tags": False,
    # 双通道（Qwen3 + T5）都是 512 token；标签数上限只是第一道闸，这里按文本估算兜底。
    "max_caption_tokens": 512,
    "token_warn_ratio": 0.9,
    # 无触发词保护切片：这些桶里的 caption 不插触发词、verify 不查触发词位置。
    "protect_buckets": ["protect", "protect_slice", "reg", "regularization"],
    # 项目级容忍白名单（mignon E1/E2）：用户已拍板放行的 verify / preflight 项
    # 如 ["too-many-tags", "conflict-hair-length"]，不每轮重复刷屏
    "ignore_issues": [],
    # 本地/pawchive 源天然无 A 源时可设 true，免得每轮 wash 亮 A=none 告警让人脱敏
    "ignore_a_none_warning": False,
}


# danbooru tag category -> 丢弃理由（指南 §2.3）
_CAT_WHY = {1: "artist-tag(由触发词承载)", 3: "copyright-ip(永不添加)", 5: "meta-constant"}
# 这几条是「策略开关」而不是「标签清单」：覆盖时整体替换，这样设成 [] 能真的关掉
_REPLACE_KEYS = {"category_drop", "style_tags_drop", "protect_buckets"}


def _merge_rules(rules: dict, over: dict) -> None:
    """Overlay one rule layer. Tag lists are **additive** (a dataset can only add bans),
    except the policy keys in _REPLACE_KEYS where "set it to [] to turn the rule off"
    has to work."""
    for k, v in over.items():
        if k in _REPLACE_KEYS:
            # 防御性深拷贝：v 是 Config 里那个**活的对象**，直接接管后再 append 会把这个
            # 数据集的内存配置改掉（下一个数据集/下一次 load_rules 就会看到被污染的值）
            rules[k] = json.loads(json.dumps(v))
        elif isinstance(v, dict) and isinstance(rules.get(k), dict):
            rules[k].update(v)
        elif isinstance(v, list) and isinstance(rules.get(k), list):
            rules[k] = rules[k] + [x for x in v if x not in rules[k]]
        else:
            rules[k] = v


def resolve_trigger(ds, trigger: str = "") -> str:
    """触发词的唯一解析入口：显式参数 → manifest.trigger。

    真实使用踩过的坑：`cmd_apply_review` 里写的是 `rules.get("trigger")`，而
    `load_rules()` **从不设这个键**（触发词不是规则，是数据集属性）⇒ 补标之后
    caption 首位的触发词被整条洗掉。所有阶段都从这里取触发词。
    """
    text = str(trigger or "").strip()
    if text:
        return text
    try:
        return str(manifest_mod.ensure(ds).trigger or "").strip()
    except Exception:
        return ""


def protect_bucket_names(rules: dict) -> set[str]:
    """无触发词保护切片的桶名（默认 protect/reg；可在 wash_rules.json 覆盖）。"""
    return {str(x).strip().lower() for x in (rules.get("protect_buckets") or ())
            if str(x).strip()}


def is_protect_bucket(label: str, rules: dict) -> bool:
    return str(label or "").strip().lower() in protect_bucket_names(rules)


def load_rules(ds=None, extra: dict | None = None) -> dict:
    """DEFAULT_RULES → 配置文件的 wash 段（bundle 默认 + runtime 覆盖）→ 数据集 wash_rules.json
    → CLI 覆盖。数据集的 wash 段曾经是**死配置**（定义了但没人读），现在真的接上了。
    最后追加训练目标（manifest 的 kind）带来的差异——指南 §5 的规则是按类型分的。"""
    rules = json.loads(json.dumps(DEFAULT_RULES))
    if ds is not None:
        _merge_rules(rules, ds.cfg.get("wash") or {})
        path = ds.pipe_dir / "wash_rules.json"
        if Path(path).exists():
            _merge_rules(rules, json.loads(Path(path).read_text(encoding="utf-8")))
        try:
            rules["kind"] = manifest_mod.ensure(ds).cfg("kind", "style") or "style"
        except Exception:                       # manifest 读不动就按 style 走，别让洗标挂掉
            rules["kind"] = "style"
    if extra:
        rules.update(extra)
    _apply_kind_rules(rules)
    return rules


# 类型差异（指南 §5 / §8.2）：默认（style/scene/object/clothing）保留数据集内高频角色名，
# 但**角色 LoRA 相反——身份由触发词承载，角色名 tag 整类不写**（§5.2「角色名 tag 与触发词
# 二选一」、§8.2「角色 LoRA 相反：不写角色名」）。
_KIND_DROP_CATS = {"character": [4]}
_KIND_NOTE = {
    "character": "角色 LoRA：角色名 tag 由触发词承载，整类剔除（§5.2 / §8.2）；固有特征"
                 "（发色/瞳色）剪不剪是逐数据集决策，判据是出现比例 ≥0.9",
    "style": "画师风格 LoRA：角色 tag 默认保留（本预设不看频次，§8.2 的 ≥4 阈值已按用户拍板取消），"
             "去留交用户裁决；不要描述风格本身（§5.3）",
    "clothing": "服装 LoRA：角色/服装/姿势/环境四层必须解耦（§5.4）",
    "scene": "场景 LoRA：构图多样（远/中/近景、横/竖）是第一要求（§5.5）",
    "object": "物体/概念 LoRA：写朝向与状态（open/closed/folded/worn/in use），§5.5",
}


def _apply_kind_rules(rules: dict) -> None:
    kind = rules.get("kind") or "style"
    if kind == "style":
        rules["drop_exact"] = sorted(set(rules.get("drop_exact") or ())
                                     | {normalize_tag(t) for t in (rules.get("style_tags_drop") or ())})
    if kind in _KIND_DROP_CATS:
        rules["category_drop"] = list(rules.get("category_drop") or [])
        for cat in _KIND_DROP_CATS[kind]:
            if cat not in rules["category_drop"]:
                rules["category_drop"].append(cat)
    if kind == "character":
        # 身份进触发词后，角色名不再逐张写（频率阈值本来就无关了）
        _CAT_WHY[4] = "character-name(由触发词承载)"
        rules["character_min_images"] = 0
    else:
        _CAT_WHY.pop(4, None)                   # 别把 character 的措辞留给下一个数据集
    rules["kind_note"] = _KIND_NOTE.get(kind, "")


# --------------------------------------------------------------------------
# token level transforms
# --------------------------------------------------------------------------
_WS = re.compile(r"\s+")


# 表情/符号类标签**都是真标签**（`:|` 14582、`@_@` 56496、`>_<` 94748、`o_o` 29002、
# `...` 79543），而旧的 `normalize_tag` 无脑 `.strip(".,;:")` + `replace("_"," ")` 会把它们洗坏：
# `:|` → `|`、`@_@` → `@ @` ⇒ caption 里留下词典查不到的假标签（复盘痛点 3 实测到的
# `0060` 的 `|`）。下面两份白名单让纯符号标签原样通过。
_SYMBOL_TAGS = frozenset({
    ":|", ":-|", ":/", ":-/", ":3", ":d", ":o", ":p", ":q", ":x", ":(",
    ">_<", ">w<", "^_^", "-_-", "o_o", "0_0", "u_u", "._.", "x_x", "t_t", ";_;",
    "@_@", "!?", "?", "!!", "...", "..", "♪", "♡", "☆",
})
_SYMBOL_RX = re.compile(r"[^\w\s]+(?:_[^\w\s]+)*\Z")


def normalize_tag(tag: str) -> str:
    t = tag.strip().strip('"').strip("'").strip()
    # 训练 .txt 保留角色/作品名的原样括号（`hikari (blue archive)`）；反斜杠只属于
    # ComfyUI/Forge 等推理前端的加权转义，不能写进训练集。
    t = t.replace("\\(", "(").replace("\\)", ")")
    low = t.lower()
    if low in _SYMBOL_TAGS or (low and _SYMBOL_RX.fullmatch(low)):
        return low                     # 纯符号标签：标点与下划线都别动
    if low.startswith("@"):
        # mignon D1 根因：触发词（如 @mignon_doujin）绝不能把下划线替换成空格，
        # 否则 wash 会生成 `@mignon doujin` 导致触发词隐形分裂！
        return _WS.sub(" ", t.strip(".,;:")).lower()
    t = t.strip(".,;:")
    t = t.replace("_", " ")
    t = _WS.sub(" ", t)
    t = t.lower()
    t = re.sub(r"^\d+\s*(girl|boy)s?$", lambda m: m.group(0).replace(" ", ""), t)
    return t


def lookup_key(tag: str) -> str:
    """空格形 → danbooru 词典键（下划线形），并剥掉转义括号的反斜杠。

    用户的真实 caption 用 danbooru 的转义写法（`hikari \\(blue archive\\)`），
    而词典键是 `hikari_(blue_archive)`；不剥反斜杠就会被误判成"词典里没有"。
    输出侧保留用户的写法（§3 约束 11「一个数据集内形态统一」），只在这里归一查询用。
    """
    return tag.replace("\\", "").replace(" ", "_")


# 这几条正则描述的是「结构性噪声」，不是启发式猜测：即便词典认识这个字符串也要拦。
# 其余 drop_regex 只对**词典不认识的**字符串生效 —— 否则 `very long hair`（真标签，105 万帖）
# 会被 `^(very|really|extremely)\s+` 杀掉、`doggystyle` 会被 `^[a-z]+_?style$` 杀掉。
_BAN_ALWAYS = frozenset({
    NEGATION_RX,
    r"^(rating:\s*|score_\d|score_)",
    r"^\d{4}$",
    r"^(19|20)\d{2}$",
})


def is_negative(tag: str, rules: dict, td=None) -> bool:
    """Negation filter (guide 7.5) + the guide's prose/noise regexes.

    `no shoes`(125797 posts) / `no humans`(235767) / `no mouth` / `no headwear`
    are real, heavily used danbooru tags, so a leading negation is only treated
    as a hallucinated negative (`no cum`, `no penetration`, `tongue not out`)
    when the dictionary does not know the string.

    同理：`very long hair` / `very short hair` / `doggystyle` 都真实存在，
    所以启发式正则（`^(very|...)\\s+`、`^[a-z]+_?style$`、`visible$`、`^slightly\\s`）
    只在词典不认识该字符串时才生效。
    """
    known = td is not None and lookup_key(tag) in td
    for rx in rules["drop_regex"]:
        if not re.search(rx, tag):
            continue
        if known and rx not in _BAN_ALWAYS:
            continue
        if known and rx == NEGATION_RX:
            continue
        return True
    return False


def downgrade_color(tag: str, rules: dict) -> str:
    """silver hair -> white hair / light blue eyes -> blue eyes."""
    for suffix, allowed in (("hair", rules["hair_colors"]), ("eyes", rules["eye_colors"])):
        if tag.endswith(" " + suffix) or tag == suffix:
            head = tag[: -len(suffix)].strip()
            if not head:
                return tag
            if head in allowed:
                return tag
            parts = head.split()
            for i in range(len(parts)):
                cand = " ".join(parts[i:])
                if cand in rules["color_downgrade"]:
                    return f"{rules['color_downgrade'][cand]} {suffix}"
            if len(parts) > 1 and parts[-1] in allowed:
                return f"{parts[-1]} {suffix}"
    return tag


def apply_implication(tags: list[str], td, rules: dict) -> tuple[list[str], list[str]]:
    """§7.4 -- drop a parent tag when a more specific child is present."""
    if not rules.get("drop_parent_when_child"):
        return tags, []
    present = set(tags)
    dropped: list[str] = []
    keep = set(rules.get("keep_parent_tags") or [])
    out = []
    for t in tags:
        parent_children = td.children.get(lookup_key(t)) or set()
        # a tag is a parent if some present tag has it as its dict parent
        is_parent = any(td.parent(lookup_key(x)) == lookup_key(t) for x in present)
        if is_parent and t not in keep and parent_children:
            dropped.append(t)
            continue
        out.append(t)
    return out, dropped


def fold_pairs(tags: list[str], rules: dict) -> list[str]:
    """A-priori folding pairs that are not in the dictionary parent graph."""
    pairs = [
        ({"cat ears", "dog ears", "fox ears", "rabbit ears", "animal ears"}, "animal ears"),
        ({"school swimsuit", "swimsuit", "bikini"}, "swimsuit"),
        ({"lace-trimmed bra", "sports bra", "bra"}, "bra"),
        ({"thighhighs", "pantyhose", "black thighhighs", "white thighhighs"}, "thighhighs"),
    ]
    out = []
    for t in tags:
        drop = False
        for group, parent in pairs:
            if t == parent and (group - {parent}) & set(tags):
                drop = True
                break
        if not drop:
            out.append(t)
    return out


def add_implied(tags: list[str], rules: dict, blocked: set[str] | None = None) -> list[str]:
    """§7.3 -- more than one hair colour implies multicolored hair.

    `blocked` 是这张图的**人工删除名单**：用户显式删掉 `multicolored hair` 之后，
    再跑 wash / fix-caption 不该被这条蕴含规则自动补回去（否则「删了又回来」，用户
    只能反复删；fanzzz 复盘里就有人干脆放弃用 --remove）。其它标签不受影响。
    """
    if blocked and "multicolored hair" in blocked:
        return tags
    hair = {t.split(" hair")[0] for t in tags if t.endswith(" hair") and
            t.split(" hair")[0] in rules["hair_colors"]}
    if len(hair) >= 2 and "multicolored hair" not in tags:
        tags.append("multicolored hair")
    return tags


# --------------------------------------------------------------------------
# slot classification (§4.1)
# --------------------------------------------------------------------------
SLOT_NAMES = {1: "subject", 2: "appearance", 3: "pose", 4: "scene", 5: "lighting",
              6: "framing", 7: "watermark", 0: "other"}

_L1_SLOT = {
    "服装": 2, "头发": 2, "眼睛": 2, "身体": 2, "饰品": 2, "表情": 2, "cosplay": 2,
    "动作": 3, "背景": 4, "物品": 4, "食物": 4, "动物": 4, "构图": 6,
    "画风": 5, "画师": 7, "人数": 1, "作品": 0,
}


# 第 2 槽位的"表情 / 视线"关键词（§4.2）。必须排在词典 l1 之前，见 classify 里的注释。
_FACE_SLOT2 = (
    "looking", "gaze", "eye contact", "staring", "glaring", "wink", "rolling eyes",
    "expression", "smile", "smirk", "grin", "frown", "pout", "blush", "embarrassed",
    "surprised", "shocked", "angry", "annoyed", "sad", "crying", "tears", "teary",
    "open mouth", "closed mouth", "parted lips", "clenched teeth", "tongue out",
    "drooling", "sweat", "nose blush", "eyebrows", "eyelashes", "makeup", "lipstick",
)

# 第 5 槽位的"光影色调"词尾（§4.1）。用词尾而非子串匹配，避免 `light blue hair` 被误判。
_LIGHT_SLOT5 = (
    "light", "lights", "lighting", "backlighting", "backlight", "shadow", "shadows",
    "tone", "contrast", "highlight", "highlights", "glow", "rays", "day", "night",
    "dark", "darkness", "sunset", "sunrise", "dusk", "dawn", "twilight", "moonlight",
)


def classify(tag: str, td, rules: dict) -> int:
    if tag in (rules.get("slot_overrides") or {}):
        return int(rules["slot_overrides"][tag])
    if tag in (rules.get("rating_tags") or ()):
        return 9                               # 官方段 [quality/meta/year/safety] 的位置（触发词之后）
    if tag in rules["people_tags"]:
        return 1
    if tag in (rules.get("relation_tags") or ()):
        return 1                               # §8.3 关系标签同归槽位 1（须在 framing/sex 之前）
    if tag in rules["framing_tags"]:
        return 6
    if tag in rules["watermark_tags"] or tag in (rules.get("scene_text_tags") or ()):
        return 7
    if tag in rules["descriptor_whitelist"]:
        return 5 if any(k in tag for k in ("light", "tone", "shadow", "contrast", "highlight",
                                           "sunlight", "warm", "cool")) else 6
    if tag in rules["sex_tags"]:
        return 3
    # §4.2 的第 2 槽位含**表情与视线**（"旧规则曾把视线放槽位 3…已更正为归槽位 2"）。
    # 这一条必须排在词典 l1 之前：danbooru 把 `looking at viewer` 归在"构图"组（l1=构图），
    # 照 l1 走会把它送进槽位 6；照旧关键词表走会送进槽位 3。两者都与指南冲突。
    if any(k in tag for k in _FACE_SLOT2):
        return 2
    # §4.1 槽位 5 = 光影色调；词典把 `sunlight` 这类归在"背景"组，照 l1 走会掉进槽位 4。
    # 用**词尾**判定（不能用子串：`light blue hair` 里也有 "light"，那是槽位 2 的发色）。
    if tag.endswith(_LIGHT_SLOT5):
        return 5
    if td is not None:
        l1 = td.l1(lookup_key(tag))
        if l1 in _L1_SLOT:
            return _L1_SLOT[l1]
        cat = (td.record(lookup_key(tag)) or {}).get("category")
        if cat == 4:
            return 1
        if cat == 3:
            # 默认 category_drop 已经把 IP 系列名整类丢掉（§2.3「永不添加」）；这里只兜住
            # 用户手动关掉该规则的情况：模型卡的段序是 [character] [series]，贴着人数标签放。
            return 1
    if tag.endswith((" hair", " eyes")):
        return 2
    if any(k in tag for k in ("pose", "standing", "sitting", "lying", "kneeling", "crouching",
                              "walking", "running", "jumping", "arms", "hands", "legs",
                              "head tilt", "holding", "spread", "on back",
                              "all fours", "leaning", "hugging", "kissing")):
        return 3
    if any(k in tag for k in ("light", "shadow", "tone", "contrast", "backlight", "sunlight")):
        return 5
    if any(k in tag for k in ("background", "indoors", "outdoors", "sky", "room", "floor",
                              "wall", "window", "chair", "bed", "tree", "water", "city")):
        return 4
    return 0


# --------------------------------------------------------------------------
# caption parsing / assembly
# --------------------------------------------------------------------------
def parse_caption(text: str) -> tuple[list[str], str]:
    """Split a caption into (tag-ish segments, natural language tail)."""
    if not text:
        return [], ""
    text = text.replace("\ufeff", "").replace("\r", " ").replace("\n", " ").strip()
    text = re.sub(r"^[\s,]+", "", text)
    # `|||` 是 sd-scripts 的 keep_tokens_separator：左边是锁定标签，右边是自然语言。
    # 先在这里切开，避免 `|||` 被当成标签内容带进下游规则引擎。
    if "|||" in text:
        tags_part, _, tail = text.partition("|||")
        tags = [p.strip() for p in tags_part.split(",") if p.strip()]
        nlp = tail.strip()
        if nlp and not nlp.endswith("."):
            nlp += "."
        return tags, nlp
    parts = [p.strip() for p in text.split(",")]
    tags: list[str] = []
    prose: list[str] = []
    for part in parts:
        if not part:
            continue
        words = part.split()
        looks_like_prose = len(words) >= 6 or (len(words) >= 4 and not re.match(
            r"^[a-z0-9'\- ]+$", part))
        (prose if looks_like_prose else tags).append(part)
    nlp = ". ".join(p.rstrip(".") for p in prose).strip()
    if nlp and not nlp.endswith("."):
        nlp += "."
    return tags, nlp


def canonical_form(tag: str, rules: dict, td) -> str:
    """词典不认识的写法 → 现行形（`unknown_policy=alias-to-canonical` 时启用）。

    查三条：显式 `canonical_map` → 别名表 → 形态变体（连字符↔空格、单复数）。只有**目标
    真的在词典里**才返回，否则返回 ""（宁可报 unknown，也别造一个新幻觉标签）。"""
    for table in (rules.get("canonical_map") or {}, rules.get("aliases") or {}):
        tgt = table.get(tag)
        if isinstance(tgt, (list, tuple)):
            tgt = tgt[0] if tgt else ""
        if tgt and str(tgt) != tag and lookup_key(str(tgt)) in td:
            return str(tgt)
    cands = [tag.replace("-", " "), tag.replace(" ", "-")]
    cands.append(tag[:-1] if tag.endswith("s") else tag + "s")
    for c in cands:
        if c and c != tag and lookup_key(c) in td:
            return c
    return ""


def wash_tags(raw_tags: list[str], rules: dict, td, trigger: str = "",
              report: dict | None = None, drop_extra: set[str] | None = None,
              drop_chars: dict[str, int] | None = None,
              manual_removed: set[str] | None = None,
              explicit_tags: list[str] | None = None) -> list[str]:
    """`manual_removed` = 这张图被人工删掉的标签（调用方从 state 与本轮 removed 并起来）：
    在别名展开和颜色降级后再拦截一次（避免别名/降级绕过手删名单），并继续用于
    **拦掉蕴含规则**（§7.3 的 multicolored hair）。`explicit_tags` 是本轮用户明确
    要求补入的标签，可覆盖手删名单；落盘成功后由调用方清理该标签的黑名单记录。"""
    rep = report if report is not None else {}
    dropped: list[dict] = rep.setdefault("dropped", [])
    unknown: list[str] = rep.setdefault("unknown", [])
    blocked = {normalize_tag(str(t)) for t in (manual_removed or ()) if str(t).strip()}
    seen: set[str] = set()
    out: list[str] = []
    trig_cmp = trigger.strip().lstrip("@").lower() if trigger else ""

    def emit(raw: str, allow_alias: bool = True, explicit: bool = False) -> None:
        """处理单个标签。别名**先于** drop_exact 展开——否则 `topless`→`breasts out`、
        `smiling`→`smile` 这类"换现行形"的规则永远走不到（标签会先被当 banned 丢掉）。"""
        tag = normalize_tag(raw)
        if not tag:
            return
        if allow_alias:
            for extra in rules.get("alias_extra") or []:
                if tag == normalize_tag(extra.get("from", "")):
                    tag = normalize_tag(extra.get("to", ""))
            target = rules["aliases"].get(tag)
            if isinstance(target, (list, tuple)):      # §7.2 `bikini pull` 拆成两个现行标签
                for one in target:
                    emit(one, allow_alias=False, explicit=explicit)
                return
            if target:
                tag = target
        if tag in rules["drop_exact"] or is_negative(tag, rules, td):
            dropped.append({"tag": tag, "why": "banned"})
            return
        if rules.get("drop_rating_tags") and tag in (rules.get("rating_tags") or ()):
            dropped.append({"tag": tag, "why": "rating-tag"})
            return
        # kanzarin C2：过滤 AutoTagger 产出的坏符号（如 `:<=`），白名单表情和词典收录符号不受影响
        if _SYMBOL_RX.fullmatch(tag) and tag not in _SYMBOL_TAGS and (td is None or lookup_key(tag) not in td):
            dropped.append({"tag": tag, "why": "malformed-symbol"})
            return
        tag = downgrade_color(tag, rules)
        if tag in blocked and not explicit:
            dropped.append({"tag": tag, "why": "manual-removed"})
            return
        if td is not None:
            # 水印区标签：图已被去字工具修补过 ⇒ 那片像素没了，再写就是幻觉（§8.1 决策树）
            if drop_extra and tag in drop_extra:
                dropped.append({"tag": tag, "why": "watermark-removed-by-inpaint"})
                return
            if tag not in rules.get("category_keep", ()):
                cat = (td.record(lookup_key(tag)) or {}).get("category")
                if cat in rules.get("category_drop", ()):
                    dropped.append({"tag": tag, "why": _CAT_WHY.get(cat, f"category-{cat}")})
                    return
                if cat == 4 and drop_chars and tag in drop_chars:
                    n = drop_chars[tag]
                    dropped.append({"tag": tag, "why": f"low-freq-character({n}<{rules.get('character_min_images', 0)})"})
                    return
        if td is not None and lookup_key(tag) not in td \
                and tag not in rules["descriptor_whitelist"] \
                and tag not in (rules.get("rating_tags") or ()):
            if trig_cmp and tag.strip().lstrip("@").lower() == trig_cmp:
                return            # 触发词不是标签，别记成"词典里没有"
            if rules.get("unknown_policy") == "alias-to-canonical":
                canon = canonical_form(tag, rules, td)
                if canon:
                    dropped.append({"tag": tag, "why": f"normalized-to({canon})"})
                    emit(canon, allow_alias=False, explicit=explicit)
                    return
            unknown.append(tag)
            if rules.get("unknown_policy") == "drop":
                dropped.append({"tag": tag, "why": "not-a-real-tag"})
                return
        if tag in seen:
            dropped.append({"tag": tag, "why": "duplicate"})
            return
        seen.add(tag)
        out.append(tag)

    for raw in raw_tags:
        emit(raw)
    for raw in explicit_tags or []:
        emit(raw, explicit=True)

    out = fold_pairs(out, rules)
    out, implied_dropped = apply_implication(out, td, rules) if td is not None else (out, [])
    for t in implied_dropped:
        dropped.append({"tag": t, "why": "implied-by-child"})
    out = add_implied(out, rules, blocked)

    seen = set()
    deduped = []
    for t in out:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    out = deduped

    if trigger:
        trig = trigger if trigger.startswith("@") else "@" + trigger
        out = [t for t in out if t.lstrip("@") != trig.lstrip("@")]
        out.insert(0, trig)

    # seven-slot ordering, stable inside a slot
    order: dict[int, list[str]] = {}
    offset = 1 if trigger else 0
    for i, t in enumerate(out):
        if trigger and i == 0:
            continue
        slot = classify(t, td, rules)
        order.setdefault(slot, []).append(t)
    ordered: list[str] = [out[0]] if trigger else []
    # 槽位 0 = classify 认不出来的词（词典无此条、关键词表也没命中）。故意排在**槽位 3 之后、
    # 槽位 4 之前**：它既不是人数/外观也不是背景/镜头，夹在中间最不干扰前三个高权重槽位
    # 的相邻关系；这个顺序是刻意的，不是漏排（改它会动全数据集的 token 序）。
    # 槽位 9 = 评级词（用户拍板保留），排在**触发词之后、槽位 1 之前**——即官方段
    # [quality/meta/year/safety] 的位置，与 §4.3 的段序一致。
    for slot in (9, 1, 2, 3, 0, 4, 5, 6, 7):
        ordered.extend(order.get(slot, []))

    rep["unknown"] = sorted(set(unknown))
    rep["tag_count"] = len([t for t in ordered if not (trigger and t == ordered[0])])
    return ordered


def _prose_key(s: str) -> str:
    return _WS.sub(" ", s.strip().strip(".").lower().replace("_", " ")).strip()


def filter_prose(nlp: str, rules: dict, td, dropped: list[dict] | None = None) -> str:
    """散文尾巴也要过规则闸门。

    为什么必须做：`parse_caption` 把 >=6 词的片段判成散文，而 danbooru 上正是长名字最多
    —— `ender_lilies_quietus_of_the_knights`（copyright）、`someartist_(handle)`（artist）
    都会走散文路径。来源 C 就是上一版 caption 时，被 category_drop 丢掉的 IP 系列名会从
    散文路径原样回来（实测 0004.png 就这么漏出过一个 IP 名 + 多余句号）。
    """
    if not nlp:
        return ""
    gone = {_prose_key(str(d.get("tag") or "")) for d in (dropped or [])}
    keep: list[str] = []
    for part in nlp.rstrip(".").split(". "):
        p = part.strip()
        if not p:
            continue
        key = _prose_key(p)
        single_word = len(key.split()) <= 1
        if key in gone or key in rules["drop_exact"] or (single_word and is_negative(key, rules, td)):
            continue
        if td is not None and key not in rules.get("category_keep", ()):
            rec = td.record(lookup_key(key)) or {}
            if rec.get("category") in rules.get("category_drop", ()):
                continue
        keep.append(p)
    return (". ".join(keep) + ".") if keep else ""


def assemble(tags: list[str], nlp: str, rules: dict) -> str:
    """标签串 + 可选散文尾巴。

    指南 §3.1：实测成品是**纯标签串**，混排自然语言「可选，非默认」；真要写时标签段与散文
    之间用 **`. `**（句点+空格）过渡（不是 `, `），散文 1~3 句且**不得复述标签**。
    """
    line = ", ".join(t for t in tags if t)
    if nlp and rules.get("keep_natural_language", False):
        # 洗标可以重跑，而重跑时"上一版 caption"就是来源 C：多词标签会被 parse_caption 判成
        # 散文，于是同一个东西既当标签又当句子尾巴出现一次。
        have = {_prose_key(t) for t in tags}
        keep = [p.strip() for p in nlp.rstrip(".").split(". ")
                if p.strip() and _prose_key(p) not in have][:3]
        if keep:
            tail = ". ".join(p.rstrip(".") for p in keep).rstrip(".") + "."
            raw_sep = str(rules.get("nl_separator") or ". ")
            sep = raw_sep if raw_sep.startswith(".") else f" {raw_sep.strip()} "
            line = f"{line}{sep}{tail}" if line else tail
    line = re.sub(r"\s+", " ", line).strip()
    line = line.replace(" ,", ",")
    return line


def _tag_part(line: str, rules: dict) -> str:
    """取 caption 的标签段（去掉 `. ` / `|||` 后面的自然语言尾巴）。"""
    if not rules.get("keep_natural_language", False):
        return line
    return re.split(r"\|\|\||\.\s", line, maxsplit=1)[0]


def estimate_token_count(text: str) -> int:
    """保守估算 Qwen3/T5 双通道 token 数（无 tokenizer 时的兜底）。

    CJK 每字按 2 token，英文单词/数字按 1，标点按 1；比按字符数/4 更接近 BPE 的
    最坏情况，足以在 512 红线前发出告警。精确抽检仍建议用本地 tokenizer。
    """
    cjk = len(re.findall(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]", text))
    words = len(re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", text))
    punct = len(re.findall(r"[^\w\s]", text)) - cjk
    return max(0, cjk * 2 + words + punct)


_TOKENIZER_CACHE: dict[str, object | None] = {}


def find_qwen_tokenizer(cfg) -> Path | None:
    """Locate a local Qwen3 tokenizer directory (no network).

    Search order: ``$ANIMASL_QWEN_TOKENIZER`` -> ``<models_dir>/text_encoders``
    (itself or one level below) -> ``<models_dir>``.  Missing tokenizer is not an
    error: callers fall back to :func:`estimate_token_count`.
    """
    explicit = os.environ.get("ANIMASL_QWEN_TOKENIZER")
    roots: list[Path] = []
    if explicit:
        p = Path(explicit)
        roots.append(p.parent if p.is_file() else p)
    try:
        models = Path(cfg.models_dir)
        roots.extend([models / "text_encoders", models])
    except Exception:
        pass
    for root in roots:
        try:
            if root.is_file() and root.name == "tokenizer.json":
                return root.parent
            if not root.is_dir():
                continue
            if (root / "tokenizer.json").is_file():
                return root
            for child in sorted(root.iterdir()):
                if child.is_dir() and (child / "tokenizer.json").is_file():
                    return child
        except OSError:
            continue
    return None


def load_qwen_tokenizer(cfg):
    """Return ``(tokenizer, path)``; ``(None, "")`` when unavailable."""
    path = find_qwen_tokenizer(cfg)
    if path is None:
        return None, ""
    key = str(path)
    if key in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[key], key
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=True)
        _TOKENIZER_CACHE[key] = tokenizer
        return tokenizer, key
    except Exception as exc:
        print(f"[wash] ⚠️ Qwen3 tokenizer 加载失败（{path}）：{type(exc).__name__}: {exc}；"
              "退化为字符/词数估算")
        _TOKENIZER_CACHE[key] = None
        return None, key


def caption_token_counter(cfg):
    """Return ``(counter, source_label, tokenizer_path)``.

    ``counter(text) -> (token_count, source)`` with source ``"tokenizer"`` or
    ``"estimate"``.  Loading happens once per process and is cached.
    """
    tokenizer, path = load_qwen_tokenizer(cfg)
    if tokenizer is not None:
        def _counter(text: str) -> tuple[int, str]:
            encoded = tokenizer(text, add_special_tokens=True)
            return len(encoded.get("input_ids") or []), "tokenizer"

        return _counter, "tokenizer", path

    def _estimate(text: str) -> tuple[int, str]:
        return estimate_token_count(text), "estimate"

    return _estimate, "estimate", path


def _token_budget_limits(rules: dict) -> tuple[int, int]:
    limit = max(1, int(rules.get("max_caption_tokens", 512) or 512))
    try:
        ratio = float(rules.get("token_warn_ratio", 0.9))
    except (TypeError, ValueError):
        ratio = 0.9
    ratio = max(0.0, min(1.0, ratio))
    return limit, min(limit, max(0, int(limit * ratio)))


def token_budget_stats(ds, work_set=None) -> dict:
    """Scan all captions and report the token-budget picture for preflight."""
    rules = load_rules(ds)
    limit, warn_at = _token_budget_limits(rules)
    counter, source, tokenizer = caption_token_counter(ds.cfg)
    files = ds.work_images(work_set) or ds.raw_images()
    rows: list[tuple[int, str]] = []
    for image in files:
        txt = image.with_suffix(".txt")
        if not txt.exists():
            continue
        try:
            text = txt.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        count, _ = counter(text)
        rows.append((count, image.name))
    rows.sort(key=lambda item: item[0], reverse=True)
    return {
        "source": source,
        "tokenizer": tokenizer,
        "count": len(rows),
        "max": rows[0][0] if rows else 0,
        "max_file": rows[0][1] if rows else "",
        "limit": limit,
        "warn_at": warn_at,
        "over": [name for count, name in rows if count > limit],
        "near": [name for count, name in rows if warn_at < count <= limit],
    }


def validate(line: str, rules: dict, tag_count: int, td=None,
             token_counter=None) -> list[str]:
    issues: list[str] = []
    if "\n" in line:
        issues.append("multi-line")
    tag_part = _tag_part(line, rules)
    if tag_part != tag_part.lower():
        issues.append("uppercase")
    if line.startswith(","):
        issues.append("leading-comma")
    if "  " in line:
        issues.append("double-space")
    # Qwen3 BPE 把 `,a` 收成单个 token；逗号后必须有一个空格（NL 尾巴同样适用）。
    if re.search(r",(?![ \t])", line):
        issues.append("comma-space")
    # 非英文/CJK 会触发 T5 的 +unk。♪/♡/☆ 是词典里真实存在的符号标签，豁免。
    bad_non_ascii = sorted({ch for ch in line
                            if ord(ch) > 127 and ch not in "♪♡☆"})
    if bad_non_ascii:
        issues.append("non-ascii(" + "".join(bad_non_ascii[:4]) + ")")
    # 加权语法只属于推理前端；训练 .txt 必须扁平。
    if re.search(r"\(\s*[^()]+?\s*:\s*\d+(?:\.\d+)?\s*\)", line) or \
            re.search(r"\(\([^()]+\)\)", line):
        issues.append("weight-syntax")
    if "\\(" in line or "\\)" in line:
        issues.append("escaped-parenthesis")
    # 剥掉首位 `@trigger` 再查下划线，避免 `@mignon_doujin` 这类合法下划线触发词误报 underscore-form
    body_for_us = re.sub(r"^@\S+(?:\s*,\s*|$)", "", tag_part)
    underscore_parts = [
        part for part in body_for_us.split(",")
        if normalize_tag(part.strip()) not in _SYMBOL_TAGS
    ]
    if re.search(r"\w_\w", ", ".join(underscore_parts).replace("score_", "")):
        issues.append("underscore-form")
    if tag_count < int(rules.get("min_tags", 20)):
        issues.append(f"too-few-tags({tag_count})")
    if tag_count > int(rules.get("max_tags", 45)):
        issues.append(f"too-many-tags({tag_count})")
    limit, warn_at = _token_budget_limits(rules)
    if token_counter is not None:
        estimate, token_source = token_counter(line)
    else:
        estimate, token_source = estimate_token_count(line), "estimate"
    if estimate > limit:
        name = "token-overflow" if token_source == "tokenizer" else "token-budget"
        issues.append(f"{name}({estimate}>{limit})")
    elif estimate > warn_at:
        name = "token-near" if token_source == "tokenizer" else "token-budget-near"
        issues.append(f"{name}({estimate}/{limit})")
    for part in (t.strip() for t in tag_part.split(",")):
        if part and is_negative(part, rules, td):
            issues.append(f"banned-tag({part})")
            break
    # 语义冲突族（发色/瞳色/长度/胸围/下着/人数）——只报不裁，让人或视觉子代理定夺
    issues.extend(conflict_issues([normalize_tag(p) for p in tag_part.split(",") if p.strip()], rules))
    return issues


# --------------------------------------------------------------------------
# issue 分级（verify 用）
# --------------------------------------------------------------------------
# 为什么要分级（用户实测）：283 张里 verify 报「116 张违反硬约束」，其中 312 条
# conflict-hair-color + 62 条 conflict-underwear **全是误报**（多角色/双色发/下着拆族的
# 三个豁免之外，还有"两个角色各一种发色"这类正常数据）。冲突本来只该是**提示**，
# 混进硬约束的计数里就把闸门淹了——人只看到"116 张不合格"，真实该修的那几张反而被埋掉。
#
# 所以 error **只认白名单**：形态/内容可机械判定、指南 §3/§9 要求"必须为 0"的那些。
# 其余（冲突族、以后新加的提示）一律 warn：宁可漏报成提示，也别把误报算成硬约束。
_ERROR_ISSUES = (
    "multi-line", "uppercase", "leading-comma", "double-space", "underscore-form",
    "comma-space", "non-ascii", "weight-syntax", "escaped-parenthesis",
    "token-budget", "token-overflow",
    "too-few-tags", "too-many-tags", "banned-tag",
    "bom", "trailing-newline", "trailing-punctuation", "banned-residue",
    "missing-caption", "trigger-not-first", "trigger-twice", "trigger-has-space",
    "watermark-residue",
)


def issue_severity(issue: str) -> str:
    """verify 的单条 issue → `"error"`（违反硬约束）/ `"warn"`（提示）/ `"ok"`。

    带参数的写法（`too-few-tags(18)`、`banned-residue(…)`）按前缀认。
    """
    text = str(issue or "").strip()
    if not text:
        return "ok"
    for name in _ERROR_ISSUES:
        if text == name or text.startswith(name + "("):
            return "error"
    return "warn"


def _kind_counts(rows: list[dict], key: str) -> dict[str, int]:
    """把 verify 的行按 issue **前缀**汇总（`banned-tag(watermark)` → `banned-tag`）。

    只用于打印"错在哪一类"，不改判定；key 是行里的 `"errors"` 或 `"warns"` 列。
    """
    out: dict[str, int] = {}
    for r in rows:
        for issue in str(r.get(key) or "").split("|"):
            issue = issue.strip()
            if not issue:
                continue
            name = issue.split("(")[0]
            out[name] = out.get(name, 0) + 1
    return out


# 人数一致性（§9「人数一致性冲突 0」）：`solo` 与多人数/`solo focus` 互斥
_SOLO = "solo"
_MULTI_COUNT = ("2girls", "3girls", "4girls", "5girls", "6+girls", "multiple girls",
                "1boy", "2boys", "3boys", "multiple boys", "solo focus")
# 画面里有 ≥2 个人：发色/瞳色/发长/胸围这些"每人一个"的族不做互斥检查
# （不用单独的常量，人数统一由 _people_count 从标签估算）

# 冲突族：同一族里出现 ≥2 个不同取值 = 冲突。旧实现只查人数（复盘痛点 2：146 张里
# 发色/瞳色冲突 32+38 张、`no panties` vs `panties` 5 张都是靠人肉看出来的）。
# 注意 **`1girl` 与 `1boy` 不是冲突**（同人图常态），所以没有 gender 组。
#
# 三个豁免是真实的误报来源（fanzzz 复盘 §4.3：verify 报 11 张冲突，**11 张全是误报**）：
#   ① 多角色图（`2girls` 等）里两个角色各一种发色/瞳色 —— 不是冲突；
#   ② caption 带 `multicolored hair` / `two-tone hair` / `gradient hair` 这类标记时，
#      同一人本来就双色 —— hair-color 族不互斥；
#   ③ `no panties` 与 `no bra` 是两件独立的衣物，不该同族。
# 豁免只关掉**提示**，不改变 wash 的任何裁剪行为（冲突本来也只报不裁）。
MULTICOLOR_MARKERS = ("multicolored hair", "two-tone hair", "gradient hair",
                      "colored inner hair", "streaked hair", "multicolored eyes",
                      "gradient eyes", "heterochromia", "two-tone eyes")
# 族 -> 需要几"个人"才豁免；None 表示不看人数
_PEOPLE_SENSITIVE = {"hair-color", "eye-color", "hair-length", "breast-size"}

CONFLICT_GROUPS: dict[str, tuple[str, ...]] = {
    "hair-color": ("black hair", "brown hair", "blonde hair", "red hair", "pink hair",
                   "purple hair", "blue hair", "green hair", "orange hair", "white hair",
                   "grey hair", "silver hair", "aqua hair", "yellow hair",
                   "light blue hair", "dark blue hair"),
    "eye-color": ("black eyes", "brown eyes", "red eyes", "pink eyes", "purple eyes",
                  "blue eyes", "green eyes", "orange eyes", "white eyes", "grey eyes",
                  "silver eyes", "aqua eyes", "yellow eyes",
                  "light blue eyes", "dark blue eyes"),
    "hair-length": ("short hair", "medium hair", "long hair", "very long hair",
                    "absurdly long hair", "floor-length hair"),
    "breast-size": ("flat chest", "small breasts", "medium breasts", "large breasts",
                    "huge breasts", "gigantic breasts"),
    # 衣物是"一件一件"的：`panties`/`no panties` 互斥，`bra`/`no bra` 互斥，
    # 但这四者彼此之间**不是**冲突（穿了内裤却没穿胸罩很常见）。
    "underwear-bottom": ("panties", "no panties"),
    "underwear-top": ("bra", "no bra"),
    "underwear-full": ("underwear", "no underwear"),
    # count 只查 solo 与多数人/`solo focus` 的互斥（`1girl`+`1boy` 是常态，不算冲突）
    "count": (_SOLO,) + _MULTI_COUNT,
}


def _people_count(have: set[str]) -> int:
    """从人数标签估画面里有几个人（估不出来返回 0，不豁免）。"""
    n = 0
    for tag in have:
        m = re.fullmatch(r"(\d)\+?(girls|boys|others)", tag)
        if m:
            n += int(m.group(1))
        elif tag.startswith("multiple "):
            n += 2
        elif tag in ("1girl", "1boy", "1other"):
            n += 1
        elif tag == "solo focus":
            n += 1
    return n


def conflict_issues(names: list[str], rules: dict | None = None) -> list[str]:
    """一份 caption 里的语义冲突。人数沿用历史文案 `count-conflict(solo vs X)`。

    返回的是**提示**而不是错误：wash 只是把它记进报告的 issues 列，让 agent/人去看图定夺
    （指南 §8.3：视觉回报才是权威）。要自动裁决就配 `prefer`（见 cmd_wash）。"""
    groups = dict(CONFLICT_GROUPS)
    for g, vals in ((rules or {}).get("conflict_groups") or {}).items():
        groups[str(g)] = tuple(str(v) for v in vals)
    have = set(names)
    people = _people_count(have)
    multicolor = any(t in have for t in MULTICOLOR_MARKERS)
    out: list[str] = []
    for group, values in groups.items():
        hit = [v for v in values if v in have]
        if group == "count":
            if _SOLO in have:
                clash = [t for t in _MULTI_COUNT if t in have]
                if clash:
                    out.append("count-conflict(solo vs " + ", ".join(clash) + ")")
            continue
        if len(hit) < 2:
            continue
        # ① 多角色：每人可以有自己的发色/瞳色/发长
        if group in _PEOPLE_SENSITIVE and people >= 2:
            continue
        # ② 双色设计标记：hair-color / eye-color 本来就不该互斥
        if multicolor and group in ("hair-color", "eye-color"):
            continue
        out.append(f"conflict-{group}(" + " vs ".join(hit[:3]) + ")")
    return out


def conflict_family(issue: str) -> str:
    """`conflict-hair-color(a vs b)` → `hair-color`；`count-conflict(…)` → `count`。"""
    text = str(issue or "").strip()
    if not text:
        return ""
    if text.startswith("count-conflict"):
        return "count"
    m = re.match(r"^conflict-([a-z0-9-]+)\(", text)
    return m.group(1) if m else ""


def conflict_counts(ds, work_set=None, trigger: str = "") -> dict[str, int]:
    """按**冲突族**统计「有几张图存在该族冲突」（族名 → 张数），给 status / conflicts 用。

    检测完全复用 `conflict_issues`（三个豁免都在里面，别在这里重新发明一套）：一张图
    在同一族里报了冲突就记 1，所以数值是**图片数**而不是"冲突条数"。触发词不是标签，
    统计前先剔掉（它会以 `@xxx` 的形式混在 caption 里）。
    """
    rules = load_rules(ds)
    trigger = resolve_trigger(ds, trigger)
    trig_cmp = trigger.strip().lstrip("@").lower() if trigger else ""
    files = ds.work_images(work_set) or ds.raw_images()
    counts: dict[str, int] = {}
    for f in files:
        txt = f.with_suffix(".txt")
        if not txt.exists():
            continue
        names: list[str] = []
        for tag in parse_caption(txt.read_text(encoding="utf-8", errors="replace"))[0]:
            tag = normalize_tag(tag)
            if not tag:
                continue
            if trig_cmp and tag.strip().lstrip("@").lower() == trig_cmp:
                continue
            names.append(tag)
        for fam in {conflict_family(i) for i in conflict_issues(names, rules)}:
            if fam:
                counts[fam] = counts.get(fam, 0) + 1
    return counts


def _provenance_prefer(tags: list[str], prov: dict[str, str], prefer: str,
                       dropped: list[dict]) -> list[str]:
    """`prefer=A|C`：并集里同一冲突族出现多个取值时，只留 prefer 侧那些标签。

    来源不明的标签（既不在 A 也不在 C 里，例如别名展开出来的）**不参与裁决**，保留。"""
    if prefer not in ("A", "C"):
        return tags
    other = "C" if prefer == "A" else "A"
    out = list(tags)
    for group, values in CONFLICT_GROUPS.items():
        hit = [t for t in out if t in values]
        if len(hit) < 2:
            continue
        keep = [t for t in hit if prov.get(t) != other]
        if not keep or len(keep) == len(hit):
            continue                 # 一侧全无来源标记时别乱裁
        for t in hit:
            if t not in keep:
                out.remove(t)
                dropped.append({"tag": t, "why": f"conflict-lost-to-prefer-{prefer}({group})"})
    return out


def audit_caption(text: str, rules: dict, td=None, patched: bool = False) -> list[str]:
    """§9 离线闸门的**残留检查**：这张 caption 里是否还有"规则本该丢掉"的东西。

    与 `validate` 的分工：`validate` 查形态（单行/大小写/分隔符/标签数），这里查内容——
    规则引擎跑一遍，凡是会被丢的标签就是残留。用途是给"人工编辑过"或"别的打标工具写的"
    caption 兜底：`wash` 跑完再手改，画师/IP/质量词就可能悄悄回来（指南 §9 明确要求
    「BANNED 令牌零残留」「否定式 token 零残留」「质量词 0、文字族 0」）。"""
    issues: list[str] = []
    raw = text
    if raw.startswith("\ufeff"):
        issues.append("bom")
    if raw.endswith("\n") or raw.endswith("\r"):
        issues.append("trailing-newline")
    body = raw.strip()
    tags, nlp = parse_caption(body)
    # Tags + NL 混合模式（keep_natural_language=true）允许句尾句号；纯标签串仍然禁止。
    nl_tail_ok = bool(nlp) and bool(rules.get("keep_natural_language", False))
    if body.endswith((".", "!", "?", ";", ":")) and not nl_tail_ok:
        issues.append("trailing-punctuation")
    names = [normalize_tag(t) for t in tags]
    hard = {"drop_exact", "aliases", "category_drop"}
    residue: list[str] = []
    for t in names:
        if t.startswith("@"):
            continue
        if t in (rules.get("scene_text_tags") or ()):
            continue                       # 画面文字元素（speech bubble / sound effects）永不当水印残留
        if t in rules.get("watermark_tags", ()) and not patched:
            continue                       # 未修补的图，水印区标签是**要求写**的（§8.1）
        if rules.get("drop_rating_tags") and t in (rules.get("rating_tags") or ()):
            residue.append(f"{t}(rating-tag)")
            continue
        if t in rules.get("drop_exact", ()):
            residue.append(t)
            continue
        al = rules.get("aliases", {}).get(t)
        if al is not None and al != t:     # 自映射别名不算残留（曾经表里混进过一条）
            residue.append(f"{t}->" + "+".join(al) if isinstance(al, list) else f"{t}->{al}")
            continue
        if t in rules.get("category_keep", ()) or t in rules.get("descriptor_whitelist", ()):
            continue
        if td is not None:
            cat = (td.record(lookup_key(t)) or {}).get("category")
            if cat in rules.get("category_drop", ()):
                residue.append(f"{t}({_CAT_WHY.get(cat, f'category-{cat}')})")
                continue
        if is_negative(t, rules, td):
            residue.append(f"{t}(negation)")
    if residue:
        issues.append("banned-residue(" + "|".join(residue[:4]) +
                      (f"|+{len(residue) - 4}" if len(residue) > 4 else "") + ")")
    issues.extend(conflict_issues(names, rules))
    return issues


# --------------------------------------------------------------------------
# stage entry points
# --------------------------------------------------------------------------
def _source_tags(ds, name: str, rmap: dict, meta: dict) -> tuple[list[str], str, str]:
    """Return (tags from source A, existing caption text from source C, origin label).

    来源 A 有两条路，优先走**列表**那条：`raw_posts.jsonl` 的 `tags` 是 list，标签边界无歧义；
    `rename_map.csv` 只能存字符串（下划线形，见 `curate.cmd_rename`），万一遇到空格形的老 CSV，
    `.split()` 会把多词标签切成两个词。CSV 用 `old_name` 回查 raw_posts（重排后文件名已变）。
    """
    row = rmap.get(name) or {}
    old_name = str(row.get("old_name") or name)
    tags_a: list[str] = [str(t) for t in (meta.get(old_name, {}).get("tags") or [])]
    if not tags_a:
        tags_a = (row.get("tags_full") or "").split()
    caption_file = None
    stem = Path(name).stem
    # 侧车 txt 跟图同目录：图桶（images/ 或 clean/ 一类）优先，再 00_raw。
    # 旧实现只找 images_dir/raw_dir 两个固定位置 ⇒ 桶布局下读不到现有 caption，
    # 来源 C 整个丢失（复盘痛点 4：142 条成品 caption 工具全看不见）。
    for base in [d for _, d in ds.bucket_dirs()] + [ds.raw_dir]:
        cand = base / (stem + ".txt")
        if cand.exists():
            caption_file = cand
            break
    text_c = caption_file.read_text(encoding="utf-8", errors="replace") if caption_file else ""
    origin = "A+booru" if tags_a else "A=none"
    return tags_a, text_c, origin


def _patched_images(ds, rmap: dict) -> set[str]:
    """返回「大段文字/水印已被去字工具修补掉」的图片名（当前文件名）。

    指南 §8.1 决策树第一支：**能在图像层去掉就去掉** —— 那片像素已经没了，caption 里再写
    `watermark`/`signature`/`logo` 就是幻觉（§11.2 检查清单「每个标签都在画面里真实存在」）。
    `text` 阶段跑在 `rename` 之前，所以报告里是原文件名，要经 rename_map 映射回当前名。
    """
    out: set[str] = set()
    path = ds.pipe_dir / "text_report.csv"
    if not path.exists():
        return out
    old2new = {str(r.get("old_name") or ""): str(r.get("new_name") or "") for r in rmap.values()}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            # 以实际写盘结果为准：decision=patch 只说明“计划修补”，若修补失败
            # patched=0，像素还在，标签不能丢。老报告没有 patched 列时同样不算。
            if str(r.get("patched") or "").strip().lower() not in ("1", "true", "yes"):
                continue
            old = str(r.get("file") or "").strip()
            if old:
                out.add(old)                      # 没跑过 rename 的数据集直接按名字对
                if old2new.get(old):
                    out.add(old2new[old])
    return out


def cmd_wash(ds, apply: bool = False, trigger: str = "", rules_over: dict | None = None,
             include_images: bool = True, refresh_source: bool = False, work_set=None,
             refresh_booru: bool = False, drop_marks: bool = False, prefer: str = "",
             keep_snapshots: int | None = None) -> dict:
    rules = load_rules(ds, rules_over)
    if drop_marks:
        # 整族丢外部标识（§8.1）：给 clean/ 这种已经在 PS 里去过签名的桶用
        rules["drop_exact"] = sorted(set(rules["drop_exact"])
                                     | {normalize_tag(t) for t in rules.get("mark_tags", ())})
    prefer = str(prefer or rules.get("prefer") or "").strip().upper()
    if prefer not in ("", "A", "C"):
        raise SystemExit(f"[wash] prefer 只接受 A 或 C（给出的是 {prefer!r}）")
    rules["prefer"] = prefer
    trigger = resolve_trigger(ds, trigger)
    if not trigger:
        print("[wash] ! 未指定触发词（--trigger 或 manifest.trigger），将不插入触发词")
    td = dicts.load(ds.cfg)
    st = state.load(ds)
    print(f"[wash] 词典 {td.size()} 个标签；触发词 {trigger or '(无)'}")
    _kind = rules.get("kind") or "style"
    _cats = "".join(f" {c}={_CAT_WHY.get(c, c)}" for c in rules.get("category_drop", ()))
    print(f"[wash] 目标类型 {_kind}；整类丢弃的词典 category：{_cats or ' （无）'}")
    if _kind == "character":
        print("[wash] 角色 LoRA：角色名 tag 由触发词承载 -> 整类剔除（指南 §5.2 / §8.2）")
    if drop_marks:
        print("[wash] --drop-marks：外部标识整族当 banned 丢"
              f"（{len(rules.get('mark_tags', ()))} 条，§8.1 只适用于已经去过签名的图）")
    if prefer:
        print(f"[wash] prefer={prefer}：并集里同一冲突族出现多个取值时，只留 {prefer} 侧"
              f"（来源不明的标签不参与裁决）")
    buckets = ds.bucket_dirs(work_set)
    files = ds.work_images(work_set) if include_images else ds.raw_images()
    if not files:
        raise SystemExit("[wash] 没有图片（图桶：" + (", ".join(f"{l}({d})" for l, d in buckets)
                                                       or "无") + "）")
    if include_images and buckets:
        print("[wash] 图桶：" + "、".join(
            f"{lbl} {sum(1 for f in files if f.parent == d)} 张" for lbl, d in buckets))
    rmap = curate.load_rename_map(ds)
    meta = curate.load_meta(ds)

    # ---- pass 1：来源标签只读一次，顺带统计角色频次（§8.2）与水印修补状态（§8.1）
    sources: dict[str, tuple[list[str], str, str]] = {}
    char_count: dict[str, int] = {}
    char_min = int(rules.get("character_min_images") or 0)
    for f in files:
        tags_a, text_c, origin = _source_tags(ds, f.name, rmap, meta)
        sources[f.name] = (tags_a, text_c, origin)
        if char_min:
            tags_c, _ = parse_caption(text_c)
            for t in list(tags_a) + list(tags_c):
                t = normalize_tag(t)
                if (td.record(lookup_key(t)) or {}).get("category") == 4:
                    char_count[t] = char_count.get(t, 0) + 1
    drop_chars = {t: n for t, n in char_count.items() if n < char_min}
    if char_min:
        print(f"[wash] 角色阈值 §8.2：本数据集出现 <{char_min} 次的角色剔除"
              f"（{len(drop_chars)}/{len(char_count)} 个角色）")
        if drop_chars:
            print("  " + "; ".join(f"{t}×{n}" for t, n in
                                   sorted(drop_chars.items(), key=lambda kv: (kv[1], kv[0]))[:8]))
    else:
        print("[wash] 角色名**不做频率限制**（character_min_images=0）：出现几次都保留"
              "（指南 §8.2 建议 ≥4，本预设按用户拍板取消；要恢复就把它设回 4）")
    patched = _patched_images(ds, rmap)
    if patched:
        print(f"[wash] 去字工具修补过 {len(patched)} 张 -> 这些图不再写 watermark/signature/logo"
              f"（§8.1：能在图像层去掉就去掉，比标出来更好）")
    wm_drop = set(rules["watermark_tags"]) if patched else None

    # 写盘前先给现有 caption 拍一张快照（默认只留上一版），写盘后跟上一版比 diff ——
    # 复盘痛点 11/12：wash 就地覆盖、没有任何"本次 vs 上次"的记录。
    # 快照已经是默认最小：内容与上一版逐字节相同就不再留副本（反复洗同一批不会堆文件）。
    prev_snap = state.latest_snapshot(ds) if apply else None
    if apply:
        snap = state.snapshot_captions(ds, work_set=work_set, label="wash", keep=keep_snapshots)
        if snap:
            print(f"[wash] 上一版 caption 已快照到 {snap.relative_to(ds.root)}"
                  f"（保留 {state.hygiene(ds, 'caption_snapshots', state.SNAPSHOT_KEEP)} 代，"
                  f"改 hygiene.caption_snapshots 可调）")
        else:
            print("[wash] caption 与上一版快照一致，未新增快照（省一份副本）")

    rows: list[dict] = []
    review: list[dict] = []
    no_source = 0
    prose_dropped = 0
    origin_counts: dict[str, int] = {}
    emptied: list[str] = []            # caption 洗完只剩触发词的张数（来源标签全被规则丢光）
    emptied_why: dict[str, int] = {}
    resurrect_guard = 0                # 有多少张用了「人工删除名单」保护
    protect_n = 0                      # 无触发词保护切片张数
    for f in files:
        bucket_label = ds.bucket_of(f)
        protected = is_protect_bucket(bucket_label, rules)
        if protected:
            protect_n += 1
        file_trigger = "" if protected else trigger
        tags_a, text_c, origin = sources[f.name]
        origin_counts[origin] = origin_counts.get(origin, 0) + 1
        had_source = bool(tags_a) or bool(text_c.strip())
        if not had_source:
            no_source += 1
        tags_c, nlp_c = parse_caption(text_c)

        # 重跑 wash 不再复活人工删掉的标签：上一轮 wash 记下了「哪些图源标签真的写进了
        # caption」（state.merged_tags），现在 caption 里没有的那几个就是人删的 —— 既包括
        # fix-caption --remove / apply-review 显式记的，也包括直接改 txt 的。
        # 三级逃生口：--refresh-booru（只按图源标签重来，**仍尊重人工删除名单**）
        # → --refresh-source（彻底重洗，连人删的也复活）。
        removed: set[str] = set()
        prev = st.get(f.name)
        if refresh_source:
            pass
        elif refresh_booru:
            removed |= {normalize_tag(t) for t in st.manual_removed(f.name)}
        else:
            if prev.get("merged_tags") and text_c.strip():
                now = {normalize_tag(t) for t in tags_c}
                removed |= {t for t in prev["merged_tags"] if t not in now}
            removed |= {normalize_tag(t) for t in st.manual_removed(f.name)}
        if removed:
            before = len(tags_a)
            tags_a = [t for t in tags_a if normalize_tag(t) not in removed]
            if len(tags_a) != before:
                resurrect_guard += 1

        rep: dict = {}
        # manual_removed=removed：蕴含规则（§7.3 双发色 → multicolored hair）不该把
        # 这个人删掉的标签再补回来 —— 否则 --remove 之后再洗一次就"复活"。
        merged = wash_tags(list(tags_a) + list(tags_c), rules, td, file_trigger, rep,
                           drop_extra=wm_drop if f.name in patched else None,
                           drop_chars=drop_chars, manual_removed=removed)
        if prefer:
            # 归属：这个标签是图源带的（A）还是既有 caption 带的（C）？两边都有 = 无冲突
            set_a = {normalize_tag(t) for t in tags_a}
            set_c = {normalize_tag(t) for t in tags_c}
            prov = {t: ("AC" if t in set_a and t in set_c else
                        "A" if t in set_a else "C" if t in set_c else "")
                    for t in merged}
            merged = _provenance_prefer(merged, prov, prefer, rep.setdefault("dropped", []))
        nlp_c = filter_prose(nlp_c, rules, td, rep.get("dropped"))
        if nlp_c and not rules.get("keep_natural_language", False):
            prose_dropped += 1
        line = assemble(merged, nlp_c, rules)
        issues = validate(line, rules, rep.get("tag_count", 0), td)
        if not [t for t in merged if not t.startswith("@")] and had_source:
            emptied.append(f.name)      # 只算"本来有标签、被规则丢光"的；本来就没标签的走上面那条报警
            for d in rep.get("dropped", []):
                k = str(d.get("why"))
                emptied_why[k] = emptied_why.get(k, 0) + 1

        out_path = f.with_suffix(".txt")
        if apply:
            out_path.write_text(line, encoding="utf-8", newline="\n")
            # 记事实（只追加）：成品 caption、并进来的图源标签、标签数
            written = {normalize_tag(t) for t in merged}
            st.record(
                f.name, caption=line, caption_source="wash", tag_count=rep.get("tag_count", 0),
                merged_tags=sorted({normalize_tag(t) for t in tags_a if normalize_tag(t) in written}),
                origin=origin, patched=bool(f.name in patched),
                history={"what": "wash", "tags": rep.get("tag_count", 0)},
            )
            if refresh_source:
                st.clear_manual_removed(f.name)

        rows.append({
            "file": f.name, "bucket": ds.bucket_of(f), "origin": origin,
            "tags_in": len(tags_a) + len(tags_c),
            "tags_out": rep.get("tag_count", 0), "dropped": len(rep.get("dropped", [])),
            "drop_why": "|".join(sorted({str(d.get("why")) for d in rep.get("dropped", [])}))[:160],
            "patched": "yes" if f.name in patched else "",
            "unknown": "|".join(rep.get("unknown", [])[:8]),
            "issues": "|".join(issues), "caption": line[:600],
        })
        need = _review_fields(merged, rules)
        if need:
            review.append({"file": f.name, "thumb": str(ds.thumbs_dir / (f.stem + ".jpg")),
                           "missing": ",".join(need), "caption": line[:400]})

    curate.write_csv(ds.pipe_dir / "wash_report.csv", rows)
    curate.write_csv(ds.pipe_dir / "review_todo.csv", review)
    diff_rows: list[dict] = []
    if apply:
        if include_images:
            state.sync_images(ds, st, work_set=work_set)
        st.save()
        # 这里**不**传 before：上一次的快照才是"上一次"的事实。快照被保留代数清掉时
        # 老文本读不到，就按"新出现"记 —— pipeline-offline 的差异表断言依赖这个行为。
        diff_rows = state.caption_diff(ds, prev_snap, work_set=work_set)
        if diff_rows:
            curate.write_csv(ds.pipe_dir / "wash_diff.csv", diff_rows)
    bad = [r for r in rows if r["issues"]]
    print(f"[wash] {len(rows)} 张 -> captions {'已写入' if apply else '未写入(加 --apply)'}"
          f"；有问题 {len(bad)} 张；待看图补全 {len(review)} 张")
    total = len(rows)
    print("[wash] 标签来源：" + ("、".join(f"{k} {v}" for k, v in sorted(origin_counts.items()))
                                 or "（无）"))
    none_n = origin_counts.get("A=none", 0)
    # 沉默降级是真实使用里最伤的一条（小叶子miv 复盘：「插件原生 wash 在无源场景
    # 几乎什么都没做却照样报 ok」）。所以这里**不看 include_images**：处理 00_raw
    # 也一样要喊出来。判据从「≥50%」放宽到「有任何一张」——一张没源也是信息。
    if total and none_n and not rules.get("ignore_a_none_warning"):
        pct = none_n / total
        src_kinds = {str(r.get("source") or "").lower() for r in meta.values() if r.get("source")}
        non_booru_only = bool(src_kinds) and src_kinds <= {"pawchive", "import"}
        lead = "注" if non_booru_only else ("!" if pct >= 0.5 else "注")
        print(f"[wash] {lead} {none_n}/{total} 张没有图源标签（A=none）——这些图的 wash 只做了"
              f"「格式化 + 压父标签」，规则里那些『丢画师/IP/质量词』的分支没东西可丢。")
        if pct >= 0.5:
            if non_booru_only:
                print("        当前数据来源为 pawchive/本地导入，天然无 booru 标签（enrich 命中率通常仅 0~8%）："
                      "建议直接走原生 autotag（如 PixAI Tagger v1.0）或视觉复核，不必反复重跑 enrich；"
                      "如不想每轮提示可在 wash_rules.json 设 ignore_a_none_warning=true。")
            else:
                print("        补 A 源两条路：① `enrich`（按文件 md5 反查 danbooru 原帖；"
                      "文件名是 `<pixiv_id>_p<页>` 时还会用 pixiv_id 兜一次）"
                      "\n                      ② `fetch --source danbooru --tags <画师名>` 抓该画师帖再 import"
                      "（标签靠 md5 匹配回来）。两条都建议在 `text` 之前做。")
    if diff_rows:
        print("[wash] 与上一版的差异：" + state.diff_line(ds, diff_rows, prev_snap)
              + "（详见 _pipeline/wash_diff.csv）")
    elif apply:
        print("[wash] 与上一版没有差异（caption 逐张一致）")
    if refresh_source:
        print("[wash] --refresh-source：按图源标签整体重洗（连人工删除名单都不看）")
    elif refresh_booru:
        print("[wash] --refresh-booru：按图源标签重来，但人工删掉的标签仍然不加回来")
    elif resurrect_guard:
        print(f"[wash] {resurrect_guard} 张里有「人工删掉的图源标签」，本轮**没有**把它们加回来"
              f"（记在 _pipeline/per_image.json；要按图源重来一遍加 --refresh-source）")
    if bad[:5]:
        print("  例：" + "; ".join(f"{r['file']}:{r['issues']}" for r in bad[:5]))
    if prose_dropped:
        print(f"[wash] {prose_dropped}/{len(rows)} 张 caption 里有散文尾巴，按 §3.1（实测成品是纯标签串）"
              f"未写入；要保留就在 cfg.wash 或 _pipeline/wash_rules.json 里设 keep_natural_language=true")
    if protect_n:
        print(f"[wash] 保护切片 {protect_n} 张：按约定**不插触发词**"
              f"（桶名 {'/'.join(sorted(protect_bucket_names(rules)))}；"
              f"训练时用 num_repeats=1，makecfg 会自动处理）")
    if no_source:
        print(f"[wash] ! {no_source}/{len(rows)} 张既没有来源标签也没有既有 caption，成品只剩触发词。"
              f"\n        来源标签读的是 _pipeline/raw_posts.jsonl（fetch 写入）经 rename_map.csv 映射，"
              f"先确认这两个文件非空；本地图请用 .txt sidecar 或 anima_stage autotag 打标后再洗。")
    if emptied:
        why_top = "、".join(f"{w}×{n}" for w, n in sorted(emptied_why.items(),
                                                          key=lambda kv: -kv[1])[:3])
        why_clause = f"（主要原因：{why_top}）" if why_top else "（标签本来就只有画师/系列名几个）"
        print(f"[wash] ! {len(emptied)}/{len(rows)} 张 caption 洗完只剩下触发词：来源标签**有**数据，"
              f"但被规则整类丢掉了{why_clause}。"
              f"\n        这就是「画师标签由触发词承载 / IP 系列名永不添加」的必然后果——"
              f"单画师图源（yande.re 一类）的 booru 标签往往只有画师+角色几个，洗完就空了。"
              f"\n        这批图必须补内容：跑 autotag 阶段自动打标，或按 review-list 走看图补全，"
              f"再重跑 wash（wash 幂等，可反复跑）。")
    if apply and include_images:
        print("[wash] caption 健康度：")
        for line_ in state.health_lines(ds, trigger=trigger,
                                       min_tags=int(rules.get("min_tags") or 20),
                                       max_tags=int(rules.get("max_tags") or 45),
                                       work_set=work_set,
                                       protect_buckets=sorted(protect_bucket_names(rules))):
            print(line_)
    return {"count": len(rows), "issues": len(bad), "review": len(review),
            "no_source": no_source, "prose_dropped": prose_dropped,
            "empty_captions": len(emptied), "resurrect_guard": resurrect_guard,
            "origins": origin_counts, "a_none": none_n, "diff": len(diff_rows),
            "prefer": prefer, "state": str(st.path) if apply else ""}


def _review_fields(tags: list[str], rules: dict) -> list[str]:
    """Fields the guide says a vision pass must fill (§4.4)."""
    need: list[str] = []
    if not (set(tags) & set(rules["people_tags"])):
        need.append("people")
    if not (set(tags) & set(rules["framing_tags"])):
        need.append("composition")
    if (set(tags) & set(rules["act_tags"])) and not (set(tags) & set(rules["position_known_tags"])):
        need.append("position")
    return need


def cmd_review_list(ds) -> dict:
    path = ds.pipe_dir / "review_todo.csv"
    if not path.exists():
        # 这是「还没到这一步」而不是失败：wash 没跑过（或没有需要看图的条目）时
        # 不该让 agent 以为流水线炸了，给 0 条 + 下一步指引即可。
        print("[review] 还没有 review_todo.csv —— 先跑 wash 阶段（wash 会按规则列出需要看图的条目）")
        return {"count": 0, "note": "review_todo.csv 不存在，先跑 wash"} 
    rows = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
    print(f"[review] {len(rows)} 张需要看图补全；缩略图在 {ds.thumbs_dir}")
    for r in rows[:20]:
        print(f"  {r['file']:<16} 缺: {r['missing']}")
    return {"count": len(rows)}


def cmd_apply_review(ds, payload: str | Path, apply: bool = True, trigger: str = "") -> dict:
    """Merge vision-subagent answers back through the same rule engine."""
    rules = load_rules(ds)
    # 触发词从 manifest 取（早先读 rules["trigger"]，而 load_rules 从不设这个键 ⇒
    # 补标之后 caption 首位的触发词被整条洗掉，真实使用时踩到过）
    trigger = resolve_trigger(ds, trigger)
    if not trigger:
        print("[review] ! 数据集没有触发词（manifest.trigger 为空），成品不会带 @触发词")
    td = dicts.load(ds.cfg)
    st = state.load(ds)
    data = None
    src = Path(payload)
    if src.exists():
        data = json.loads(src.read_text(encoding="utf-8"))
    elif src.suffix.lower() == ".json" or any(sep in str(payload) for sep in ("/", "\\")):
        raise SystemExit(f"[review] 找不到补标文件：{payload}（写好后用 --payload 指过来）")
    if data is None:
        try:
            data = json.loads(str(payload))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"[review] --payload 既不是存在的文件、也不是合法 JSON：{exc}")
    if isinstance(data, dict):
        data = data.get("images") or data.get("results") or []
    updated = 0
    before: dict[str, str] = {}          # 写盘前的 caption（给 diff 兜底：快照可能已被清）
    prev_snap = state.latest_snapshot(ds) if apply else None
    if apply:
        state.snapshot_captions(ds, label="apply-review")
    for item in data:
        name = item.get("file") or item.get("image") or ""
        stem = Path(name).stem
        cand = [f for f in ds.work_images() if f.stem == stem] + \
               [f for f in ds.raw_images() if f.stem == stem]
        if not cand:
            print(f"  ! {name} 找不到对应图片")
            continue
        picture = cand[0]
        file_trigger = "" if is_protect_bucket(ds.bucket_of(picture), rules) else trigger
        txt = picture.with_suffix(".txt")
        old = txt.read_text(encoding="utf-8", errors="replace") if txt.exists() else ""
        if not old.strip():
            old = st.caption(picture.name)     # txt 还没生成时回落到状态里的副本
        before.setdefault(picture.name, old)
        tags, nlp = parse_caption(old)
        add = []
        for key in ("people", "relationship", "composition", "position", "appearance", "scene"):
            val = item.get(key)
            if not val:
                continue
            add.extend(val if isinstance(val, list) else [val])
        drop = [str(t) for t in (item.get("remove") or [])]
        gone = {normalize_tag(t) for t in drop}
        if drop:
            tags = [t for t in tags if normalize_tag(t) not in gone]
        rep: dict = {}
        blocked = gone | {normalize_tag(t) for t in st.manual_removed(picture.name)}
        merged = wash_tags(tags, rules, td, file_trigger, rep,
                           manual_removed=blocked, explicit_tags=add)
        line = assemble(merged, nlp or item.get("nlp", ""), rules)
        if apply:
            txt.write_text(line, encoding="utf-8", newline="\n")
            st.record(picture.name, caption=line, caption_source="apply-review",
                      tag_count=rep.get("tag_count", 0), vision=item,
                      history={"what": "apply-review", "tags": rep.get("tag_count", 0)})
            if drop:
                st.note_manual_removed(picture.name, drop)
            if add:
                written = {normalize_tag(t) for t in merged}
                landed = {normalize_tag(t) for t in add if normalize_tag(t) in written}
                release = [t for t in st.manual_removed(picture.name)
                           if normalize_tag(t) in landed]
                if release:
                    st.clear_manual_removed(picture.name, release)
        updated += 1
    if apply and updated:
        st.save()
        rows = state.caption_diff(ds, prev_snap, names=sorted(before), before=before)
        if rows:
            curate.write_csv(ds.pipe_dir / "wash_diff.csv", rows)
            print("[review] 与上一版的差异：" + state.diff_line(ds, rows, prev_snap)
                  + "（_pipeline/wash_diff.csv）")
    print(f"[review] 已合并 {updated} 张的看图结果"
          + (f"（触发词 {trigger}）" if trigger else ""))
    return {"updated": updated, "trigger": trigger}


def _batch_targets(ds, names: str) -> list[str]:
    """把 `--names` 展开成图片名列表。

    支持三种写法（可以混用）：
      - 逗号/空白分隔的名字：`0001,0002.jpg,@old_name`
      - 编号区间：`0001-0012`
      - 通配：`0001*`（按 fnmatch，只匹配图桶里的文件）

    真实使用踩到的坑（g4ku 复盘 5.1 #7）：改 48 张要调 48 次 fix-caption，每次都
    load + save 一遍 `per_image.json`，并发/中断时会把状态文件写坏（那次涨到 14397 行）。
    批量入口的意义不只是省事，是**一次 load、一次 save**。
    """
    import fnmatch

    def has_magic(token: str) -> bool:
        # fnmatch 模块没有 has_magic（那是 glob 的），这里自己判
        return any(c in token for c in "*?[")

    all_names = [p.name for p in ds.work_images()]
    out: list[str] = []
    for token in re.split(r"[,，\s]+", names.strip()):
        if not token:
            continue
        rng = re.fullmatch(r"(\d+)\s*[-~]\s*(\d+)", token)
        if rng and not has_magic(token):
            lo, hi = int(rng.group(1)), int(rng.group(2))
            lo, hi = min(lo, hi), max(lo, hi)
            hits = [n for n in all_names
                    if (m := re.match(r"(\d+)", n)) and lo <= int(m.group(1)) <= hi]
            out.extend(hits or [token])
            continue
        if has_magic(token):
            hits = [n for n in all_names if fnmatch.fnmatch(n, token)
                    or fnmatch.fnmatch(os.path.splitext(n)[0], token)]
            out.extend(hits or [token])
            continue
        out.append(token)
    seen: set[str] = set()
    uniq = []
    for n in out:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


def cmd_set_caption(ds, name: str = "", add: str = "", remove: str = "", set_text: str = "",
                    trigger: str = "", apply: bool = False, names: str = "",
                    raw: bool = False) -> dict:
    """增量修 caption —— 不再需要外面写 _trim2.py / _add_vision.py。

    三种用法可以叠加：
      --add "hat, sitting"    补标签
      --remove "gloves"       删标签（并记进 per_image.json：重跑 wash 不会复活它）
      --set "@x, 1girl, …"    整条替换

    两种模式：
      默认（raw=False）：过完整 wash 规则链（别名/蕴含/七槽位排序/词典闸门），若规则链
                         额外变动了非本次增删的标签会醒目告警；
      --raw（raw=True）：纯文本手术模式，仅按字面增删/替换标签并保触发词置首，**不重跑**
                         wash 规则链（mignon A3：避免改一张图误毁整批人工核对标签）。

    批量：`names` 给 `0001,0002` / `0001-0012` / `0001*`，**一次 load、一次 save**，
    避免逐张调用把 `per_image.json` 写坏（g4ku 复盘 5.1 #7）。
    """
    spec = names.strip() or name.strip()
    if not spec:
        raise SystemExit("[fix-caption] 要么给 --name（单张），要么给 --names（批量）")
    targets = _batch_targets(ds, spec)
    if not targets:
        raise SystemExit(f"[fix-caption] --names {spec!r} 没匹配到任何图片"
                         f"（图桶 " + "、".join(f"{l}/" for l, _ in ds.bucket_dirs()) + "）")
    rules = load_rules(ds)
    trigger = resolve_trigger(ds, trigger)
    st = state.load(ds)
    # fix-caption 只需要碰到的标签；从 SQLite 按需取（含别名/children 的懒查询），
    # 不把 39 万条词典整个拉进内存。wash 仍走全量 load。
    needed: set[str] = set()
    for one in targets:
        try:
            hit, _where = state.locate(ds, state.resolve_name(ds, one))
        except (SystemExit, OSError):
            continue
        if hit is None:
            continue
        txt = hit.with_suffix(".txt")
        old_text = txt.read_text(encoding="utf-8", errors="replace") if txt.exists() else st.caption(hit.name)
        needed.update(normalize_tag(t) for t in parse_caption(old_text or "")[0] if normalize_tag(t))
    for text in (add, remove, set_text):
        needed.update(normalize_tag(t) for t in re.split(r"[,，]", text or "") if normalize_tag(t))
    td = dicts.load_query(ds.cfg, needed)
    batch = len(targets) > 1
    prev_snap = state.latest_snapshot(ds) if apply else None
    if apply:
        # 只备份本次真的要改的那几张（单张也一样）。整库复制在几百张的库上很贵，
        # 而 captions_prev 默认只留 1 代 —— 整库复制会把上一次的备份整批挤掉。
        state.snapshot_captions(ds, label="fix-caption", names=targets)
    results: list[dict] = []
    for one in targets:
        try:
            results.append(_set_caption_one(ds, one, add, remove, set_text, trigger,
                                            rules, td, st, apply, batch, raw=raw))
        except SystemExit as exc:
            print(f"  ! 跳过 {one}：{exc}")
            results.append({"file": one, "error": str(exc), "applied": False})
    good = [r for r in results if r.get("applied")]
    if not apply:
        print("  （dry-run：加 --apply 才写盘）")
    elif good:
        st.save()
        rows = state.caption_diff(ds, prev_snap, names=[r["file"] for r in good],
                                  before={r["file"]: r.get("old", "") for r in good})
        if rows:
            curate.write_csv(ds.pipe_dir / "wash_diff.csv", rows)
            print("[fix-caption] 与上一版的差异："
                  + state.diff_line(ds, rows, prev_snap) + "（_pipeline/wash_diff.csv）")
    if batch:
        print(f"[fix-caption] 批量：{len(results)} 张，成功 {len(good)}，跳过 {len(results) - len(good)}")
    return {"files": results, "count": len(results), "written": len(good),
            "applied": bool(apply and good)}


def _raw_caption_edit(tags: list[str], extra: list[str], trigger: str) -> list[str]:
    """纯文本编辑：只合并/去重并保证触发词置首，不走 wash 的丢弃/蕴含/颜色降级链。"""
    trig = (trigger if trigger.startswith("@") else "@" + trigger) if trigger else ""
    trig_cmp = trig.lstrip("@").lower() if trig else ""
    seen: set[str] = set()
    body: list[str] = []
    for t in list(tags) + list(extra):
        tok = _WS.sub(" ", str(t).strip())
        if not tok:
            continue
        if trig_cmp and tok.lstrip("@").lower() == trig_cmp:
            continue
        key = tok.lower()
        if key in seen:
            continue
        seen.add(key)
        body.append(tok)
    if trig:
        return [trig] + body
    return body


def _set_caption_one(ds, name: str, add: str, remove: str, set_text: str, trigger: str,
                     rules, td, st, apply: bool, quiet: bool, raw: bool = False) -> dict:
    target = state.resolve_name(ds, name)
    hit, where = state.locate(ds, target)
    if hit is None:
        raise SystemExit(f"找不到图片：{name}"
                         f"（图桶 " + "、".join(f"{l}/" for l, _ in ds.bucket_dirs())
                         + " 与 00_raw/ 都没匹配到）")
    file_trigger = "" if is_protect_bucket(where, rules) else trigger
    txt = hit.with_suffix(".txt")
    old = ""
    if txt.exists():
        old = txt.read_text(encoding="utf-8", errors="replace")
    elif st.caption(hit.name):
        old = st.caption(hit.name)
    orig_tags, _ = parse_caption(old)
    orig_content_count = len([t for t in orig_tags if not t.strip().startswith("@")])
    tags, nlp = parse_caption(old)
    if set_text.strip():
        tags, nlp = parse_caption(set_text)
        if not quiet:
            print(f"[fix-caption] {hit.name}：整条替换（{len(tags)} 个标签）")
    drop = [t.strip() for t in re.split(r"[,，]", remove) if t.strip()]
    gone = {normalize_tag(t) for t in drop}       # 本轮显式删掉的（含 --add 放行的对照）
    if drop:
        before = len(tags)
        tags = [t for t in tags if normalize_tag(t) not in gone]
        if not quiet:
            print(f"[fix-caption] {hit.name}：删 {before - len(tags)} 个（{', '.join(drop)}）"
                  f" -> 记入人工删除名单，重跑 wash 不会复活")
    extra = [t.strip() for t in re.split(r"[,，]", add) if t.strip()]
    if extra and not quiet:
        print(f"[fix-caption] {hit.name}：补 {len(extra)} 个（{', '.join(extra)}）")
    rep: dict = {}
    if raw:
        merged = _raw_caption_edit(tags, extra, file_trigger)
        line = assemble(merged, nlp, rules)
        side_dropped: list[str] = []
        side_added: list[str] = []
    else:
        # 本轮删掉的 + 以前删过的，都不许被蕴含规则补回来：用户删 multicolored hair 之后，
        # 再跑 fix-caption 或 wash，都不能因为"双发色 → multicolored hair"把它塞回来。
        blocked = gone | {normalize_tag(t) for t in st.manual_removed(hit.name)}
        pre_set = {normalize_tag(t) for t in tags if not t.strip().startswith("@") and normalize_tag(t)}
        add_set = {normalize_tag(t) for t in extra if normalize_tag(t)}
        merged = wash_tags(tags, rules, td, file_trigger, rep,
                           manual_removed=blocked, explicit_tags=extra)
        line = assemble(merged, nlp, rules)
        post_set = {normalize_tag(t) for t in merged if not t.strip().startswith("@") and normalize_tag(t)}
        side_dropped = sorted(pre_set - post_set - gone)
        side_added = sorted(post_set - pre_set - add_set)
    # mikaze #5：直接按最终落盘 line 统计实际内容标签数（不含 @trigger），
    # 不再混用「删后含触发词的 len(tags)」与内部 rep['tag_count']
    final_tags = [t.strip() for t in line.split("|||", 1)[0].split(",") if t.strip()]
    final_content_count = len([t for t in final_tags if not t.startswith("@")])
    issues = validate(line, rules, final_content_count, td)
    mode_tag = " [raw]" if raw else ""
    print(f"[fix-caption]{mode_tag} {hit.name}（{where}）  {orig_content_count} -> {final_content_count} 个内容标签")
    if side_dropped or side_added:
        bits = []
        if side_dropped:
            bits.append(f"额外丢弃 {len(side_dropped)} 个({', '.join(side_dropped[:5])}{'…' if len(side_dropped) > 5 else ''})")
        if side_added:
            bits.append(f"额外蕴含新增 {len(side_added)} 个({', '.join(side_added[:5])}{'…' if len(side_added) > 5 else ''})")
        print(f"  ⚠️ wash 规则链附带改动：{'；'.join(bits)}（如只想纯文本增删不重洗，请加 raw:true / --raw）")
    print(f"  旧：{old.strip()[:200] or '(空)'}")
    print(f"  新：{line[:200]}")
    if issues:
        print(f"  ! 形态约束：{'|'.join(issues)}")
    if not apply:
        return {"file": hit.name, "old": old, "before": orig_content_count,
                "after": final_content_count, "issues": len(issues),
                "applied": False, "caption": line, "raw": raw}
    # 快照在 cmd_set_caption 里按 targets 统一做（这里再复制会把单张操作变成整库备份）
    txt.write_text(line, encoding="utf-8", newline="\n")
    st.record(hit.name, caption=line, caption_source="fix-caption-raw" if raw else "fix-caption",
              tag_count=final_content_count, history={"what": "fix-caption", "raw": raw})
    if drop:
        st.note_manual_removed(hit.name, drop)
    if extra:
        written = {normalize_tag(t) for t in merged}
        landed = [t for t in extra if normalize_tag(t) in written]
        # 补的标签也算"写进去了"：下轮 wash 若发现它不在 caption 里，说明是人又删的
        st.record(hit.name, merged_tags=landed)
        # --add 是显式意图：命中了「人工删除名单」就当场放行，否则下次 wash 的蕴含规则
        # 还会把它挡回去（--remove multicolored hair 之后又 --add 的典型场景）。
        release = [t for t in st.manual_removed(hit.name)
                   if normalize_tag(t) in {normalize_tag(x) for x in landed}]
        if release:
            st.clear_manual_removed(hit.name, release)
            if not quiet:
                print(f"[fix-caption] {hit.name}：--add 命中人工删除名单，已放行 "
                      + ", ".join(release))
    return {"file": hit.name, "old": old, "before": orig_content_count,
            "after": final_content_count, "issues": len(issues),
            "applied": True, "caption": line, "raw": raw}


def cmd_verify(ds, online: bool = False, sample: int = 0, trigger: str = "",
               work_set=None) -> dict:
    """Audit every caption against the hard constraints (§3) and the rules."""
    rules = load_rules(ds)
    td = dicts.load(ds.cfg)
    token_counter, token_source, tokenizer_path = caption_token_counter(ds.cfg)
    trigger = resolve_trigger(ds, trigger)
    trigger_token = normalize_tag(trigger if trigger.startswith("@") else "@" + trigger) if trigger else ""
    files = ds.work_images(work_set) or ds.raw_images()
    if sample and sample > 0 and len(files) > sample:
        step = max(1, len(files) // sample)
        files = files[::step][:sample]
        print(f"[verify] --sample {sample}：抽查 {len(files)} 张")
    rmap = curate.load_rename_map(ds) if files else {}
    patched = _patched_images(ds, rmap)
    rows: list[dict] = []
    unknown_all: dict[str, int] = {}
    residue_all: dict[str, int] = {}
    suppressed_all: dict[str, int] = {}
    mark_tags = {normalize_tag(t) for t in rules.get("mark_tags", ())}
    rating_keep = set() if rules.get("drop_rating_tags") else {
        normalize_tag(t) for t in (rules.get("rating_tags") or ())
    }
    ignore_issues = {str(x).strip() for x in (rules.get("ignore_issues") or ()) if str(x).strip()}
    for f in files:
        protected = is_protect_bucket(ds.bucket_of(f), rules)
        txt = f.with_suffix(".txt")
        text = txt.read_text(encoding="utf-8", errors="replace") if txt.exists() else ""
        tags, nlp = parse_caption(text)
        issues = validate(text.rstrip("\r\n"), rules,
                          len([t for t in tags if not t.startswith("@")]), td,
                          token_counter=token_counter)
        if not text:
            issues.append("missing-caption")
        # mignon D1：校验触发词不能含空格（含空格会导致训练器隐形分裂成两个触发词）
        if text and not protected:
            first_tok = normalize_tag(tags[0]) if tags else ""
            if (trigger and any(ch.isspace() for ch in trigger_token)) or (
                first_tok.startswith("@") and any(ch.isspace() for ch in first_tok)
            ):
                issues.append(f"trigger-has-space({first_tok or trigger})")
        if text and trigger and not protected:
            norm_tags = [normalize_tag(t) for t in tags]
            if not norm_tags or norm_tags[0] != trigger_token:
                issues.append("trigger-not-first")
            elif sum(1 for t in norm_tags if t == trigger_token) != 1:
                issues.append("trigger-twice")
        if text:
            extra = audit_caption(text, rules, td, patched=f.name in patched)
            for e in extra:
                if e.startswith("banned-residue("):
                    for item in e[len("banned-residue("):-1].split("|"):
                        if not item.startswith("+"):
                            residue_all[item] = residue_all.get(item, 0) + 1
            issues += extra
        for t in tags:
            tt = normalize_tag(t)
            if td is not None and lookup_key(tt) not in td and \
                    tt not in rules["descriptor_whitelist"] and \
                    tt not in rating_keep and not tt.startswith("@"):
                unknown_all[tt] = unknown_all.get(tt, 0) + 1
        # 水印区残留（§8.1）：像素已被去字工具补掉、caption 里却还写着 watermark/signature
        # 一类 —— 这是幻觉，属于硬约束。
        if text and f.name in patched:
            hit = sorted({normalize_tag(t) for t in tags} & mark_tags)
            if hit:
                issues.append("watermark-residue(" + ",".join(hit[:3]) + ")")
        issues = list(dict.fromkeys(issues))
        if ignore_issues:
            kept_issues: list[str] = []
            for iss in issues:
                base_name = iss.split("(")[0]
                if base_name in ignore_issues or iss in ignore_issues:
                    suppressed_all[base_name] = suppressed_all.get(base_name, 0) + 1
                else:
                    kept_issues.append(iss)
            issues = kept_issues
        errs = [i for i in issues if issue_severity(i) == "error"]
        warns = [i for i in issues if issue_severity(i) == "warn"]
        rows.append({"file": f.name, "tags": len([t for t in tags if not t.startswith("@")]),
                     "severity": "error" if errs else "warn" if warns else "ok",
                     "issues": "|".join(issues),
                     "errors": "|".join(errs), "warns": "|".join(warns)})
    curate.write_csv(ds.pipe_dir / "wash_verify.csv", rows)
    n_err = sum(1 for r in rows if r["severity"] == "error")
    n_warn = sum(1 for r in rows if r["severity"] == "warn")
    # 冲突（conflict-* / count-conflict）只算**提示**：三个豁免之外仍有误报空间，
    # 不该跟"单行/BOM/触发词"一类形态问题混成同一个"违反硬约束"数字（283 张踩过）。
    print(f"[verify] {len(rows)} 个 caption：违反硬约束 {n_err}（error），"
          f"提示 {n_warn}（warn）"
          + (f"；触发词 {trigger}" if trigger else "（数据集无触发词，跳过触发词检查）"))
    if suppressed_all:
        sup = ", ".join(f"{k}×{v}" for k, v in sorted(suppressed_all.items(), key=lambda kv: (-kv[1], kv[0])))
        print(f"[verify] 已按项目 wash_rules.json ignore_issues 忽略：{sup}")
    for key, label in (("errors", "error"), ("warns", "warn")):
        kinds = _kind_counts(rows, key)
        if kinds:
            top = sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
            print(f"[verify] {label} 类型 {len(kinds)} 种："
                  + ", ".join(f"{k}×{v}" for k, v in top))
    if residue_all:
        top = sorted(residue_all.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        print(f"[verify] 规则本该丢掉的残留 {len(residue_all)} 种（画师/IP/meta/质量词/否定式/"
              f"该换现行形的别名）：" + ", ".join(f"{k}×{v}" for k, v in top))
        print("         -> 再跑一次 wash 清掉；若是有意保留，加进 wash_rules.json 的对应白名单")
    if unknown_all:
        top = sorted(unknown_all.items(), key=lambda kv: -kv[1])[:15]
        print(f"[verify] 词典中不存在的标签 {len(unknown_all)} 种，出现最多的："
              + ", ".join(f"{k}({v})" for k, v in top))
    token_counts: list[tuple[int, str]] = []
    for f in files:
        txt = f.with_suffix(".txt")
        if not txt.exists():
            continue
        try:
            count, _ = token_counter(txt.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        token_counts.append((count, f.name))
    if token_counts:
        token_counts.sort(reverse=True)
        limit, warn_at = _token_budget_limits(rules)
        over = [name for count, name in token_counts if count > limit]
        near = [name for count, name in token_counts if warn_at < count <= limit]
        label = (f"Qwen3 tokenizer（{tokenizer_path}）" if token_source == "tokenizer"
                 else "字符/词数估算（未找到 Qwen3 tokenizer）")
        print(f"[verify] token 预算：{label}；最长 {token_counts[0][0]}"
              f"（{token_counts[0][1]}）；>{limit} {len(over)} 张；>{warn_at} {len(near)} 张")
        if token_source != "tokenizer":
            print("         -> 把 Qwen3 tokenizer（tokenizer.json / tokenizer_config.json / "
                  "vocab.json / merges.txt）放到 <models_dir>/text_encoders/<模型>/ 可精确校验")
    # 水印区一致性（§8.1「与视觉台账逐张一致」）：修补过的图不该再有标识标签；
    # 反过来**不能**做恒定断言（指南明确警告过：只有大部分图有水印），所以只在
    # 「同批未修补图里过半都标了 watermark」时，才把没标的列出来提醒看图确认。
    marks = {normalize_tag(t) for t in rules.get("mark_tags", ())}
    plain: list[str] = []
    with_mark = 0
    mark_residue: list[str] = []
    for f in files:
        txt = f.with_suffix(".txt")
        if not txt.exists():
            continue
        text = txt.read_text(encoding="utf-8", errors="replace")
        tags_now = {normalize_tag(t) for t in parse_caption(text)[0]}
        if f.name in patched:
            hit = sorted(tags_now & marks)
            if hit:
                mark_residue.append(f"{f.name}:{','.join(hit[:3])}")
        elif tags_now & marks:
            with_mark += 1
        else:
            plain.append(f.name)
    if mark_residue:
        print(f"[verify] {len(mark_residue)} 张**已被去字工具修补**却还写着标识标签（§8.1："
              f"像素没了，写就是幻觉）：" + "; ".join(mark_residue[:6]))
    unpatched = len(plain) + with_mark
    if unpatched and with_mark * 2 >= unpatched and plain:
        print(f"[verify] {unpatched - len(plain)}/{unpatched} 张未修补的图都标了 watermark/signature"
              f" 一类，另有 {len(plain)} 张没标 —— 看图确认是「本来就没有」还是漏标："
              + ", ".join(plain[:8]))
    if files and not sample:
        # 图-txt 配对、标签数区间、触发词位置、空 caption —— 一次给全（不必另开 status）
        for line_ in state.health_lines(ds, trigger=trigger,
                                       min_tags=int(rules.get("min_tags") or 20),
                                       max_tags=int(rules.get("max_tags") or 45),
                                       work_set=work_set,
                                       protect_buckets=sorted(protect_bucket_names(rules))):
            print(line_)
    if online:
        print("[verify] --online：将用 danbooru search[name_comma] 批量复核（每批 120）")
        _online_verify(ds, sorted(unknown_all))
    return {"count": len(rows), "files": len(rows), "errors": n_err, "warns": n_warn,
            "issues": n_err + n_warn, "unknown_kinds": len(unknown_all),
            "residue_kinds": len(residue_all), "trigger": trigger,
            "mark_residue": len(mark_residue), "mark_unlabeled": len(plain)}


def _online_verify(ds, tags: list[str], batch: int = 120, retries: int = 3) -> dict:
    """在线复核标签是否真实存在。

    真实使用踩到的坑（fanzzz 复盘 §4.3 附近）：`search[name_comma]` 是**逗号分隔**的名单，
    早先这里用空格拼，danbooru 只把整条当成一个标签名，于是永远查不到 ⇒ 一律返回 0 条，
    verify 报「在线确认 0/N」，看起来像"这批标签全是假的"。改成 `",".join`。

    另外「请求失败」不等于「标签不存在」：以前 except 里 `continue`，网络一抖就把整批
    记成未确认。现在失败重试，最终仍失败就记进 `failed_batches`，由调用方打印出来，
    别让网络问题伪装成数据问题。"""
    s = net.danbooru_session(ds.cfg)
    confirmed: list[str] = []
    failed_batches: list[tuple[int, str]] = []
    for i in range(0, len(tags), batch):
        chunk = tags[i:i + batch]
        query = ",".join(lookup_key(t) for t in chunk)
        data = None
        err = ""
        for attempt in range(1, max(1, retries) + 1):
            try:
                data = net.get_json(s, "https://danbooru.donmai.us/tags.json",
                                    {"search[name_comma]": query, "limit": batch})
                break
            except Exception as exc:
                err = str(exc)
                if attempt < retries:
                    time.sleep(0.8 * attempt)
        if data is None:
            failed_batches.append((i // batch, err))
            print(f"  ! 在线复核第 {i // batch} 批失败（重试 {retries} 次）：{err}")
            continue
        found = {str(d.get("name") or "").replace("_", " ") for d in data}
        confirmed.extend(sorted({t for t in chunk if t in found}))
    checked = len(tags) - sum(min(batch, len(tags) - b * batch) for b, _ in failed_batches)
    tail = ""
    if failed_batches:
        tail = (f"（另有 {len(tags) - checked} 个因请求失败未复核，"
                "不等于它们不存在）")
    print(f"[verify] 在线确认 {len(confirmed)}/{len(tags)} 个标签真实存在" + tail)
    return {"confirmed": confirmed, "failed_batches": [b for b, _ in failed_batches]}
