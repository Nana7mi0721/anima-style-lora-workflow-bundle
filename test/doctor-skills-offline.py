"""离线回归：anima_doctor 的外部 Skill 完整性检查（WO-10）。

只测扫描逻辑，不跑 doctor 的网络/ML 探测：ANIMASL_SKILLS_DIR 优先、
$DSH_HOME/skills 用户根、目录存在但没有 SKILL.md 不算装好。

    python test/doctor-skills-offline.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "python"))

from animasl import cli  # noqa: E402

errors: list[str] = []
passed = 0


def check(ok: bool, message: str) -> None:
    global passed
    if ok:
        passed += 1
        print(f"  ok    {message}")
    else:
        errors.append(message)
        print(f"  FAIL  {message}")


home = Path(tempfile.mkdtemp(prefix="animasl-skills-"))
try:
    custom = home / "custom-skills"
    dsh_home = home / "dsh-home"
    (custom / "anima-style-lora-caption").mkdir(parents=True)
    (custom / "anima-style-lora-caption" / "SKILL.md").write_text("# caption\n", encoding="utf-8")
    # 目录在、SKILL.md 不在 —— 不能被当成已安装（显式 roots 用例）
    (custom / "anima-lora-config").mkdir(parents=True)
    (dsh_home / "skills" / "anima-lora-config").mkdir(parents=True)
    (dsh_home / "skills" / "anima-lora-config" / "SKILL.md").write_text("# config\n", encoding="utf-8")

    old_env = {key: os.environ.get(key) for key in ("ANIMASL_SKILLS_DIR", "DSH_HOME")}
    os.environ["ANIMASL_SKILLS_DIR"] = str(custom)
    os.environ["DSH_HOME"] = str(dsh_home)
    try:
        roots = cli._skill_roots()
        status = {name: hit for name, hit in cli._external_skill_status()}
        check(status["anima-style-lora-caption"] is not None,
              "ANIMASL_SKILLS_DIR 里的 caption skill 被找到")
        check(status["anima-lora-config"] is not None,
              "$DSH_HOME/skills 里的 config skill 被找到")
        check(custom.resolve() in [p.resolve() for p in roots],
              "_skill_roots 含 ANIMASL_SKILLS_DIR")
        check((dsh_home / "skills").resolve() in [p.resolve() for p in roots],
              "_skill_roots 含 $DSH_HOME/skills")
        check(len(cli.EXTERNAL_SKILLS) == 2 and set(status) == set(cli.EXTERNAL_SKILLS),
              "固定检查 2 个外部 skill")
        check(status["anima-lora-config"] is not None,
              "$DSH_HOME/skills 里的 config skill 被找到（优先于空目录）")

        # 缺一个时，报告要明确点名（把 DSH_HOME 指到没有 config 的空目录）
        empty_home = home / "empty-dsh"
        os.environ["DSH_HOME"] = str(empty_home)
        report = "\n".join(cli._external_skill_report())
        check("外部 Skill" in report and "缺失" in report and "anima-lora-config" in report,
              "doctor 输出段包含外部 Skill 检查与缺失项")
        check("ANIMASL_SKILLS_DIR" in report and "install:skills" in report,
              "doctor 输出段给出安装路径提示")
        os.environ["DSH_HOME"] = str(dsh_home)
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    explicit = dict(cli._external_skill_status(roots=[custom]))
    check(explicit["anima-style-lora-caption"] is not None and explicit["anima-lora-config"] is None,
          "显式 roots 参数只在该目录里查（空目录不算装好）")
finally:
    shutil.rmtree(home, ignore_errors=True)

print("")
if errors:
    print(f"[doctor-skills-offline] {passed} 项通过，{len(errors)} 项失败：")
    for item in errors:
        print(f"  - {item}")
    sys.exit(1)
print(f"[doctor-skills-offline] {passed} 项通过，ALL OK")
