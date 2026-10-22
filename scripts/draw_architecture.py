"""Sơ đồ kiến trúc LexiLingo. python scripts/draw_architecture.py [out.png]"""
import sys
from pathlib import Path

from handdrawn import *  # noqa: F401,F403
from handdrawn import ROOT, Canvas, render, ORANGE, RED, GRAY, INK


def build() -> Canvas:
    c = Canvas()
    c.title(95, 112, "lexilingo · system map", 700)

    # clients
    c.text(210, 300, "clients", 34, GRAY, "middle", 400)
    c.box(80, 330, 260, 120, "blue", "flutter app", "mobile", "flutter")
    c.box(80, 540, 260, 120, "blue", "admin", "react dashboard", "react")
    c.box(80, 800, 260, 110, "purple", "mcp-server", "dev tools", "mcp", 40)

    # one VPS
    c.rect(400, 185, 940, 705, "#fff", INK, 4, 20)
    c.badge(412, 192, "docker", 38)
    c.text(470, 250, "vps · docker compose", 44)
    c.pill(1135, 196, 250, 54, "deploy-one-shot.sh", "#ffe9a8", "#e8890c", 30, INK, -4)

    c.box(440, 395, 210, 170, "gray", "gateway", "nginx", "nginx")
    c.box(760, 270, 270, 120, "green", "backend", "courses · auth · xp", "fastapi")
    c.box(760, 570, 270, 120, "pink", "ai-service", "chat · stt · cag", "python")
    c.box(1100, 275, 200, 110, "yellow", "postgres", "accounts · xp", "postgresql", 40)
    c.box(1100, 420, 200, 110, "yellow", "redis", "cache only", "redis", 40)
    c.box(1100, 575, 200, 110, "yellow", "mongodb", "chat + ai data", "mongodb", 40)

    # flows
    c.arrow((340, 390), (440, 455), (400, 390))
    c.arrow((340, 600), (440, 510), (400, 600))
    c.arrow((650, 470), (760, 345), (710, 345))
    c.arrow((650, 530), (760, 625), (710, 625))
    c.arrow((1030, 330), (1100, 330))
    c.arrow((1030, 660), (1100, 660))
    c.arrow((1030, 385), (1100, 455), (1075, 455))
    c.arrow((1030, 628), (1100, 495), (1075, 495))
    c.arrow((895, 570), (895, 395))
    c.text(915, 490, "signals", 32, ORANGE, "start", 400)
    c.arrow((895, 690), (895, 948))
    c.text(915, 830, "llm calls", 32, ORANGE, "start", 400)
    c.arrow((340, 880), (545, 575), (545, 880))
    c.box(770, 950, 250, 110, "orange", "groq", "qwen llm", "groq")

    # blocked shortcut
    c.arrow((255, 328), (752, 300), (500, 270), RED)
    c.cross(502, 292)
    c.text(520, 356, "no direct calls", 30, RED, "middle", 400)

    # right column
    c.rect(1400, 200, 540, 260, "#fff", INK, 3.5, 18)
    c.text(1430, 262, "user data", 46)
    c.pill(1690, 224, 210, 48, "redis = cache", "#f4f5f7", "#555", 28)
    c.box(1430, 300, 230, 90, "yellow", "postgres", None, None, 40)
    c.box(1680, 300, 230, 90, "yellow", "mongodb", None, None, 40)
    c.text(1430, 428, "backup daily 02:30 · local only", 34, ORANGE, "start", 400)

    c.rect(1400, 500, 540, 270, "#fff", INK, 3.5, 18)
    c.text(1430, 562, "deploy", 46)
    steps = ["pull", "up -d", "health", "smoke"]
    for i, s in enumerate(steps):
        x = 1430 + i * 125
        c.box(x, 600, 100, 100, "gray", s, None, None, 32)
    c.rect(1545, 590, 120, 120, "none", ORANGE, 4, 18, False, "10 8")
    c.text(1430, 745, "recreates only what changed", 34, ORANGE, "start", 400)

    c.rect(1400, 810, 540, 76, "#f4f5f7", "#444", 3, 14)
    c.text(1430, 862, "one rule · via the gateway", 36)
    c.rect(1400, 910, 540, 76, "#fff0f0", RED, 3, 14)
    c.text(1430, 962, "never --force-recreate", 36, RED)
    return c


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs/figures/lexilingo_architecture.png").resolve()
    print(render(build(), out, "architecture"))
