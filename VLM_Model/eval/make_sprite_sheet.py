"""Draw a labeled reference sheet of Crafter's sprites for describe_clips.py --sprites.

Each sprite from Crafter's own assets is drawn the way the game shows it (map
sprites over their usual ground, inventory icons on the dark inventory row) with
its name underneath. Shows the model what each thing looks like, since word
descriptions alone leave zombies called skeletons and cows called dogs.

    python VLM_Model/eval/make_sprite_sheet.py --out VLM_Model/eval/sprite_sheet.png
"""
import argparse
import pathlib

import crafter
from PIL import Image, ImageDraw, ImageFont

ASSETS = pathlib.Path(crafter.__file__).parent / "assets"
TILE, PAD, LABEL = 64, 10, 30
HUD = (0, 0, 0)

# (title, [(asset, background asset or None for the inventory row, label)])
ROWS = [
    ("Creatures and the player", [
        ("player-down", "grass", "player"), ("player-left", "grass", "player"),
        ("player-sleep", "grass", "player asleep"), ("zombie", "grass", "zombie"),
        ("skeleton", "path", "skeleton"), ("arrow-right", "path", "arrow"), ("cow", "grass", "cow"),
    ]),
    ("Map", [
        ("tree", None, "tree"), ("table", None, "table"), ("furnace", None, "furnace"),
        ("plant", "grass", "sapling"), ("plant-ripe", "grass", "ripe plant"),
        ("stone", None, "stone"), ("coal", None, "coal"), ("iron", None, "iron"),
        ("diamond", None, "diamond"), ("path", None, "path"),
        ("water", None, "water"), ("sand", None, "sand"), ("lava", None, "lava"), ("grass", None, "grass"),
    ]),
    ("Status and inventory row", [
        ("health", HUD, "health"), ("food", HUD, "food"), ("drink", HUD, "drink"), ("energy", HUD, "energy"),
        ("sapling", HUD, "sapling"), ("wood", HUD, "wood"), ("stone", HUD, "stone"), ("coal", HUD, "coal"),
        ("iron", HUD, "iron"), ("diamond", HUD, "diamond"),
    ]),
    ("Tools (inventory row)", [
        ("wood_pickaxe", HUD, "wood pickaxe"), ("stone_pickaxe", HUD, "stone pickaxe"),
        ("iron_pickaxe", HUD, "iron pickaxe"), ("wood_sword", HUD, "wood sword"),
        ("stone_sword", HUD, "stone sword"), ("iron_sword", HUD, "iron sword"),
    ]),
]


def sprite(name, background):
    img = Image.open(ASSETS / f"{name}.png").convert("RGBA").resize((TILE, TILE), Image.NEAREST)
    if isinstance(background, tuple):
        base = Image.new("RGBA", (TILE, TILE), background + (255,))
    elif background:
        base = Image.open(ASSETS / f"{background}.png").convert("RGBA").resize((TILE, TILE), Image.NEAREST)
    else:
        base = Image.new("RGBA", (TILE, TILE), (255, 255, 255, 255))
    return Image.alpha_composite(base, img).convert("RGB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(pathlib.Path(__file__).with_name("sprite_sheet.png")))
    args = p.parse_args()
    font = ImageFont.load_default(size=13)
    head = ImageFont.load_default(size=16)
    cell = TILE + 2 * PAD + 26  # wide enough for two-word labels
    cols = max(len(items) for _, items in ROWS)
    row_h = 24 + TILE + LABEL
    sheet = Image.new("RGB", (cols * cell + PAD, len(ROWS) * row_h + PAD), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (title, items) in enumerate(ROWS):
        y = PAD + r * row_h
        draw.text((PAD, y), title, fill="black", font=head)
        for c, (name, bg, label) in enumerate(items):
            x = PAD + c * cell
            sheet.paste(sprite(name, bg), (x + (cell - PAD - TILE) // 2, y + 22))
            w = draw.textlength(label, font=font)
            draw.text((x + (cell - PAD - w) / 2, y + 24 + TILE + 2), label, fill="black", font=font)
    sheet.save(args.out)
    print(f"wrote {args.out} {sheet.size}")


if __name__ == "__main__":
    main()
