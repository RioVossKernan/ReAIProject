# Crafter rulebook

> claude-sonnet-5-5, high effort. Evidence in the saved batch files.

The game is a top-down, tile-based survival and crafting game in which the player walks over grass, water, sand, paths, stone and cave terrain while managing health and other status bars. The player gathers resources such as wood, stone, coal, iron and diamond, may craft tools at a crafting table and furnace, and fights hostile creatures. The source material is noisy, so exact recipes, quantities and tool requirements are mostly unknown and most rules are low-confidence.

## World
- The world is a top-down grid of terrain tiles including grass, water, sand, dirt or path tiles, gray stone, and darker cave-like areas.
- Trees stand on grass, and a stump-like block may be seen next to the player after a tree is interacted with.
- Coal appears as black blocks, often in clusters, on stone or dirt ground, and diamonds appear as blue/white gem blocks, often near coal.
- Lava appears as orange tiles in or next to stone and cave areas and is a hazard; whether touching it harms the player is not established.
- Crafting tables and furnaces appear as placed objects, usually on grass or dirt near trees or water.
- Water tiles border grass and sand; wood or stone can be placed on water to form a platform or bridge.
- Some scenes are dark and dim with a textured floor, which may be caves or night; which one it is is not established.

## Survival
- The status display shows health as hearts and further bars (food, drink, energy) with values up to 9, shown beside the inventory.
- Health decreases when hostile creatures attack the player, and repeated attacks can drop it to very low values.
- Interacting with water while facing it appears to raise the drink value (one report of 4 to 7); this is weakly supported.
- Food, drink and energy values can run low over time, but what drains them and the rates are not shown.
- While the player stands idle with no threats, the status bars do not visibly change over a short span.
- Eating a cow may restore food, but this is not confirmed.

## Creatures
- Cows are brown-and-white creatures on grass that wander or stand still and do not attack.
- Zombie-like green humanoids on grass and paths approach the player and are accompanied by health loss.
- Skeleton-like gray skull creatures appear on stone, cliffs and paths and attack the player in melee range.
- The player attacks a creature by facing it and using the interact action; a defeated enemy disappears. Damage values and hits needed are unknown.
- Several hostile creatures can be present at once, in grass and dark areas.

## Collecting resources
- Facing a tree and interacting collects wood, raising the wood count in the inventory; the yield per action and any required tool are unknown.
- Interacting with a gray stone block while holding a pickaxe breaks it and adds stone to the inventory; the required pickaxe tier is not stated.
- Coal is mined from black blocks with a pickaxe nearby; the required tier is unknown.
- Iron and diamond are collected and appear in the inventory, but where they are mined and which pickaxe they need is not shown.
- Interacting while facing water collects a drink; the amount gained is unknown.

## Crafting and placing
- Tools and swords are crafted while the player is near a crafting table, using wood and possibly other items; exact recipes and costs are unknown.
- A furnace is used near a crafting table, and coal and iron are involved; whether iron tools require a furnace nearby is unconfirmed.
- Placing a block (wood or stone) puts it on the tile in front of the player and uses up items from the inventory; the quantity used per placement is unknown.
- Wooden, stone-like and iron tool tiers (pickaxe, sword) appear in inventories, but how each tier is made is not shown.

## Plants
- A sapling can be placed on grass, and the player appears to plant it; growth time, ripening and eating are not shown.
- Green plants with red fruit appear on grass and may be ripe plants that can be eaten; no clip confirms this.

## Actions and movement
- The player moves in four grid directions over walkable terrain such as grass, sand and paths, and faces the direction of its last move.
- A single interact action acts on the faced target, such as a tree, stone, ore, water or creature.
- The player can stand idle with no change in position, inventory or bars, which matches a no-op action.
- Trees, stone and water probably block walking, but this is not stated directly.

## Episode end
- The episode ends when health reaches zero, shown by an empty health bar, a game-over screen or a fallen player.
