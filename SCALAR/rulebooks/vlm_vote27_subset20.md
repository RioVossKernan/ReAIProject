# Crafter rulebook (VLM, from 20 gameplay clip summaries)

> Source: written by Qwen/Qwen3.8-27B-FP8 on 2026-12-08 from 20 text summaries of
> gameplay clips (`summaries_subset20.json`). It was written to contain only what the
> clips show. Where the clips don't show a quantity, the rule says it is unknown. The
> clips that support each rule are listed in `rulebook_vote27_subset20.json`.

Crafter is a 2D survival game where the player manages health, food, water, and energy while navigating a world of grass, stone, and water. The player collects resources like wood and stone to craft tools and buildings, fights hostile creatures like skeletons and zombies, and attempts to survive day-night cycles.

## World
- The world is composed of distinct terrain blocks including grass, stone, sand, and water, which are arranged in patches and boundaries.
- A day-night cycle exists where the environment darkens significantly at night and brightens again during the day.
- Trees are found in grassy areas, and stone blocks are found in grey rocky or stone terrain areas.
- Water bodies are present in the world, often adjacent to sand or grass.

## Survival
- The player's food level naturally decreases over time, dropping by 1 at regular intervals.
- The player's drink level naturally decreases over time, dropping by 1 at regular intervals.
- The player's energy level decreases when performing actions such as attacking or crafting.
- The player's health decreases when attacked by hostile creatures.
- The player's health can regenerate or increase over time, as seen in several clips where health goes up without visible combat.
- The player's drink level increases when standing near or moving into a body of water.

## Creatures
- Skeletons are hostile creatures that attack the player, causing health damage, and are typically found in rocky areas.
- Zombies are hostile creatures that attack the player, causing health damage.
- Cows are passive creatures that remain stationary and do not attack the player.
- Skeletons can fire projectiles at the player.

## Collecting resources
- Wood is collected by attacking trees, and the tree disappears from the world upon harvesting.
- Stone is collected by attacking stone blocks in rocky terrain, and the stone block disappears from the world upon mining.
- Saplings are obtained by crafting or interacting with plants, appearing as a green leaf/sprout item in the inventory.

## Crafting and placing
- A crafting table must be placed in the world to craft items, and it is placed by consuming wood from the inventory.
- Wooden swords are crafted by consuming wood, with each sword costing 1 wood.
- Wooden pickaxes are crafted by consuming wood, with each pickaxe costing 1 wood.
- Stone pickaxes are crafted by consuming wood and stone, with the exact ratio unknown but at least 1 wood and 1 stone are used per pickaxe.
- Placing a crafting table reduces the wood inventory count by 2, as observed in one clip.

## Plants
- Saplings can be placed on grass to create new plants, consuming the sapling from the inventory.
- Plants can be eaten to restore food levels, as seen when food increases in a grassy area with plants.

## Actions and movement
- The player can move in four directions (left, right, up, down) to navigate the world.
- The 'do' action is used to interact with nearby objects, such as chopping trees, mining stone, or attacking creatures.
- Crafting actions (make_wood_sword, make_wood_pickaxe, etc.) are performed near a crafting table.

## Achievements
- The 'collect_wood' achievement is likely unlocked when the player first obtains wood from a tree.
- The 'place_table' achievement is likely unlocked when the player first places a crafting table.
- The 'make_wood_sword' achievement is likely unlocked when the player crafts their first wooden sword.
- The 'defeat_zombie' achievement is likely unlocked when the player defeats a zombie.

## Episode end
- The episode ends when the player's health reaches 0, causing the player to die.
