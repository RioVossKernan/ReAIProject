# Crafter rulebook (VLM, from 20 gameplay clip summaries)

> Source: written by Qwen/Qwen3-14B-AWQ on 2026-12-08 from 20 text summaries of
> gameplay clips (`clip_summaries_base20.json`). It was written to contain only what
> the clips show. Where the clips don't show a quantity, the rule says it is unknown.
> The clips that support each rule are listed in `rulebook_base20.json`.

The game involves a player navigating a blocky, survival-style world where they gather resources, craft tools and weapons, build structures, and defend against hostile creatures. The player must manage their health, hunger, and energy while progressing through the environment and completing objectives.

## World
- The world contains grassy terrain, stone, trees, water, sand, lava, and other block types that the player can interact with.
- The player can move in any direction (left, right, up, down) and rotate their orientation within the environment.

## Survival
- The player's health decreases when taking damage from enemies or environmental hazards and can be restored using healing items.
- The player's energy decreases as they perform activities like mining or fighting and can be restored by resting or using energy-restoring items.
- The player's food and drink levels decrease over time and can be restored by eating or drinking collected resources.

## Creatures
- Hostile creatures such as zombies, skeletons, and cows appear in the environment and can attack the player, causing damage.
- The player can use weapons like swords to fight hostile creatures, which reduces the creature's health.
- Defeating a creature unlocks the 'defeat_zombie' or 'defeat_skeleton' achievement, depending on the creature type.

## Collecting resources
- Wood can be collected by chopping down trees using an axe or pickaxe.
- Stone can be mined from stone blocks using a pickaxe.
- Coal is collected from coal blocks, typically found in underground areas.

## Crafting and placing
- To craft a wood pickaxe, the player must have wood in the inventory and place it on a crafting table.
- To place a stone block, the player must have stone in their inventory and be near an empty block in the world.
- A crafting table is required to craft tools like pickaxes, swords, and armor.

## Plants
- Saplings can be collected from trees and planted in the world to grow into trees.
- Ripe plants can be eaten to restore the player's health or food levels.

## Actions and movement
- The player can move in any direction (left, right, up, down) and rotate their orientation within the environment.
- The player can place blocks on the ground to build structures or create pathways.

## Achievements
- Collecting wood unlocks the 'collect_wood' achievement.
- Placing a crafting table unlocks the 'place_table' achievement.
- Eating a plant or cow unlocks the 'eat_plant' or 'eat_cow' achievement, depending on the item.

## Episode end
- The episode ends when the player sleeps or reaches a specific goal, such as completing a task or achieving a certain objective.
