# Crafter rulebook (stand-in, from the Crafter paper and README)

> Source: Hafner, "Benchmarking the Spectrum of Agent Capabilities" (ICLR 2022,
> arXiv:2109.06780), Section 3, and the Crafter README. This is a condensed account
> containing only what those sources state. Short quotes are marked. Recipe
> quantities are *not* given in the sources, so they are absent here on purpose.

## World
Each episode takes place in a newly generated 64×64 grid world. The terrain contains
grasslands, lakes and mountains. Lakes can have sandy shores, grasslands can contain
forests, and mountains can contain caves, ores (coal, iron, diamond) and lava.

## Survival
The player has health, food, water (drink) and rest (energy) levels.
- Food, water and rest decrease over time.
- Water is restored by drinking from a lake. Food is restored by eating cows or fruit
  (ripe plants). Rest is restored by sleeping. Sleeping is only safe where monsters
  cannot reach the player.
- When food, water or rest reaches zero, the player loses health. Health also drops
  when monsters attack. The player dies when health reaches zero, and also by walking
  into lava.
- Health regenerates while the player is not hungry, thirsty or tired.

## Creatures and night
- Cows and zombies live in grasslands. Cows provide food.
- Skeletons live in caves, keep their distance and shoot arrows.
- At night the view is darker and more zombies appear, so a shelter (e.g. a cave or
  walls) is needed.
- The player can damage creatures by hitting them.

## Resources, tools and crafting
Resources include saplings, wood, stone, coal, iron and diamonds. Many of them can only
be collected with the right tool, and the tools form a technology tree:
- Wood is collected from trees.
- A crafting table enables making wood and stone pickaxes and swords.
- A furnace, made from stone, enables making iron pickaxes and swords. Iron tools also
  need coal, iron and wood.
- "Collecting a diamond requires an iron pickaxe, which in turn requires a furnace,
  table, coal, iron, and wood." "The furnace requires collecting stone, which requires
  building a wood pickaxe at a table." (paper §3.4)
- Saplings can be collected and planted. A planted sapling grows into a plant whose
  fruit can be eaten when ripe.
- Stone can be placed as a block (e.g. to build walls or a shelter).

## Actions (17)
Move left / right / up / down; **do** (interact with the facing object: collect a
material, drink from a lake, hit a creature, eat); sleep; place stone; place table;
place furnace; place plant; make wood pickaxe; make stone pickaxe; make iron pickaxe;
make wood sword; make stone sword; make iron sword.
Placed objects appear in front of the player. Made tools go into the inventory. An
action whose materials are missing does nothing.

## Achievements (22)
Unlocked at most once per episode:
collect coal, collect diamond, collect drink, collect iron, collect sapling,
collect stone, collect wood, defeat skeleton, defeat zombie, eat cow, eat plant,
make iron pickaxe, make iron sword, make stone pickaxe, make stone sword,
make wood pickaxe, make wood sword, place furnace, place plant, place stone,
place table, wake up.

## Episode end
An episode ends when the player's health reaches zero or after 10,000 steps.
