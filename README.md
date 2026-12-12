# Source2 Tools for Blender

Make Deadlock model swaps without leaving Blender.

Bring in a hero, drop your own model next to it, fit the skeleton, sort out the weights, watch it run through the
hero's real animations, then hit **Build**. The mod lands straight in your Deadlock folder, ready to play.

Everything lives in one sidebar tab: **3D Viewport → N → Source2**.

---

## What you need

- **Blender 5.2 LTS** (or newer)
- **Deadlock** from Steam
- **Counter-Strike 2 Workshop Tools**. They're free: in Steam go to *Library → Tools*, find *Counter-Strike 2 Workshop Tools* and install it.
  Deadlock doesn't come with the tool that turns your model into game files, so we borrow the one from CS2.

That's it. Everything else is included in the download.

## Installing

1. Download `Source2Tools_Blender_v….zip` from the [latest release](https://github.com/sxrmss/deadlock_blender/releases/latest). Don't unzip it.
2. In Blender: **Edit → Preferences → Get Extensions → ⌄ (top right) → Install from Disk…** and pick the zip.
3. Open the sidebar in the 3D Viewport (**N**) and click the **Source2** tab.

To remove it: **Edit → Preferences → Add-ons**, find *Source2 Tools for Deadlock*, **⌄ → Uninstall**.

### Updates

The add-on keeps itself up to date. Each time Blender starts, it quietly checks for a new version. If there is
one, it asks (at most once a day): **Update now**, see what's new, or skip that version. After updating, restart Blender.

Want to check yourself? **Source2 tab → Settings → Check for updates**. To turn the automatic check off, untick
*Check for updates when Blender starts* in the same place.

---

## Tutorial: your first model swap

The sidebar panels are in the order you'll use them, top to bottom. Hover any button for a tip.

### First time only: Settings

Open **Settings** and click **Auto-detect**. It finds Deadlock and the CS2 tools on its own. If a field stays
empty, click the folder icon and point it at the folder yourself. Settings are saved straight away.

### 1. Hero

Click the refresh button to list every hero, type a name to filter, pick one and click **Import hero**. The first
time takes a minute while it pulls the hero out of the game files. After that it's instant.

Want to see the hero with their real colours? Click the texture button next to **Import hero**.

The hero is here as a reference: their size, their pose and their skeleton. You won't change the hero itself.

### 2. Your model

Click **Import model** and pick your model. It takes **`.fbx`**, **`.obj`**, **`.glb` / `.gltf`**, **`.blend`**,
Garry's Mod / Source models (**`.mdl`**, with their textures), **`.smd`** and **`.dmx`**, and compiled Source 2
models: a **`.vmdl_c`** or a mod's **`.vpk`** (it asks which model when the mod holds several). Textures come along,
from the model's own folder or mod, or from Deadlock when the model uses the game's materials.

It sorts out the annoying stuff for you:

- **Any rig works.** Blender (`upper_arm.L`), Mixamo (`LeftArm`), Source (`ValveBiped`) or short names like `armu.l`: it
  figures out which bone is the hip, spine, arms, legs, head, ears and tail.
- **Missing textures get found.** Downloaded files often point at someone else's computer. It looks for the
  texture next to the model instead.
- **Props come along.** Loose pieces like a staff or a hat get attached to the nearest bone so they move with the model.
- **MikuMikuDance models work too.** Japanese bone names (`腕`, `ひじ`, `足首`...) are recognised like the others.
- **Any size, any direction.** A model that's huge, tiny, below the floor or facing backwards gets fixed automatically.
  Even rigs with left and right mixed up in the bone names get spotted (it checks which way the shoes point).

Already have the model in your file? Select its meshes and click **Use selected meshes as the model**.

By default your model gets turned to face the same way as the hero and scaled to the hero's height. Its shape
isn't touched, only its overall size. Untick *Fit to the hero* to keep it exactly as it is.

> **Why match the size?** In game, the joints move to wherever the hero's animations put them. If your model is
> much bigger or smaller than the hero, it stretches at the joints. Same size = clean animations.

### 3. Fit the skeleton

Click **FIT**. A copy of the hero's skeleton (`<hero>_fit`) gets placed inside your model: hips in the hips, elbows
in the elbows, and so on. Your model stays exactly as it is. The skeleton is what moves to fit it.

**Hair, skirts, coats and jiggle.** With *Keep hair & cloth bones (physics)* ticked, FIT also keeps your model's
own hair, skirt, coat, sleeve, ribbon and soft-body bones. They're added to the fit skeleton as extra bones (the
hero's own bones are never touched), BIND keeps their weights, and Build turns them into Deadlock cloth chains, so
they swing in game. Bones that just hold a part in place (a skirt's parent bone, for example) stay rigid.

Open **Hair & cloth physics** under this panel to adjust:

| Button | Does |
|---|---|
| **Find the model's physics bones** | Looks for them again (press BIND afterwards). |
| **Simulate / Rigid** | Select added bones in Pose mode: make them one chain of the chosen *Kind*, or stop simulating them. |
| **Remove** (bin) | Deletes the selected chains. Their weights go back to the bone they hung from. |
| **Add chain** | Your model has no hair bones? Select a bone, pick how many bones you want, add a chain and paint it. Its length comes from the *Kind* and your model's height; set *Length* to choose it, or turn on *To 3D cursor* and put the cursor at the tip of the hair, tail or hem first. |
| **Smooth cloth weights** | How many times BIND blends the weights of skirts, coats and sleeves between their chains, so they bend as one surface instead of stiff strips. The button next to it smooths once more (selected bones, or all of them). |
| **Stiffness** | How strongly hair and cloth hold their shape. |
| **Softness / Bounce / Swing** | One set of sliders per kind of bone on your model. *Softness*: how slow and loose it is. *Bounce*: how long it keeps swinging. *Swing*: how far it may go. 1 is the default. |
| **Preview physics** | Shows hair and cloth moving in Blender the way Deadlock's own simulation moves them. Load an animation on your model first, and click again after changing a setting. Most animations run on the spot: set *Running speed* (about 300) to see the swing of a moving hero. Skirts and coats are shown as separate chains. |
| **Skirt & coat move as one sheet** | Neighbouring skirt and coat bones are simulated as one surface, instead of strips that swing on their own. |
| **Use selected as cloth sheet** | Got your own simple mesh for the cloth? Select it after BIND: it's simulated instead of the skirt or coat it covers. Paint a vertex group called `cloth_enable` to choose which parts move. |
| **Twist-free tails & ribbons** | Gives tails, ribbons and accessories a width, so they don't twist around themselves. |
| **Skirt & coat collide with the legs** | Build fits collision capsules to your model's legs. |
| **Hair & capes hit the body** | Hair, capes, tails and ribbons rest on the chest, head and arms instead of passing through. Off by default. |
| **Wind** | Keeps hair and cloth moving while the hero stands still. Try 5 to 10 (0 = none). The preview doesn't show it. |
| **Jiggle** | Soft-body bones as short cloth chains (default) or as ModelDoc jiggle bones. |

Then check the bones and nudge any that are off:

- **SNAP**: make a fit bone active, then select some vertices of your model in Edit Mode (say, around the elbow)
  and click SNAP. The bone jumps to the middle of those vertices.
- **L > R / R > L**: fixed one arm? Copy it to the other side.
- **RESET**: put the active bone back where FIT placed it (all bones when none is active).
- **XRAY**: see the bones through the model.
- **HIDE**: hides the extra helper bones so you only see the main ones.

> Move bones, but don't rename, delete or re-parent the hero's bones. The game needs every one of them, with the
> same names. Bones added for physics are yours to edit. **VALID** warns you if something's off.

### 4. Weights

Pick how to weight your model, then click **BIND**:

- **Model's own weights** (default): if your model came with a skeleton, its weights are carried over. Usually the best start.
- **Copy from the hero**: borrows the weights from the hero's body.
- **Blender auto-weights**: let Blender work them out from scratch.

**Your model keeps its own shape.** In Deadlock every hero bone sits where the hero's animations put it, at the
hero's bone lengths. So Build (with *Keep the model's proportions* ticked, the default) gives your model a second
set of bones with its own lengths that only copy the *rotations* of the hero's bones. A short neck stays short and
long legs stay long, while the body still follows every animation. Effects that are attached to the hero's bones
(weapon, hand glow) stay where the hero has them, so they can sit a little off a model with very different arms.

*Loose hands* makes the fingers follow the hand instead of the hero's finger animation: handy for hands hidden in
long sleeves or mittens.

Prefer the old way? Tick *Match the hero's bone lengths* (and untick *Keep the model's proportions* in Build): BIND
then reshapes your model to the hero's limb lengths instead.

**Your own weapon.** Got a staff, sword or wand? Select it after BIND and click *Use selected as weapon*. It goes
where the hero's weapon goes (in their hand, with their weapon effects), and Build replaces the hero's weapon with
it. In the bind pose it sits at the hero's feet; the animations put it in the hand.

**Hide a covered part.** A hand that pokes through a long sleeve, a body under armour: select its bone on the fit
skeleton and click *Delete the selected bones' faces*. Bones added for physics are left alone, so a cuff hanging
from that hand stays.

Then clean up (they work on the active mesh: the selected vertices in Edit / Weight Paint mode, else all of them):

| Button | Does |
|---|---|
| **REB** | Make the current pose the new bind pose, keeping the weights. |
| **PAINT** | Switches to Weight Paint mode. |
| **MIR** | Mirror weights from one side to the other. |
| **SMTH** | Smooth the weights. |
| **PRUN** | Remove tiny leftover weights. The game allows max 4 bones per vertex, and this keeps you under that. |
| **HAM** | Fix odd vertices using their neighbours. |
| **COPY / PASTE** | Copy weights from some vertices and paste them onto others. |

### 5. Animations

Click refresh to list every animation the hero has in the game (often 300 or more), search for one (`run`, `idle`,
`melee`, `ability`…), pick it and click **Load & play**. The first time a clip is used it's pulled from the game.
The first refresh also checks which clips can play (a few seconds) and hides the ones that only drive effects or
other clips. A clip that still won't play leaves the list when you try it.

- **Rotation only** keeps your model's own proportions: this is what you'll see in Deadlock with *Keep the
  model's proportions* ticked.
- **Game-accurate** shows the model at the hero's bone lengths: what you'll see with that option unticked.

Tagged hair chains swing during Blender clip playback using a damped spring. Other cloth and collisions
use Deadlock's runtime solver and must be checked in game.

**Change an animation.** Load one in *Game-accurate* mode, change the poses, pick it in the list and click **Replace in
game**: Build puts your version in the mod. It keeps the game's length and timing (a longer or shorter animation is
stretched to fit). Feet and hands stay where you put them. Footstep sounds go silent in a replaced animation, and
animations layered on top of others (flinches, aiming) can't be replaced.

> Heroes often have several versions of a move: `weapon_run_n` is the run while fighting, `out_of_combat_run_n` the one
> you see the rest of the time. Change both.

**Use an animation made for your model.** Pick the animation to replace, click **Use my animation** and choose a file
with your model's skeleton (`.fbx`, `.glb` or `.blend`). For menus, tick *Keep its own length* first, and use *Loop
smoothly*, *Turn* and *Speed* in the file window to make it fit the screen.

When you're done, click **POSE** to snap back to the starting pose.

### 6. Check & UVs

- **VALID** catches the stuff that would break the mod: missing or renamed bones, too many bones on a vertex,
  missing UVs or materials, and so on. Pick a line and click **Select** to see exactly where it is.
- **UV CHECK** lists UV and texture problems: missing UVs, squashed or flipped UVs, overlaps, missing textures.
- **UV Editor**, **Snapshot** (saves the UV layout as PNGs to paint over) and **Checker** (a checker pattern so
  stretched UVs jump out; click again to turn it off).

- **Preview Deadlock shaders** renders the selected meshes in their current pose from the viewport angle.
  With an empty mesh selection it uses the bound swap or custom model. Orbit the view or change a setting
  under **Material Properties → Source2 (Deadlock look)** and run it again to compare. The studio render
  builds its EEVEE material directly from Blender nodes. For imported heroes, click **Hero textures** first
  to load their stock shadow tint, ambient occlusion, roughness, metalness, rim and emission maps where
  available. Re-import older hero meshes to include their painted vertex colors. Custom materials
  use the build's texture inputs and material settings.
  The preview opens in the Image Editor. Press **Shift+F5** over the image
  to return to the 3D View. Deadlock runs the compiled
  shader with its own map lighting, outlines and status effects, so check the final appearance in-game.

Warnings are things to look at, not always things to fix.

**How each material looks in Deadlock** is set in **Properties → Material → Source2**: transparency (cut-outs for
hair, lace…), double-sided, roughness, metal, outline colour and strength, rim light and a glow mask. Each Blender
material becomes one in-game material, using the image plugged into its **Base Color** (and a normal map if you have one).

### 7. Build and play

1. Give your mod a name.
2. Click refresh to list the hero's parts and tick the ones to replace: usually the body, clothes and heads. Leave
   ability props unticked so the hero keeps them. The weapon is ticked for you when you gave the model its own
   weapon, otherwise the hero keeps theirs.
3. Leave **Install into Deadlock** ticked.
4. Want the files too? Pick a folder in **Save files to**. Build then also writes `<hero>_<mod>/content` (the
   `.vmdl`, `.dmx` meshes, `.vmat` materials and textures, to open in ModelDoc) and `<hero>_<mod>/game` (the
   compiled `.vmdl_c`, `.vmat_c` and `.vtex_c`).
5. Click **BUILD**.

It handles all the boring stuff: textures, materials, the model, and packing it into a mod file in your Deadlock
addons folder. The hero keeps all their animations, abilities, hitboxes and effects.

Start Deadlock, pick the hero, and there's your model.

**Installed mods** lists the mods in your Deadlock folder and removes the ones made with Source2 Tools. It never
touches or overwrites anyone else's mods.

> **First build, heads-up:** Deadlock needs a small setting to load mods. If you already use a mod manager it's
> done already. If not, Build sets it up for you (and keeps a backup).

**Parts that show and hide.** Deadlock switches some parts of a hero on and off: a bow being reloaded, a bag, a
second head. Select meshes of your model and open **Selected shows** to make them appear only together with one of
those parts. Which parts there are depends on the hero.

**Before you play.** Build tries your model on the hero's standing animation and looks over the animations you replaced.
It tells you when the character lies down, faces the wrong way, tears apart, isn't bound somewhere or has one bone for
all fingers. The mod is still built: have a look at what it says.

---

## Tips

- **Size matters.** Keep your model close to the hero's height (the default import does this for you).
- **Check elbows and knees first.** Most problems show up there. Play a run and a melee clip in **Animations**.
- **Max 4 bones per vertex.** **PRUN** sorts it out, and Build does it for you anyway.
- **Something went wrong?** Read the message at the bottom of the window. The full details are in
  *Window → Toggle System Console*, so copy that when asking for help.

## Known limitations

- Some animations are "layers" that sit on top of others in game. In the preview they play on their own, so they can look a bit odd.
- Auto-weights are only a starting point. Expect to paint a bit.
- With *Keep the model's proportions*, feet and hands can end up slightly off the ground or the weapon when your model's limbs are much longer or shorter than the hero's. Pick a hero whose build is close to your model's for the best look.
- Cloth chains hang from single bones, so a part driven by one bone (a stiff cuff, a hat feather) swings as one piece.
- Windows only (the game tools are Windows programs).

Source2Viewer-CLI (MIT) is bundled for extracting heroes and animations. The add-on is GPL-3.0-or-later, as
Blender extensions require.
