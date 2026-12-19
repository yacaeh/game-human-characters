---
name: game-human-characters
description: Make game-ready human NPCs (civilians and zombies) from open tools. Humanoit builds a roster of distinct people from one JSON file; Google's GNM head replaces the face of an AI-generated (Tripo) body with a rigged, expressive face fitted to reference views; Mesh2Hair turns hair baked into the mesh into strands that can move. Use when a game needs many different people, faces that can make expressions on AI-made bodies, or separate moving hair. Also covers the license of each output.
---

# Game human characters: Humanoit, GNM and Mesh2Hair

Three routes that can be used on their own or together. All of it ran on one MacBook Pro (M4 Max) with Blender 5.2; no cloud GPU. Tripo itself is a cloud service.

| Route | Input | Output | Time |
|---|---|---|---|
| A. Humanoit roster | `roster.json` (one entry per person) | rigged GLB per person, as a civilian and as a turned zombie, with your animation clips | minutes per person |
| B. GNM face on a Tripo body | rigged Tripo body + 5 reference views of the face | same body with a fitted GNM head: 50 expression shape keys, 4K face texture | about 8 min per character (automatic chain, M4 Max) |
| C. Mesh2Hair hair | Tripo body with baked hair | strand groom, flutter preview, hair-card GLB with spring chains | minutes per character |

Read the license section before you ship anything. The routes have different terms.

## Requirements

- Blender 5.2 (`BL` below), Python 3 with numpy and OpenCV, Node 22+, bun.
- Route A: a local checkout of [Humanoit](https://github.com/azakhary/humanoit) with its editor and Companion running (`http://localhost:5848/editor`), and `playwright-core` installed in that checkout.
- Route B: the [GNM](https://github.com/google/GNM) Python package (`pip install "google-gnm[predict-all] @ git+https://github.com/google/GNM.git"`), `etils`, MediaPipe (face landmarker and multiclass segmenter models).
- Route C: a checkout of [mesh-2-hair](https://github.com/vibegameengine/mesh-2-hair) with `bun add three@0.187.0 --ignore-scripts` inside it.
- The rigs here use Mixamo bone names (`mixamorig:Hips` …).

## Route A: a roster of people with Humanoit

This is where the variations come from. Humanoit has one base face and its 36 face sliders are weak at 1x, so `scripts/humanoit/recipe.mjs` builds each face from a named skull shape (long, round, square, heart, bony, soft, oval …) plus two feature traits, pushes them with `head.globalDelta`, and picks a skin-relief variant for age. Body targets: height (cm), fat, masculine/feminine, muscularity.

1. Write the roster. Each entry in `scripts/humanoit/roster.json`:
   `{"id": "k_m_office", "label": "...", "sex": "m", "origin": "korean", "age": 38, "h": 174, "fat": 0.6, "musc": -0.2, "masc": 0.4, "hair": "...", "hairColor": "#14100e", "wear": ["..."], "dye": {"...": "#..."}, "face": ["round", "bignose", "thinlip"]}`
   Garment and hair names must match what your Humanoit build offers.
2. Generate: `node scripts/humanoit/gen.mjs <humanoit checkout> <raw dir> [id,id,...]`
   Drives the local editor, builds each person, exports the "Game-ready GLB" twice: `<id>.glb` (civilian) and `<id>_z.glb` (turned), plus a screenshot and `<id>.recipe.json`.
3. Point the clips at your animations: copy `clips.example.json` to `clips.json` (`[clipName, glbPath, actionIndex]` per clip, for civ_m / civ_f / zom_m / zom_f).
4. Build: `BLENDER=<path to Blender> node scripts/humanoit/build.mjs <raw dir> <dest dir> [--jobs 2] [--only id,id]`
   Runs `retarget.py` per character: copies the clips onto the Humanoit rig (world-space rotation deltas after aligning rest poses), removes skin under clothing, flattens tiled weave textures, decimates, and for zombies adds blood as vertex colour from a seed. Writes the GLB, previews and `recipe.json` per character. Each job is one Blender; more than 2 at once overloads a laptop.

## Route B: GNM face on a Tripo body

Use when the body and clothes are good but the face has no expressions. The fitted GNM head is pinned onto the Tripo surface with a 16 mm band; Tripo faces under it are deleted.

References: five views of the face (front, two 3/4, two profiles). Use generated, fictional faces, never photos of real people. `prep_refs.py <hidir> <refs> <refs_hi>` cuts turnaround sheets into the five views (1376x1536, and 2x for the high-res bake).

Order (each script prints its usage in its header comment):

1. `fit.py <refs> <fit.npz>`: GNM `FirstOrderFitter` on MediaPipe landmarks over the five views gives one identity plus per-view expression and pose (landmark error was 2.3–3.9 px per view).
2. `morphs.py <fit.npz> <out>`: 68 OpenXR expressions; 50 become shape keys. GNM has no jaw joint, so teeth, gums and tongue move rigidly with the jaw expressions.
3. `BL -b -P ao.py -- gnm_head.npz ao.npy`, then `bake.py <fit> <out> [skin px] ... [hidir] [hiscale]`: project the views into GNM UV at 4096 px with visibility and view weighting.
4. `BL -b -P tri_views.py -- body.glb out` and `embed.py ...`: landmarks on the Tripo head renders and on the references, for alignment.
5. `BL -b -P assemble2.py -- body.glb gnm_head.npz lmk.json cams.json texdir out.glb [options]`: Umeyama alignment on 304 landmarks, band pinning, Tripo face removal. Options that worked: `--earplane -40 --neck 12 --ears 1 --push 0 --openlips 0 --fixscale 1.04 --scalp 1 --hairnpz hair_scalp.npz --hairreach 90 --facefront 10` (`--scalp 1`: GNM becomes the whole head and the Tripo hair shell is removed; `--facefront` removes old Tripo lips and nostrils that poke through, and must run last).
6. Head and neck texture: `BL -b -P headuv.py -- body.glb outdir`, `reproject.py ...`, `photocams.py fit.npz gnm_head.npz cams.json` (one camera per reference view that re-shoots it pixel for pixel; use these to check every look decision).
7. Tone and seams: `blend_tex.py band skin_in outdir atlases...` (Lab shift of the Tripo skin toward the face), then `membtex.py`, `nosetex.py`, `hair/scalpdark.py`, `relink.py`, `maps.py gnm_head.npz skin_final.png outdir` (roughness and detail normal).
8. Hair for renders: `hair/seg.py` (MediaPipe hair masks per view), `hair/hairfit.py` (coverage and visual-hull thickness on the scalp), `hair/hairstat.py` (hair colour from the photos), `hair/hair_lib.py` (Blender `hair_curves`, guides plus clumped children).
9. Look and demo: `BL -b -P lookdev.py -- model.glb outprefix texdir 0,35,90`, `BL -b -P face_demo.py -- model.glb outdir` (blink, talk, smile, angry, zombie snarl over the idle clip).
10. Game file: `BL -b -P gameglb.py -- in out`: one skinned mesh, one material, one 4096 atlas, the 50 keys as sparse morph targets, the clips; strand hair becomes an opaque shell with the strands baked onto it. `gamelook.py` previews it with plain PBR.

Extras for some faces: `deglass.py` + `glasses_measure.py` + `glasses.py --build` (glasses removed from the references, then rebuilt in GNM space at the measured size); `desock.py` (pushes the GNM mouth interior back under the skin for narrow mouths).

## Route C: Mesh2Hair strands and flutter

Tripo bakes hair into the head. Mesh2Hair pulls it back out as a strand groom.

1. Rest-pose body: `BL -b -P scripts/mesh2hair/rest_plain.py -- body.glb W/<id>_plain.glb`
2. Chroma-keyed bust (hair keeps its texture, the rest is pure green): `python3 scripts/mesh2hair/prep_key.py W/<id>_plain.glb W/<id> 80 0.26` (hair luminance ceiling; head line as a fraction of body height. Raising them starts catching dark collars.)
3. Groom, headless: `bun run scripts/mesh2hair/run_m2h.ts <mesh-2-hair>/plugin-mesh2hair/src W/<id> W/<id> 300 shortMedium`
   Import three through the plugin's own resolution; two copies of three make `instanceof Mesh` fail and you get 0 triangles.
4. Seat it on the head and render stills: `BL -b -P scripts/mesh2hair/m2h_view2.py -- <id>.glb W/<id>_strands_pos.f32 W/<id>_strands.json W/<id>_norm.json W/<id>_fit 0,35,90,145 1 1`
5. Flutter preview: `BL -b -P scripts/mesh2hair/hair_flutter.py -- <id>.glb W/<id>_fit_strands_body.npy W/<id>_strands.json W/flut run 72 1.0 35 1`
   Guide strands run a verlet sim in the head's moving frame (carry head motion, damp relative velocity, inertial kick, shape memory stiff at the root and loose at the tip, fixed lengths, head collision). Render strands follow their 3 nearest guides.
6. Game hair: `BL -b -P scripts/mesh2hair/hair_cards_glb.py -- body.glb W/<id>_fit_strands_body.npy <id>_hair.glb [--chains 36] [--nj 3]` writes hair cards plus `<id>_hair.springs.json` (spring chains for the engine). For long baked hair, first cut it with `strip_hair.py -- body.glb stripped.glb --lum 60 --below 0.3 --off 2.6`.

Failures seen on the way: the raw Tripo GLB has unit height and a different frame than the rigged body (use the rest-pose rigged body and force `shortMedium`); a looser hair mask catches dark collars.

## Known weak spots

- Strand hair is render-only; games need cards or a shell. The shell reads like a smooth cap up close.
- The Mesh2Hair groom can leave a bare parting and a reddish tint; check it from the side and back.
- A small dark sliver at a mouth corner in a wide smile; small shards on narrow mouths.
- Jagged collar flaps where Tripo head faces were removed, visible in 3/4 and side views.

## Licenses (check before shipping)

| Part | Code | Output |
|---|---|---|
| Humanoit | MIT | Body, face, rig and skin come from Epic's MetaHuman data (downloaded by Humanoit's Companion): the Unreal Engine EULA applies, not MIT |
| Google GNM | Apache-2.0 | Apache-2.0 (code and model); no extra terms on fitted heads |
| mesh-2-hair | MIT | no extra terms |
| MediaPipe | Apache-2.0 | no extra terms |
| Tripo | service | follow Tripo's terms for your plan |
| These scripts | MIT (LICENSE) | |

Reference faces: generated, fictional people only.

## Credits

Humanoit by Avetis Zakharyan (@azakhary). GNM Head by Erroll Wood (@errollw) and the team at Google. mesh-2-hair by vibegameengine (shared on X by @ptb_games). The guide-curve flutter follows @MJV3D's setup. Built for NEGATIVE, a fixed-camera zombie game.
