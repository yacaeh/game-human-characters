# game-human-characters

A Claude Code skill (and the scripts behind it) for making game-ready human NPCs from open tools:

- **Humanoit roster**: one JSON file gives you many distinct people, each as a civilian and as a turned zombie, with your animation clips retargeted onto them.
- **GNM face on a Tripo body**: Google's GNM head, fitted to five reference views, replaces the face of an AI-generated body. 50 expression shape keys, 4K face texture, about 8 minutes per character on a MacBook (M4 Max).
- **Mesh2Hair hair**: hair that Tripo baked into the head comes back out as strands, with a spring flutter and a hair-card GLB for the game.

![Left: Tripo only. Right: GNM face and Mesh2Hair strands, same run clip and camera.](docs/tripo-vs-mesh2hair.jpg)

Made for NEGATIVE, a fixed-camera zombie game where every room is one photo.

## Install as a skill

```bash
git clone https://github.com/yacaeh/game-human-characters ~/.claude/skills/game-human-characters
```

Then ask Claude Code for game characters, a crowd of NPCs, faces with expressions on Tripo bodies, or moving hair. The steps, script arguments and known weak spots are in [SKILL.md](SKILL.md).

## Requirements

Blender 5.2, Python 3 (numpy, OpenCV), Node 22+, bun, and the upstream tools: [Humanoit](https://github.com/azakhary/humanoit), [GNM](https://github.com/google/GNM), [mesh-2-hair](https://github.com/vibegameengine/mesh-2-hair), MediaPipe. They are not included here.

## Licenses

The scripts here are MIT. The tools they drive have their own terms, and Humanoit exports contain MetaHuman data under the Unreal Engine EULA. See [LICENSES.md](LICENSES.md) before shipping anything.

## Credits

Humanoit by Avetis Zakharyan (@azakhary). GNM Head by Erroll Wood (@errollw) and the team at Google. mesh-2-hair by vibegameengine (shared by @ptb_games). The guide-curve flutter follows @MJV3D's setup.
