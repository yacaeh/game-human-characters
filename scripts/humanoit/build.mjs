// Retarget the game's clips onto every exported Humanoit character and write game-ready GLBs with previews.
// node build.mjs <raw dir> <dest dir> [--wait] [--jobs 5] [--only id,id]
import {spawn} from 'node:child_process'
import {readFileSync, writeFileSync, existsSync, mkdirSync, copyFileSync, rmSync, readdirSync} from 'node:fs'
import {join, dirname} from 'node:path'
import {fileURLToPath} from 'node:url'
const here = dirname(fileURLToPath(import.meta.url)), root = process.env.ASSET_ROOT || join(here, '../../..')   // ASSET_ROOT: your project root (clip sources live under it)
const [raw, dest, ...rest] = process.argv.slice(2)
const flag = k => { const i = rest.indexOf(k); return i < 0 ? null : (rest[i + 1] ?? true) }
const jobs = Number(flag('--jobs') || 2), wait = rest.includes('--wait'), only = flag('--only')   // each job is one Blender; more than 2 overloads the shared Mac
const BLENDER = process.env.BLENDER || '/Applications/Blender-5.2.app/Contents/MacOS/Blender'
const roster = JSON.parse(readFileSync(join(here, 'roster.json'), 'utf8')).characters
const chars = join(root, '03_model3d_materials/characters'), cine = join(root, '03_model3d_materials/commuters_v2')
const src = (dir, name) => join(dir, name, name + '.glb')
// clips.json next to this file (same shape: {"civ_m": [[name, glbPath, actionIndex], ...], "civ_f": ..., "zom_m": ..., "zom_f": ...}) replaces the defaults below
const CLIPS = existsSync(join(here, 'clips.json')) ? JSON.parse(readFileSync(join(here, 'clips.json'), 'utf8')) : {
  civ_m: [['idle', src(chars, 'pax_office_m'), 0], ['walk', src(chars, 'pax_office_m'), 1], ['run', src(chars, 'pax_office_m'), 2], ['fall', src(chars, 'pax_office_m'), 3], ['hit_to_body_01', src(chars, 'pax_office_m'), 4], ['frightened', src(cine, 'cine_commuter'), 5]],
  civ_f: [['idle', src(chars, 'pax_office_f'), 0], ['walk', src(chars, 'pax_office_f'), 1], ['run', src(chars, 'pax_office_f'), 2], ['fall', src(chars, 'pax_office_f'), 3], ['hit_to_body_01', src(chars, 'pax_office_f'), 4], ['frightened', src(cine, 'cine_aunt'), 5]],
  zom_m: ['shamble', 'claw', 'sprint', 'idle', 'hurt', 'fall', 'hit_to_head', 'hit_to_body_01'].map((n, i) => [n, src(chars, 'zombie_m'), i]),
  zom_f: ['shamble', 'claw', 'sprint', 'idle', 'hurt', 'fall', 'hit_to_head', 'hit_to_body_01'].map((n, i) => [n, src(chars, 'zombie_padded_f'), i])
}
const run = (cmd, args) => new Promise(res => { let out = ''; const p = spawn(cmd, args); p.stdout.on('data', d => out += d); p.stderr.on('data', d => out += d); p.on('close', code => res({code, out})) })
const tasks = []
roster.forEach((c, i) => { if (only && !only.split(',').includes(c.id)) return
  tasks.push({c, name: 'civ_' + c.id, glb: join(raw, c.id + '.glb'), clips: CLIPS['civ_' + c.sex], zombie: null})
  tasks.push({c, name: 'zom_' + c.id, glb: join(raw, c.id + '_z.glb'), clips: CLIPS['zom_' + c.sex], zombie: String(i * 7 + 3)}) })
async function one(t){
  const dir = join(dest, t.name), tmp = join(raw, '_prev_' + t.name), out = join(dir, t.name + '.glb')
  if (existsSync(out) && existsSync(join(dir, 'reel.mp4')) && !rest.includes('--force')) return 'skip'
  mkdirSync(dir, {recursive: true}); rmSync(tmp, {recursive: true, force: true})
  const args = ['-b', '--factory-startup', '-P', join(here, 'retarget.py'), '--', '--char', t.glb, '--out', out, '--clips', t.clips.map(([n, f, i]) => n + '=' + f + '#' + i).join(','), '--preview', tmp, '--decimate', '0.32', '--tex', '1024']
  if (t.zombie) args.push('--zombie', t.zombie)
  const r = await run(BLENDER, args)
  writeFileSync(join(dir, 'build.log'), r.out.split('\n').filter(l => /CLIP|YAW|WROTE|DECIM|BLOODY|FLATT|BAKE|bake skip|TIDY|TARGET|MISSING|Error|Traceback|rror:/.test(l)).join('\n'))
  if (!existsSync(out)) return 'FAILED blender'
  const [a, b] = t.zombie ? ['shamble', 'claw'] : ['walk', 'frightened']
  await run('ffmpeg', ['-y', '-loglevel', 'error', '-i', join(tmp, 'rest.png'), '-i', join(tmp, 'face.png'), '-i', join(tmp, 'clip_' + a + '.png'), '-i', join(tmp, 'clip_' + b + '.png'),
    '-filter_complex', '[0][1][2][3]hstack=4', join(dir, 'sheet.png')])
  await run('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', '10', '-i', join(tmp, 'reel_%04d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', join(dir, 'reel.mp4')])
  const recipe = JSON.parse(readFileSync(join(raw, t.c.id + '.recipe.json'), 'utf8'))
  if (!t.zombie) delete recipe.turned
  writeFileSync(join(dir, 'recipe.json'), JSON.stringify({name: t.name, kind: t.zombie ? 'zombie' : 'civilian', made_with: 'Humanoit (github.com/azakhary/humanoit), Game-ready GLB, MetaHuman body and face data under the Unreal Engine EULA', ...recipe, blood_seed: t.zombie}, null, 1))
  writeFileSync(join(dir, 'clips.json'), JSON.stringify({rig: 'Humanoit game rig, 52 joints, Mixamo names without the colon (mixamorigHips)', order: t.clips.map(c => c[0]),
    clips: t.clips.map(([name, file, index]) => ({name, retargeted_from: file.replace(root + '/', ''), source_index: index}))}, null, 1))
  rmSync(tmp, {recursive: true, force: true})
  return 'ok'
}
const done = new Set(), results = {}
async function worker(){
  for (;;) {
    const t = tasks.find(t => !done.has(t.name) && existsSync(t.glb) && existsSync(join(raw, t.c.id + '.recipe.json')))
    if (!t) { const left = tasks.filter(t => !done.has(t.name)); if (!left.length || !wait || existsSync(join(raw, '_gen.done'))) { if (!tasks.some(t => !done.has(t.name) && existsSync(t.glb))) return } await new Promise(r => setTimeout(r, 5000)); continue }
    done.add(t.name); const t0 = Date.now()
    results[t.name] = await one(t).catch(e => 'FAILED ' + e.message)
    console.log(t.name, results[t.name], Math.round((Date.now() - t0) / 1000) + 's')
  }
}
await Promise.all(Array.from({length: jobs}, worker))
console.log('MISSING RAW', tasks.filter(t => !done.has(t.name)).map(t => t.name).join(' '))
