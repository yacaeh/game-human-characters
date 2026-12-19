// Drive the local Humanoit editor to build each roster character and export its Game-ready GLB.
// node gen.mjs <humanoit checkout> <out dir> [id,id,...]   (editor at http://localhost:5848/editor, Companion running)
import {createRequire} from 'node:module'
import {readFileSync, mkdirSync, writeFileSync, existsSync} from 'node:fs'
import {join, dirname} from 'node:path'
import {fileURLToPath} from 'node:url'
const [checkout, outDir, only] = process.argv.slice(2)
const {chromium} = createRequire(join(checkout, 'package.json'))('playwright-core')
const here = dirname(fileURLToPath(import.meta.url))
const roster = JSON.parse(readFileSync(join(here, 'roster.json'), 'utf8')).characters.filter(c => !only || only.split(',').includes(c.id))
mkdirSync(outDir, {recursive: true})

import {recipe} from './recipe.mjs'
// Dead, cyanotic skin from the editor's own pigment model; blood and grime are added in Blender.
const TURNED = {skinOxygen:4,skinBlood:16,skinMottle:100,skinSaturation:58,skinFlush:0,skinJoint:80,skinEye:100,skinShadow:85,skinPatchTone:55,skinPatchSize:22,skinWarmth:-25,
  eyeVeins:100,eyeVesselReach:100,eyeColor:'#a9aa9c',eyePupil:14,eyeWetness:20,lipColor:'#4e3b47',lipLowerColor:'#4e3b47',lipTint:60,lipGloss:0,nailColor:'#6c6470',nailTint:70}

const browser = await chromium.launchPersistentContext(join(dirname(outDir), 'hum_profile'), {channel:'chrome', headless:true, viewport:{width:1440,height:900}, acceptDownloads:true})
const page = browser.pages()[0] || await browser.newPage()
page.setDefaultTimeout(120000)
page.on('pageerror', e => console.log('  PAGEERR', e.message.slice(0, 200)))
const ready = () => page.waitForFunction(() => window.forma && !forma.loading && document.documentElement.dataset.ready === 'true', null, {timeout: 240000})
const settle = async (ms = 2500) => { await page.waitForTimeout(ms); await ready() }
const tab = async name => { await page.getByRole('button', {name, exact: true}).first().click(); await page.waitForTimeout(700) }
async function exportGame(file){
  await page.evaluate(() => { forma.resolution = 1024 })
  await page.getByRole('button', {name: 'Export', exact: true}).click(); await page.waitForTimeout(800)
  const download = page.waitForEvent('download', {timeout: 600000})
  await page.getByText('Game-ready GLB', {exact: true}).click()
  await page.waitForTimeout(1200)
  const agree = page.getByRole('button', {name: 'I agree and download'})
  if (await agree.count()) await agree.click()
  await (await download).saveAs(file)
  await settle(1500)
}
const log = []
for (const c of roster) {
  const t0 = Date.now(), rec = recipe(c), entry = {id: c.id, errors: []}
  try {
    if (existsSync(join(outDir, c.id + '_z.glb')) && existsSync(join(outDir, c.id + '.glb'))) { console.log('skip', c.id); continue }
    await page.goto('http://localhost:5848/editor?qa=1'); await ready(); await settle(1500)
    await page.evaluate(({rec, c}) => forma.edit(s => {
      s.name = c.id; s.wardrobe.items = []; s.wardrobe.selected = null
      Object.assign(s.targets, rec.targets); Object.assign(s.head.values, rec.values); Object.assign(s.head, rec.head); Object.assign(s.look, rec.look)
      s.look.hair = c.hair === 'studio' ? 'none' : c.hair; s.look.showHair = true
    }, 'commit', {measure: true}), {rec, c})
    await settle(5000)
    if (c.hair === 'studio') {
      await tab('Hair')
      await page.getByText(/Shadow Blonde/).first().click(); await settle(6000)
      await page.evaluate(col => forma.edit(s => { s.look.hairColor = col; s.look.showHair = true }, 'commit', {panel: true}), c.hairColor)
      await settle(3000)
    }
    await tab('Clothing')
    for (const g of c.wear) {
      // an add sometimes does not register (the panel is still switching), so count the wardrobe and retry
      for (let attempt = 0; attempt < 3; attempt++) {
        const before = await page.evaluate(() => forma.s.wardrobe.items.length)
        try {
          await page.getByText('Library', {exact: true}).first().click(); await page.waitForTimeout(900 + attempt * 800)
          await page.getByRole('button', {name: 'Add ' + g, exact: true}).click({timeout: 15000}); await settle(3500)
        } catch (e) { if (attempt === 2) entry.errors.push('add ' + g + ': ' + e.message.split('\n')[0].slice(0, 90)) }
        if (await page.evaluate(() => forma.s.wardrobe.items.length) > before) break
        if (attempt === 2) entry.errors.push('not added: ' + g)
      }
    }
    await page.evaluate(dye => forma.edit(s => {
      const lum = h => { const n = parseInt(h.slice(1), 16); return (.299 * (n >> 16) + .587 * (n >> 8 & 255) + .114 * (n & 255)) / 255 }
      for (const item of s.wardrobe.items) {
        const to = dye[item.type] || dye[item.preset]; if (!to) continue
        const base = Math.max(lum(item.regions.whole?.material?.color || '#808080'), .04)
        for (const [key, region] of Object.entries(item.regions)) {
          if (!region.material?.color || /hardware|snap|cord|stitch|buckle|metal|zip|eyelet|sole|lace|button|rivet|label|print|graphic/i.test(key)) continue
          const k = Math.max(.6, Math.min(1.35, lum(region.material.color) / base)), n = parseInt(to.slice(1), 16)
          region.material.color = '#' + [n >> 16, n >> 8 & 255, n & 255].map(v => Math.max(0, Math.min(255, Math.round(v * k))).toString(16).padStart(2, '0')).join('')
        }
      }
    }, 'commit', {panel: true}), c.dye || {})
    await settle(4000)
    entry.wardrobe = await page.evaluate(() => forma.s.wardrobe.items.map(i => i.type + ':' + (i.regions.whole?.material?.color || '')))
    entry.stature = await page.evaluate(() => forma.model.stature)
    await tab('Body'); await page.waitForTimeout(1200)
    await page.locator('.canvas-host canvas').first().screenshot({path: join(outDir, c.id + '.png')})
    await exportGame(join(outDir, c.id + '.glb'))
    await page.evaluate(turned => forma.edit(s => { Object.assign(s.look, turned) }, 'commit', {panel: true}), TURNED)
    await settle(4000)
    await page.locator('.canvas-host canvas').first().screenshot({path: join(outDir, c.id + '_z.png')})
    await exportGame(join(outDir, c.id + '_z.glb'))
  } catch (e) { entry.errors.push('fatal: ' + e.message.split('\n')[0].slice(0, 160)) }
  entry.recipe = rec; entry.seconds = Math.round((Date.now() - t0) / 1000); log.push(entry)
  writeFileSync(join(outDir, c.id + '.recipe.json'), JSON.stringify({...c, ...rec, turned: TURNED, built: entry.wardrobe, stature: entry.stature, errors: entry.errors}, null, 1))
  console.log(c.id, entry.seconds + 's', JSON.stringify(entry.wardrobe), entry.errors.join(' | '))
}
await browser.close()
