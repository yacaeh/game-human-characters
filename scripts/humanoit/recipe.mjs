// Face, skin and body recipe for one roster character. Shared by gen.mjs and the face test sheet.
// Humanoit has one base face. Its 36 sliders are weak at 1x, so every face is a named skull shape plus two
// feature traits, pushed with head.globalDelta, and a skin-relief variant (head.hfVariant) for age and texture.
export function rng(seed){ let h = 2166136261; for (const ch of seed) h = Math.imul(h ^ ch.charCodeAt(0), 16777619); return () => { h += 0x6D2B79F5; let t = h; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296 } }
export const FACE = ['faceWidth','forehead','temples','skullDepth','browHeight','browArch','browDepth','eyeSize','eyeSpace','eyeHeight','eyeDepth','eyeTilt','eyeOpen','eyeWidth','bridge','noseWidth','noseLength','noseDepth','tipAngle','cheekbone','cheekHeight','cheekVolume','mouthWidth','mouthHeight','mouthDepth','upperLip','lowerLip','cornerLift','jawWidth','jawHeight','chinLength','chinDepth','chinWidth','earSize','earHeight','earAngle']
export const SHAPE = {
  long: {faceWidth:-45, jawHeight:45, chinLength:55, noseLength:45, forehead:30, cheekVolume:-45, jawWidth:-10},
  round: {faceWidth:55, cheekVolume:60, jawWidth:40, chinLength:-40, chinWidth:35, noseLength:-25, noseWidth:25},
  square: {jawWidth:70, chinWidth:65, jawHeight:-25, cheekbone:40, faceWidth:25, chinLength:10},
  heart: {faceWidth:10, cheekbone:60, cheekVolume:-40, jawWidth:-60, chinWidth:-55, chinLength:30},
  bony: {cheekbone:70, cheekVolume:-65, temples:-40, eyeDepth:40, browDepth:30, jawWidth:10},
  soft: {cheekVolume:50, eyeSize:35, noseLength:-35, bridge:-30, chinLength:-35, upperLip:30, lowerLip:35},
  oval: {faceWidth:-15, chinLength:15, cheekbone:15},
  heavybrow: {browDepth:70, browHeight:-55, eyeDepth:45, eyeSize:-35, noseWidth:30, bridge:25},
  bignose: {noseLength:55, noseDepth:55, noseWidth:35, bridge:45, tipAngle:-30},
  flatnose: {bridge:-60, noseDepth:-50, noseWidth:40, noseLength:-25, tipAngle:30},
  smalleye: {eyeSize:-55, eyeOpen:-50, eyeSpace:30, eyeTilt:30},
  bigeye: {eyeSize:50, eyeOpen:40, eyeSpace:-15, browHeight:30},
  droopeye: {eyeTilt:-55, eyeOpen:-30, browArch:-40, cornerLift:-25},
  widemouth: {mouthWidth:55, upperLip:25, lowerLip:35, cornerLift:20},
  thinlip: {upperLip:-60, lowerLip:-45, mouthWidth:-25, cornerLift:-30},
  fulllip: {upperLip:55, lowerLip:60, mouthDepth:25},
  bigear: {earSize:60, earAngle:60},
  weakchin: {chinDepth:-60, chinLength:-45, jawHeight:-30},
  strongchin: {chinDepth:55, chinLength:40, chinWidth:35}
}
export const ORIGIN = {
  korean: {face:{eyeOpen:-12,eyeTilt:10,bridge:-20,noseDepth:-12,cheekbone:10,browDepth:-12,eyeDepth:-18}, skins:['#e6bfa6','#dfb598','#e9c6ae','#d6a98a','#e2b99c','#cf9f80','#edcdb8'], look:{skinMelanin:6,skinOlive:18,eyeColor:'#3a2418'}},
  sea: {face:{eyeOpen:-8,bridge:-30,noseWidth:28,noseDepth:-15,cheekbone:15,upperLip:15,lowerLip:15,eyeDepth:-15}, skins:['#b98a66'], look:{skinMelanin:34,skinOlive:25,eyeColor:'#2c1a10'}},
  south_asian: {face:{bridge:10,noseLength:15,noseWidth:10,eyeSize:12,upperLip:10,lowerLip:12,browDepth:5}, skins:['#a9795a'], look:{skinMelanin:42,skinOlive:15,eyeColor:'#2a180f'}},
  white: {face:{bridge:26,noseDepth:26,eyeDepth:20,browDepth:14,noseWidth:-10,cheekbone:-5,upperLip:-12}, skins:['#ecc8b6'], look:{skinMelanin:0,skinPheo:22,eyeColor:'#5f7f96',skinFreckles:22}},
  black: {face:{noseWidth:46,bridge:-12,upperLip:38,lowerLip:40,mouthWidth:12,mouthDepth:18,browDepth:8,jawWidth:6}, skins:['#8f5f42'], look:{skinMelanin:52,skinPheo:10,eyeColor:'#24140c'}}
}
export const MALE = {jawWidth:24,chinWidth:20,chinLength:8,browDepth:24,browHeight:-14,eyeSize:-10,noseWidth:12,noseLength:6,upperLip:-22,lowerLip:-16,cheekVolume:-10}
export function recipe(c){
  const r = rng(c.id), o = ORIGIN[c.origin], values = {}
  const parts = (c.face || ['oval']).map(n => { if (!SHAPE[n]) throw new Error('unknown face part ' + n); return SHAPE[n] })
  for (const k of FACE) values[k] = Math.round((r() * 2 - 1) * 14 + parts.reduce((a, p) => a + (p[k] || 0), 0) + (o.face[k] || 0) + (c.sex === 'm' ? (MALE[k] || 0) : 0))
  const old = Math.max(0, (c.age - 45) / 30)
  if (old) { values.cheekVolume -= Math.round(30 * old); values.cornerLift = (values.cornerLift || 0) - Math.round(25 * old); values.upperLip -= Math.round(20 * old); values.eyeOpen -= Math.round(12 * old) }
  if (c.age < 19) { values.cheekVolume += 15; values.jawWidth -= 12; values.chinLength -= 8 }
  for (const k of FACE) values[k] = Math.max(-100, Math.min(100, values[k]))
  const head = {globalDelta: c.push ?? (c.sex === 'm' ? 1.75 : 1.5), hfVariant: c.relief ?? (1 + Math.floor(r() * 150)), hfStrength: +(c.age < 30 ? .35 : c.age < 45 ? .8 : 1.2 + old * 1.2).toFixed(2)}   // relief variants carry wrinkles: keep them faint on the young}
  const look = {skin: c.skin || o.skins[Math.floor(r() * o.skins.length)], hairColor: c.hairColor, browColor: c.hairColor === '#b9b6b0' || c.hairColor === '#c2bfba' ? '#77736e' : c.hairColor, ...o.look,
    lipTint: c.sex === 'm' ? 4 : 14, lipGloss: c.sex === 'm' ? 8 : 24, browDensity: c.sex === 'm' ? 70 + Math.round(r() * 30) : 45 + Math.round(r() * 35), browSoftness: Math.round(r() * 60),
    skinRoughness: 52 + Math.round(old * 25), skinTexture: 65 + Math.round(old * 30), skinMottle: 30 + Math.round(r() * 20 + old * 30), skinFreckles: (o.look.skinFreckles || 4) + Math.round(r() * 14 + old * 30), skinSun: Math.round(r() * 25 + old * 35), skinFlush: Math.round(20 + r() * 50)}
  if (c.sex === 'm') look.lipColor = look.lipLowerColor = '#a06e68'
  const targets = {0: c.h, 27: c.fat, 28: c.masc ?? (c.sex === 'm' ? -1.45 + (r() - .5) * .4 : 1.35 + (r() - .5) * .5), 29: c.musc}
  return {values, head, look, targets}
}
