const fs = require('fs')
const ELK = require('elkjs/lib/elk.bundled.js')

const COLOURS = { learns: ['#ffffff', '#101418'], attention: ['#2f9e6e', '#1d6b49'], rule: ['#d5dade', '#8b949c'], frozen: ['#dbe7f7', '#5b8fd6'], result: ['#f1edfb', '#7a5cc4'] }
const LATER = process.argv[3] === 'later'
const GROUPS = { learns: ['#ffe27a', '#c9a400'], rule: ['#eef0f2', '#8b949c'], frozen: ['#eef4fc', '#5b8fd6'], object: ['#fff3f5', '#e6194b'] }
const edges = [], rows = {}
const wide = (text, size) => text.length * size * 0.53
const box = kind => (id, name, small = '', truth = '') => ({ id, kind, name, small, truth, width: Math.max(110, wide(name, 17) + 24, wide(small, 14) + 24, wide(truth, 14) + 24), height: 32 + (small ? 18 : 0) + (truth ? 18 : 0) })
const row = kind => (id, name, small = '') => ({ id, kind, name, small, slim: true, width: wide(name, 16) + (small ? wide(small, 14) + 8 : 0) + 22, height: 30 })
const learns = row('learns'), attention = row('attention'), rule = row('rule'), result = box('result'), frozen = row('frozen'), brain = LATER ? learns : frozen, BRAIN = LATER ? 'learns' : 'frozen'
const loop = (times, layers) => ({ times, layers })
const GAP = 5, TITLE = 38

function stack(id, colour, name, layers, least = 0) {
  const flat = layers.flatMap(l => l.layers || [l]), looped = layers.some(l => l.layers)
  const inner = Math.max(...flat.map(l => l.width), least - (looped ? 98 : 24))
  const width = Math.max(inner + (looped ? 98 : 24), wide(name, 18) + 34), placed = [], frames = []
  let y = TITLE
  for (const l of layers) {
    const top = y
    if (l.layers) y += 7
    for (const one of l.layers || [l]) { placed.push({ ...one, x: (width - inner) / 2, y, width: inner }); y += one.height + GAP }
    if (l.layers) { frames.push({ x: (width - inner) / 2 - 7, y: top, width: inner + 14, height: y - GAP + 7 - top, times: l.times }); y += 7 }
  }
  const height = y + 6
  for (const p of placed) rows[p.id] = { ...p, owner: id }
  return { id, colour, name, width, height, placed, frames }
}
const to = (from, ...ends) => ends.forEach(end => edges.push({ id: `e${edges.length}`, from, end, sources: [`${from}:out`], targets: [`${from}>${end}`] }))
const later = n => ({ ...n, fresh: LATER }), now = n => ({ ...n, fresh: !LATER })
const finer = (one, id, last) => [one(`${id}1`, '1×1 conv + CNN ×2'), loop('×4', [one(`${id}2`, 'CNN ×3', 'twice as fine')]), one(`${id}3`, '1×1 conv', last)]
const column = (level, ...parts) => parts.map(p => { p.level = level; return p })
const READER = 306, PART = 250

const nodes = [
  ...column(0, result('video', 'video')),
  ...column(1, stack('encoder', 'frozen', 'DINOv3 encoder', [frozen('e1', 'linear', '16 px patch'), loop('×18', [attention('e2', 'self-attention', 'a frame'), frozen('e3', 'MLP')]), frozen('e4', 'linear')])),
  ...column(2, later(stack('geometry', BRAIN, 'geometry decoder', [rule('g0', 'pick 6 frames'), brain('g1', '+ 5 blank tokens'), loop('×16', [attention('g2', 'self-attention', 'a frame'), brain('g3', 'MLP'), attention('g4', 'self-attention', 'all frames'), brain('g5', 'MLP')]), attention('g6', 'self-attention', 'a frame'), brain('g7', 'MLP')]))),
  ...column(3, result('notes', 'the notes'), stack('eyes', 'learns', 'picture layers', [loop('×4', [learns('q1', 'CNN ×2', 'half as fine, after the first'), learns('q2', '1×1 conv')])])),
  ...column(4,
    stack('map', 'learns', 'map reader', [...finer(learns, 'm', '32 numbers'), rule('m4', 'group same numbers')], READER),
    later(stack('depth', BRAIN, 'depth reader', [...finer(brain, 'd', 'depth + rays'), rule('d4', 'one lens', 'straightest through the rays')], READER)),
    later(stack('camera', BRAIN, 'camera reader', [brain('c1', 'linear'), loop('×2', [attention('c2', 'self-attention', 'a frame'), brain('c3', 'MLP')]), brain('c4', 'linear + MLP ×2'), rule('c5', 'average', 'the patches'), brain('c6', 'MLP + linear', '12 numbers'), rule('c8', 'nearest rotation')], READER)),
    later(stack('scale', BRAIN, 'scale reader', [brain('s1', '1 blank token'), loop('×2', [attention('s2', 'cross-attention', 'the notes'), brain('s3', 'MLP')]), brain('s4', 'linear', '1 number')], READER)),
    later(stack('motion', BRAIN, "Pi4's motion part", [loop('×8', [attention('n1', 'self-attention', 'a frame'), brain('n2', 'MLP'), attention('n3', 'self-attention', 'all frames'), brain('n4', 'MLP')]), attention('n5', 'self-attention', 'a frame'), brain('n6', 'MLP')], READER)),
    later(stack('match', BRAIN, 'point matcher', [brain('t1', 'CNN', 'the notes + the picture'), loop('×5', [rule('t2', 'look where it points now'), attention('t3', 'self-attention', 'a frame, all frames'), brain('t4', 'CNN', 'point better')])], READER))),
  ...column(5, result('which', 'which object', '', 'vs true masks'), result('rest', 'depth, pixel by pixel', '', LATER ? 'vs true depth' : ''), result('size', 'the real size'), result('pairs', 'the same point', 'in every other frame', LATER ? 'vs true matches' : ''), result('cam', 'the camera', '', LATER ? 'vs true camera' : '')),
  ...column(6,
    { id: 'object', name: 'object decoder: every thing is one sticker', layoutOptions: { 'elk.padding': '[top=52,left=14,bottom=16,right=14]' }, children: [
      stack('own', 'rule', 'cut the stickers', [rule('o1', 'could it move?', 'one sticker'), rule('o8', 'still?', '8 m tiles, bigger far away'), rule('o2', 'pick its biggest frame'), rule('o0', 'fill from other frames', 'still ones'), rule('o3', 'one token per patch')], PART),
      stack('look', 'learns', 'thinks', [learns('o4', 'norm + linear', 'its notes'), learns('o9', '+ linear', 'where it looks'), loop('×3', [attention('o5', 'self-attention', 'its tokens'), attention('o6', 'cross-attention', 'its notes, all frames'), learns('o7', 'MLP')])], PART),
      stack('shape', 'learns', 'its depth, per patch', [rule('p3', "start: the reader's depth"), learns('h2', '+ norm + linear', 'nearer or farther')], PART),
      stack('there', 'learns', 'the filled part', [learns('h1', 'norm + linear', 'there or not')], PART),
      stack('gone', 'rule', 'where it is, per frame', [rule('w1', 'its own matches', 'lifted by the depth'), rule('w2', 'one rigid move', 'most matches agree'), rule('w5', 'moved until it lands', 'on its matches in the picture'), rule('w3', 'still?', 'they fit without a move'), rule('w4', 'hidden?', 'keeps its speed')], PART)] },
    stack('kind', 'learns', 'kind reader', [rule('k1', 'average', 'its own notes'), learns('k2', 'linear')], READER)),
  ...column(7, result('one', 'the stickers', '', 'vs true depth, every frame'), result('went', 'its moves', 'from the first frame it is seen'), result('what', 'what it is', '', 'vs original DINOv3')),
  ...column(8, { ...box('rule')('draw', 'draw it back', 'a pixel shows its own object'), height: 150 }),
  ...column(8, now(stack('engine', 'rule', 'the scene in MuJoCo', [rule('x1', 'ground', 'the biggest flat part'), rule('x2', 'each moving thing: one body', 'as deep as it is wide'), rule('x3', 'its speed and spin', 'from its last 8 frames'), rule('x4', 'MuJoCo plays it on')]))),
  ...column(9, result('out', 'depth map', '', 'vs true depth'), result('future', 'the future')),
]
to('video', 'e1', 'q1'); to('q2', 'm2'); to('e4', 'g0'); to('g7', 'notes')
to('notes', 'm1', 'k1', 'd1', 'c1', 's2', 'n1', 'o4'); to('n6', 't1'); to('video', 't1'); to('t4', 'pairs')
to('m4', 'which'); to('which', 'k1', 'o1', 'w1'); to('k2', 'what'); to('what', 'o1')
to('d3', 'rest'); to('d4', 'cam'); to('c8', 'cam'); to('size', 'cam'); to('cam', 'o9', 'w1'); to('s4', 'size')
to('o3', 'o4'); to('o7', 'h2', 'h1'); to('pairs', 'w1'); to('w4', 'went'); to('went', 'draw'); to('which', 'draw'); to('rest', 'p3', 'w1'); to('size', 'p3'); to('h2', 'one'); to('h1', 'one')
for (const part of ['one', 'cam']) to(part, 'draw')
to('draw', 'out'); to('one', 'x1', 'x2'); to('cam', 'x1'); to('went', 'x3'); to('x4', 'future')

const port = (id, x, y, side) => ({ id, x, y, width: 0, height: 0, layoutOptions: { 'elk.port.side': side } })
function withPorts(n) {
  if (n.children) return n.children.forEach(withPorts)
  n.ports = (n.placed || [{ ...n, y: 0 }]).flatMap(p => {
    const coming = edges.filter(e => e.end === p.id), leaving = edges.some(e => e.from === p.id)
    const order = { rest: 0, size: 1, one: 2, where: 3, cam: 4 }
    coming.sort((a, b) => (order[a.from] ?? 0) - (order[b.from] ?? 0))
    return [...coming.map((e, i) => port(e.targets[0], 0, p.y + p.height * (i + 1) / (coming.length + 1), 'WEST')), ...(leaving ? [port(`${p.id}:out`, n.width, p.y + p.height / 2, 'EAST')] : [])]
  })
  n.layoutOptions = { ...n.layoutOptions, 'elk.portConstraints': 'FIXED_POS' }
}
for (const n of nodes) n.layoutOptions = { ...n.layoutOptions, 'elk.partitioning.partition': `${n.level}` }
nodes.forEach(withPorts)

const options = { 'elk.algorithm': 'layered', 'elk.partitioning.activate': 'true', 'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES', 'elk.direction': 'RIGHT', 'elk.hierarchyHandling': 'INCLUDE_CHILDREN', 'elk.edgeRouting': 'ORTHOGONAL', 'elk.json.edgeCoords': 'ROOT', 'elk.json.shapeCoords': 'ROOT', 'elk.spacing.nodeNode': '30', 'elk.layered.spacing.nodeNodeBetweenLayers': '22', 'elk.spacing.edgeNode': '18', 'elk.spacing.edgeEdge': '14', 'elk.layered.spacing.edgeNodeBetweenLayers': '12', 'elk.layered.spacing.edgeEdgeBetweenLayers': '12', 'elk.layered.nodePlacement.strategy': 'NETWORK_SIMPLEX', 'elk.layered.thoroughness': '100' }

const text = (x, y, said, size, weight, colour, anchor = 'middle') => `<text x="${x}" y="${y}" text-anchor="${anchor}" style="font-size:${size}px;font-weight:${weight};fill:${colour}">${said}</text>`
const rect = (n, [fill, line], thick, round) => `<rect x="${n.x}" y="${n.y}" width="${n.width}" height="${n.height}" rx="${round}" fill="${fill}" stroke="${line}" stroke-width="${thick}"/>`
function layer(n) {
  if (n.slim) return rect(n, COLOURS[n.kind], 1.3, 5) + `<text x="${n.x + n.width / 2}" y="${n.y + 21}" text-anchor="middle" style="font-size:16px;font-weight:700;fill:${n.kind === 'attention' ? '#fff' : '#101418'}">${n.name}${n.small ? `<tspan dx="8" style="font-size:14px;font-weight:400">${n.small}</tspan>` : ''}</text>`
  const ink = n.kind === 'attention' ? '#fff' : '#101418', middle = n.x + n.width / 2
  let y = n.y + 22 + (n.id === 'draw' ? 50 : 0), out = rect(n, COLOURS[n.kind], 1.5, n.kind === 'result' ? 16 : 6) + text(middle, y, n.name, 17, 700, ink)
  if (n.small) out += text(middle, y += 18, n.small, 14, 400, ink)
  if (n.truth) out += text(middle, y += 18, n.truth, 14, 700, '#d1123f')
  return out
}
function drawn(n) {
  if (n.kind) return layer(n)
  if (n.children) return rect(n, GROUPS.object, 3, 14) + text(n.x + 24, n.y + 34, n.name, 21, 700, '#101418', 'start') + n.children.map(drawn).join('')
  const around = n.frames.map(f => rect(f, ['none', '#101418'], 1.5, 10) + text(f.x + f.width + 6, f.y + f.height / 2 + 6, f.times, 17, 700, '#101418', 'start')).join('')
  return rect(n, n.fresh ? [GROUPS[n.colour][0], '#d1123f'] : GROUPS[n.colour], n.fresh ? 4 : 1.5, 12) + `<g transform="translate(${n.x} ${n.y})">${text(n.width / 2, 28, n.name, 18, 700, '#101418')}${around}${n.placed.map(layer).join('')}</g>`
}
const INKS = { notes: '#101418', rest: '#c2570c', which: '#8a3ffc', cam: '#0f73c9' }
function line(e) {
  const ink = INKS[e.from] || '#5a646d', from = rows[e.from], end = rows[e.end], [{ startPoint, bendPoints = [], endPoint }] = e.sections
  const points = [startPoint, ...bendPoints, endPoint]
  if (from) points.unshift({ x: startPoint.x - from.x, y: startPoint.y })
  if (end) points.push({ x: endPoint.x + end.x, y: endPoint.y })
  return `<path d="M${points.map(p => `${p.x} ${p.y}`).join('L')}" fill="none" stroke="${ink}" stroke-width="2.2" marker-end="url(#tip-${ink.slice(1)})"/>`
}
const tip = ink => `<marker id="tip-${ink.slice(1)}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="${ink}"/></marker>`

async function main() {
  const made = await new ELK().layout({ id: 'root', layoutOptions: options, children: nodes, edges })
  const boxes = made.children.map(drawn).join('\n'), lines = made.edges.map(line).join('\n')
  const kinds = [['learns', 'learns'], ['attention', LATER ? 'attention, learns in yellow parts' : 'attention, frozen in blue parts'], ['rule', 'a fixed rule'], ['frozen', 'frozen'], ['result', 'what comes out']], places = [0, 120, 440, 600, 720]
  const key = kinds.map(([kind, said], i) => `<rect x="${places[i]}" y="62" width="24" height="18" rx="4" fill="${COLOURS[kind][0]}" stroke="${COLOURS[kind][1]}"/>${text(places[i] + 32, 77, said, 16, 400, 'currentColor', 'start')}`).join('') + text(920, 77, `red words: compared with the truth. Red outline: ${LATER ? 'what changes from now' : 'new in the drawing'}`, 16, 700, '#d1123f', 'start')
  const title = LATER ? '6. Later, on NSCC: the same model, and the brain learns too (the depth reader is only a start, taken out last)' : '5. Now, on the laptop: one frozen brain (Pi4), and every object made once'
  const page = 2260, scale = Math.min(1.4, page / made.width), side = (page - made.width * scale) / 2, height = Math.ceil(made.height * scale + 110)
  const page_file = process.argv[2], old = fs.readFileSync(page_file, 'utf8'), id = LATER ? 'later' : 'now'
  const start = old.indexOf(`<g id="${id}"`), end = LATER ? old.indexOf('</svg>', start) : old.indexOf('<g id="later"')
  if (start < 0 || end < start) throw new Error(`the drawing "${id}" is not in the page`)
  const top = LATER ? Number(old.match(/data-next="(\d+)"/)[1]) : 3842, next = top + height + 50
  const drawing = `<g id="${id}" data-next="${next}" transform="translate(20 ${top})">\n<defs>${[...Object.values(INKS), '#5a646d'].map(tip).join('')}</defs>\n${text(0, 34, title, 32, 700, 'currentColor', 'start')}${key}\n<g transform="translate(${side} 100) scale(${scale})">\n<rect width="${made.width}" height="${made.height}" fill="#fff" rx="14"/>\n${boxes}\n${lines}\n</g>\n</g>\n`
  fs.writeFileSync(page_file, (old.slice(0, start) + drawing + old.slice(end)).replace(/viewBox="0 0 2300 \d+"/, `viewBox="0 0 2300 ${next}"`))
  console.log(id, Math.round(made.width), Math.round(made.height), 'from', top, 'to', next)
}
main()
