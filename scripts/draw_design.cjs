const fs = require('fs')
const ELK = require('elkjs/lib/elk.bundled.js')

const COLOURS = { learns: ['#ffffff', '#101418'], attention: ['#2f9e6e', '#1d6b49'], rule: ['#d5dade', '#8b949c'], frozen: ['#dbe7f7', '#5b8fd6'], result: ['#f1edfb', '#7a5cc4'] }
const GROUPS = { learns: ['#ffe27a', '#c9a400'], frozen: ['#eef4fc', '#5b8fd6'], object: ['#fff3f5', '#e6194b'] }
const edges = [], rows = {}
const wide = (text, size) => text.length * size * 0.56
const box = kind => (id, name, small = '', truth = '') => ({ id, kind, name, small, truth, width: Math.max(110, wide(name, 17) + 24, wide(small, 14) + 24, wide(truth, 14) + 24), height: 32 + (small ? 18 : 0) + (truth ? 18 : 0) })
const learns = box('learns'), attention = box('attention'), rule = box('rule'), result = box('result'), frozen = box('frozen')
const loop = (times, layers) => ({ times, layers })
const GAP = 16, TITLE = 42

function stack(id, colour, name, layers) {
  const flat = layers.flatMap(l => l.layers || [l]), inner = Math.max(...flat.map(l => l.width)), looped = layers.some(l => l.layers)
  const width = Math.max(inner + (looped ? 100 : 32), wide(name, 18) + 34), placed = [], frames = []
  let y = TITLE
  for (const l of layers) {
    const top = y
    if (l.layers) y += 10
    for (const one of l.layers || [l]) { placed.push({ ...one, x: (width - inner) / 2, y, width: inner }); y += one.height + GAP }
    if (l.layers) { frames.push({ x: (width - inner) / 2 - 10, y: top, width: inner + 20, height: y - GAP + 10 - top, times: l.times }); y += 10 }
  }
  const height = y
  for (const p of placed) rows[p.id] = { ...p, owner: id }
  return { id, colour, name, width, height, placed, frames }
}
const to = (from, ...ends) => ends.forEach(end => edges.push({ id: `e${edges.length}`, from, end, sources: [`${from}:out`], targets: [`${from}>${end}`] }))
const finer = (id, last) => [learns(`${id}1`, '1×1 conv + CNN ×2', '1024 → 512'), loop('×4', [rule(`${id}2`, 'tell it', 'spot’s x, y'), learns(`${id}3`, 'CNN', 'twice as fine'), learns(`${id}4`, 'CNN ×2', 'residual')]), learns(`${id}5`, '1×1 conv', last)]

const nodes = [
  result('video', 'video'),
  stack('encoder', 'frozen', 'DINOv3 encoder', [frozen('e1', 'linear', '16 px patch'), loop('×18', [attention('e2', 'self-attention', 'in one frame'), frozen('e3', 'MLP', 'a patch')]), frozen('e4', 'linear', 'joins 12th + 18th')]),
  stack('geometry', 'learns', 'geometry decoder', [rule('g0', 'pick 12 frames', 'by chance, training'), frozen('g1', '5 blank tokens', 'joined on'), loop('×16', [attention('g2', 'self-attention', 'in one frame'), learns('g3', 'MLP', 'a patch'), attention('g4', 'self-attention', 'across all frames'), learns('g5', 'MLP', 'a patch')]), attention('g6', 'self-attention', 'in one frame'), learns('g7', 'MLP', 'a patch')]),
  result('notes', 'the notes', '12 × 576 × 1024'),
  stack('map', 'learns', 'map reader', [...finer('m', '32 numbers: a tag'), rule('m6', 'same tag', '= same object')]),
  result('which', 'which object', '', 'vs true masks'),
  stack('kind', 'learns', 'kind reader', [rule('k1', 'average', 'its own notes'), learns('k2', 'linear', '1024 → 1024')]),
  result('what', 'what it is', '', 'vs the original DINOv3'),
  stack('depth', 'learns', 'depth reader', finer('d', 'direction + depth')),
  result('rest', 'depth of the rest', '', 'vs true depth'),
  stack('camera', 'learns', 'camera reader', [learns('c1', 'linear', '768'), loop('×2', [attention('c2', 'self-attention', 'in one frame'), learns('c3', 'MLP', 'a patch')]), learns('c4', 'linear + MLP ×2', '512 numbers'), rule('c5', 'average', 'the patches'), learns('c6', 'MLP', '512'), learns('c7', 'linear', '12 numbers'), rule('c8', 'nearest rotation')]),
  result('cam', 'the camera', 'every frame', 'vs true camera'),
  stack('scale', 'learns', 'scale reader', [learns('s1', '1 blank token'), loop('×2', [attention('s2', 'cross-attention', 'reads all the notes'), learns('s3', 'MLP')]), learns('s4', 'linear', '1 number')]),
  result('size', 'the real size', '', 'vs true size'),
  { id: 'object', name: 'object decoder: once per object, for the whole video (tried on poles so far)', layoutOptions: { 'elk.padding': '[top=56,left=26,bottom=24,right=26]' }, children: [
    stack('own', 'learns', 'its own notes', [rule('o1', 'its patches', 'by the map'), learns('o2', 'norm + linear', '1024 → 256'), learns('o3', '+ linear', 'where it looks')]),
    stack('look', 'learns', 'reads them', [learns('o4', '513 blank tokens'), loop('×3', [attention('o5', 'self-attention', 'its tokens'), attention('o6', 'cross-attention', 'its notes'), learns('o7', 'MLP', 'a token')]), learns('o8', 'norm')]),
    stack('far', 'learns', 'how far it is', [...finer('f', 'depth'), rule('f6', 'average', 'its own pixels')]),
    stack('shape', 'learns', 'its shape', [learns('h1', '3D CNN ×2', 'to 16³'), learns('h2', '3D CNN ×2', 'to 64³'), learns('h3', '3D CNN', 'to 128³'), rule('h4', '+ a ball', 'the start')]),
    stack('place', 'learns', 'where and how big', [learns('p1', 'linear', '256'), learns('p2', 'linear', '4 corrections'), rule('p3', 'outline × distance', 'corrected'), rule('p4', 'into the world', 'by the camera')])] },
  result('one', 'one shape', '', 'vs true depth'),
  result('where', 'its place and size', '', 'vs true place'),
  { ...rule('draw', 'draw it back', 'nearest surface wins'), height: 150 },
  result('out', 'depth map', 'every frame', 'vs true depth'),
]
to('video', 'e1'); to('e4', 'g0'); to('g7', 'notes')
to('notes', 'm1', 'k1', 'd1', 'c1', 's2', 'o1', 'f1')
to('m6', 'which'); to('which', 'k1', 'o1', 'f6', 'p3'); to('k2', 'what')
to('d5', 'rest'); to('c8', 'cam'); to('cam', 'o3', 'p4'); to('s4', 'size')
to('o3', 'o6'); to('o8', 'h1', 'p1'); to('f6', 'p3'); to('h4', 'one'); to('p4', 'where')
for (const part of ['one', 'where', 'rest', 'cam', 'size']) to(part, 'draw')
to('draw', 'out')

const port = (id, x, y, side) => ({ id, x, y, width: 0, height: 0, layoutOptions: { 'elk.port.side': side } })
function withPorts(n) {
  if (n.children) return n.children.forEach(withPorts)
  n.ports = (n.placed || [{ ...n, y: 0 }]).flatMap(p => {
    const coming = edges.filter(e => e.end === p.id), leaving = edges.some(e => e.from === p.id)
    const order = { depth: 0, rest: 0, size: 1, one: 2, where: 3, cam: 4 }
    coming.sort((a, b) => (order[a.from] ?? 0) - (order[b.from] ?? 0))
    return [...coming.map((e, i) => port(e.targets[0], 0, p.y + p.height * (i + 1) / (coming.length + 1), 'WEST')), ...(leaving ? [port(`${p.id}:out`, n.width, p.y + p.height / 2, 'EAST')] : [])]
  })
  n.layoutOptions = { 'elk.portConstraints': 'FIXED_POS' }
}
nodes.forEach(withPorts)

const options = { 'elk.algorithm': 'layered', 'elk.direction': 'RIGHT', 'elk.hierarchyHandling': 'INCLUDE_CHILDREN', 'elk.edgeRouting': 'ORTHOGONAL', 'elk.json.edgeCoords': 'ROOT', 'elk.json.shapeCoords': 'ROOT', 'elk.spacing.nodeNode': '30', 'elk.layered.spacing.nodeNodeBetweenLayers': '34', 'elk.spacing.edgeNode': '18', 'elk.spacing.edgeEdge': '14', 'elk.layered.spacing.edgeNodeBetweenLayers': '16', 'elk.layered.spacing.edgeEdgeBetweenLayers': '12', 'elk.layered.nodePlacement.strategy': process.argv[4] || 'NETWORK_SIMPLEX', 'elk.layered.thoroughness': '100' }

const text = (x, y, said, size, weight, colour, anchor = 'middle') => `<text x="${x}" y="${y}" text-anchor="${anchor}" style="font-size:${size}px;font-weight:${weight};fill:${colour}">${said}</text>`
const rect = (n, [fill, line], thick, round) => `<rect x="${n.x}" y="${n.y}" width="${n.width}" height="${n.height}" rx="${round}" fill="${fill}" stroke="${line}" stroke-width="${thick}"/>`
function layer(n) {
  const ink = n.kind === 'attention' ? '#fff' : '#101418', middle = n.x + n.width / 2
  let y = n.y + 22 + (n.id === 'draw' ? 50 : 0), out = rect(n, COLOURS[n.kind], 1.5, n.kind === 'result' ? 16 : 6) + text(middle, y, n.name, 17, 700, ink)
  if (n.small) out += text(middle, y += 18, n.small, 14, 400, ink)
  if (n.truth) out += text(middle, y += 18, n.truth, 14, 700, '#d1123f')
  return out
}
function drawn(n) {
  if (n.kind) return layer(n)
  if (n.children) return rect(n, GROUPS.object, 3, 14) + text(n.x + 24, n.y + 34, n.name, 21, 700, '#101418', 'start') + n.children.map(drawn).join('')
  const down = n.placed.slice(1).map((p, i) => [n.placed[i], p]).map(([a, p]) => `<path d="M${p.x + p.width / 2} ${a.y + a.height}V${p.y}" stroke="#5a646d" stroke-width="1.8" marker-end="url(#tip-5a646d)"/>`).join('')
  const around = n.frames.map(f => rect(f, ['none', '#101418'], 1.5, 10) + text(f.x + f.width + 6, f.y + f.height / 2 + 6, f.times, 17, 700, '#101418', 'start')).join('')
  return rect(n, GROUPS[n.colour], 1.5, 12) + `<g transform="translate(${n.x} ${n.y})">${text(n.width / 2, 28, n.name, 18, 700, '#101418')}${around}${n.placed.map(layer).join('')}${down}</g>`
}
const INKS = { notes: '#101418', which: '#8a3ffc', cam: '#0f73c9' }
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
  const key = [['learns', 'learns'], ['attention', 'attention'], ['rule', 'a fixed rule'], ['frozen', 'frozen'], ['result', 'what comes out']].map(([kind, said], i) => `<rect x="${i * 170}" y="62" width="24" height="18" rx="4" fill="${COLOURS[kind][0]}" stroke="${COLOURS[kind][1]}"/>${text(i * 170 + 32, 77, said, 16, 400, 'currentColor', 'start')}`).join('') + text(870, 77, 'red: compared with the truth, every mistake corrects the brain too', 16, 700, '#d1123f', 'start')
  const page = 2260, scale = Math.min(1.25, page / made.width), side = (page - made.width * scale) / 2, height = Math.ceil(made.height * scale + 110)
  const drawing = `<g transform="translate(20 4756)">\n<defs>${[...Object.values(INKS), '#5a646d'].map(tip).join('')}</defs>\n${text(0, 34, '6. One brain, and one shape per object', 32, 700, 'currentColor', 'start')}${key}\n<g transform="translate(${side} 100) scale(${scale})">\n<rect width="${made.width}" height="${made.height}" fill="#fff" rx="14"/>\n${boxes}\n${lines}\n</g>\n</g>\n`
  const page_file = process.argv[2], old = fs.readFileSync(page_file, 'utf8')
  const start = old.indexOf('<g transform="translate(20 4756)">'), end = old.indexOf('</svg>', start)
  if (start < 0) throw new Error('drawing 6 is not in the page')
  fs.writeFileSync(process.argv[3] || page_file, (old.slice(0, start) + drawing + old.slice(end)).replace(/viewBox="0 0 2300 \d+"/, `viewBox="0 0 2300 ${4756 + height + 20}"`))
  console.log(Math.round(made.width), Math.round(made.height), 'page height', height)
}
main()
