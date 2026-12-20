// Both crops refer to exactly the same window and positions within a pair.
const $ = id => document.getElementById(id)
const field = $('selector')
const base = 'assets/hundred/'
const compare = document.querySelectorAll('#hundred [data-pair]')
const titles = { grown:'As grown', edited:'Edited', point:'Point', path:'Path' }
const summaries = {
  edits: 'Local edits recover 23 openings, from 204 to 227 passes out of 240. All previous passes survive.',
  loss: 'At fixed positions the path model gains 44 openings and loses eight, from 149 to 185 passes out of 240.'
}
const saved = new Map()
let selected = 0, pair, page = 0
const pct = n => (100*n).toFixed(1)+'%'
function choose(n) {
  if (!pair) return
  const rows = pair.rows
  selected = (n + rows.length) % rows.length
  const row = rows[selected]
  const x = Math.max(0, Math.min(258.8, row.x-23))
  const y = Math.max(0, Math.min(258.8, row.y-23))
  const box = $('inset-box')
  box.setAttribute('visibility','visible')
  box.setAttribute('x',x)
  box.setAttribute('y',y)
  const descriptions = []
  for (const [j,key] of ['a','b'].entries()) {
    const crop = $('crop-'+key)
    const [share,,hit] = row[key]
    const name = titles[pair.names[j]]
    crop.setAttribute('viewBox', [x,y,46,46].join(' '))
    crop.querySelector('path').setAttribute('d', row.d)
    $('label-'+key).textContent=name
    $('value-'+key).textContent=pct(share)+' of gap'
    descriptions.push(hit?'pass':'miss')
  }
  $('reading').textContent='Gap '+(selected+1)+' of '+rows.length+' · '+descriptions.join(' → ')+' · Ink retained '+pct(row.a[1])+' → '+pct(row.b[1])
}

async function start(id) {
  const request = ++page
  $('pair-proof').setAttribute('aria-busy','true')
  try {
    if (!saved.has(id)) {
      const r = await fetch(base+id+'.json')
      if (!r.ok) throw new Error('Missing measurements')
      saved.set(id,await r.json())
    }
    if (request!==page) return
    const data=saved.get(id)
    const urls=data.names.map(name=>base+name+'.svg')
    await Promise.all(urls.map(url=>{
      const img=new Image()
      img.src=url
      return img.decode()
    }))
    if (request!==page) return
    pair=data
    for (const b of compare) b.setAttribute('aria-pressed',String(b.dataset.pair===id))
    $('sheet-image').src=urls[0]
    for (const [i,key] of ['a','b'].entries()) {
      $('crop-'+key).querySelector('image').setAttribute('href',urls[i])
    }
    const marks = pair.rows.filter(row=>row.a[2]!==row.b[2]).map(row=>{
      const p=document.createElementNS(field.namespaceURI,'path')
      p.setAttribute('d',row.d)
      return p
    })
    $('probes').replaceChildren(...marks)
    $('comparison').textContent=summaries[id]
    $('next-gap').disabled=$('back-gap').disabled=false
    choose(id==='edits'?71:90)
  } catch {
    if (request===page) $('reading').textContent='Could not load the two cuts. Select a comparison to try again.'
  } finally {
    if (request===page) $('pair-proof').setAttribute('aria-busy','false')
  }
}
function next(direction) {
  if (!pair) return
  for (let k=1; k<=pair.rows.length; k++) {
    const n=(selected+direction*k+pair.rows.length)%pair.rows.length
    const row=pair.rows[n]
    if (row.a[2]!==row.b[2]) return choose(n)
  }
}
field.addEventListener('keydown',e=>{
  if (!pair) return
  if (e.key==='ArrowRight'||e.key==='ArrowDown') choose(selected+1)
  else if (e.key==='ArrowLeft'||e.key==='ArrowUp') choose(selected-1)
  else if (e.key==='Home') choose(0)
  else if (e.key==='End') choose(-1)
  else return
  e.preventDefault()
})
field.addEventListener('click',e=>{
  if (!pair) return
  const pos = new DOMPoint(e.clientX,e.clientY).matrixTransform(field.getScreenCTM().inverse())
  let best=Infinity, slot=0
  pair.rows.forEach((row,i)=>{
    const d=(row.x-pos.x)**2+(row.y-pos.y)**2
    if (d<best) {slot=i;best=d}
  })
  choose(slot)
})
$('next-gap').onclick=()=>next(1)
$('back-gap').onclick=()=>next(-1)
let watcher
for (const b of compare) b.onclick=()=>{
  watcher?.disconnect()
  start(b.dataset.pair)
}
if ('IntersectionObserver' in window) {
  watcher = new IntersectionObserver(entries=>{
    if (entries.some(r=>r.isIntersecting)) {
      watcher.disconnect()
      if (!page) start('edits')
    }
  },{rootMargin:'500px'})
  watcher.observe($('hundred'))
} else start('edits')
