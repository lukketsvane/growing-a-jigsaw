// The same ink and the same cut contours travel together on every move.
const $ = selector => document.querySelector(selector)
const photos = {
  opened: $('#ship-photo').alt,
  full: 'The completed blue animal with the orange ship and all its passengers in place.',
  deck: 'The 42-piece ship with its five crew members laid alongside.',
  macro: 'An oblique view of the empty places between the figures and the surrounding cut edges.'
}
for (const button of document.querySelectorAll('#pictures button')) {
  button.onclick = () => {
    const id = button.dataset.view
    const picture = $('#ship-photo')
    picture.src = 'assets/innsegling/' + id + '.webp'
    picture.alt = photos[id]
    for (const other of document.querySelectorAll('#pictures button')) {
      other.setAttribute('aria-pressed', other === button)
    }
  }
}

const cell = $('#loop')
const select = $('#shape-plan')
const report = $('#solved')
const step = [[1,0],[0,1],[-1,1],[-1,0],[0,-1],[1,-1]]
const angle = Math.PI / 3
const point = ([i,j],radius) => [1.5 * i * radius, Math.sqrt(3) * radius * (j + i / 2)]
const turn = (p, k) => {
  const c = Math.cos(k * angle), s = Math.sin(k * angle)
  return [c*p[0]-s*p[1],s*p[0]+c*p[1]]
}
const plus = ([x,y],[a,b]) => [x+a,y+b]
const minus = ([x,y],[a,b]) => [x-a,y-b]
const direction = (u,v) => step.findIndex(([i,j]) => u[0]+i===v[0] && u[1]+j===v[1])
const offsets = (ports,k) => ports.map(j => (j+k+6)%6)
const bend = ([a,b]) => Math.min(Math.abs(a-b),6-Math.abs(a-b))
const random = a => a[Math.floor(Math.random()*a.length)]

// A permutation within each kind of bend, followed by either orientation of
// each straight, gives a solution. Only the positions and turns may change.
export function arrange(plan,ports,cycle=random(plan.choices)) {
  const unused = plan.sites.map((_,i)=>i), out = []
  for (let j=0; j<cycle.length; j++) {
    const a=cycle[j], prev=cycle[(j+cycle.length-1)%cycle.length], next=cycle[(j+1)%cycle.length]
    const need=[prev,next].map(i=>direction(plan.sites[a],plan.sites[i]))
    const id=random(unused.filter(i=>bend(ports[i])===bend(need)))
    const rotations=step.map((_,i)=>i).filter(k=>offsets(ports[id],k).every(p=>need.includes(p)))
    out[a]={id,k:random(rotations)}
    unused.splice(unused.indexOf(id),1)
  }
  return out
}

export function connections(plan,ports,rows) {
  const links=rows.map(()=>[]), loose=[]
  rows.forEach(({id,k},i) => {
    for (const p of offsets(ports[id],k)) {
      const j=plan.sites.findIndex(c=>direction(plan.sites[i],c)===p)
      if (j>=0 && offsets(ports[rows[j].id],rows[j].k).includes((p+3)%6)) links[i].push(j)
      else loose.push([i,p,j])
    }
  })
  const start=plan.closed ? 0 : (links.findIndex(row=>row.length===1))
  const order=[]
  let at=start
  while (at!=null && at>=0 && !order.includes(at)) {
    order.push(at)
    at=links[at].find(i=>!order.includes(i))
  }
  const whole=order.length===rows.length
  const solved=whole && (plan.closed ? !loose.length : loose.length===2 && loose.every(p=>p[2]<0))
  return {solved,order,loose}
}

function bind(data,atlas) {
  const ctx=cell.getContext('2d')
  const template = new Path2D(data.hull)
  const base = document.createElement('canvas')
  const workspace = base.getContext('2d')
  let stale = true
  const size=atlas.naturalWidth/5
  const reduced=window.matchMedia('(prefers-reduced-motion: reduce)')
  let plan,rows,centres,box,status,active,hover,current,anim=0,ink=0,scale=1
  const mid=(i,p)=>plus(centres[i],point(step[p],data.radius/2))
  const position=(i,p)=>plus(centres[i],turn(p,rows[i].k))
  function update() {
    stale = true
    status=connections(plan,data.ports,rows)
    const n=rows.reduce((total,row)=>total+data.sizes[row.id],0)
    const text=status.solved ? (plan.closed ? 'One loop' : 'One open line') :
      (status.loose.length ? status.loose.length+' loose ends' : 'Separate loops')
    report.textContent=text+' · '+n+' pieces'
    $('#follow').disabled=!status.solved
    $('#shuffle').disabled=!plan.closed
    $('#shuffle').hidden=!plan.closed
    cell.setAttribute('aria-label', text+'. Group '+(active+1)+' of '+rows.length+'. '+data.sizes[rows[active].id]+' pieces.')
  }
  function fit() {
    const bounds=cell.getBoundingClientRect()
    const factor=Math.min(devicePixelRatio||1,2.25)
    cell.width=Math.round(bounds.width*factor)
    cell.height=Math.round(bounds.height*factor)
    base.width=cell.width
    base.height=cell.height
    stale = true
    scale=.96*Math.min(cell.width/box.w,cell.height/box.h)
    draw()
  }
  function sizeContext(c) {
    c.resetTransform()
    c.translate(cell.width/2,cell.height/2)
    c.scale(scale,scale)
    c.translate(-box.x,-box.y)
  }
  function draw() {
    // Stamp the ink once per move. The trace needs only one composite layer.
    if (stale) {
      workspace.resetTransform()
      workspace.clearRect(0,0,cell.width,cell.height)
      sizeContext(workspace)
      workspace.imageSmoothingQuality='high'
      for (let i=0; i<rows.length; i++) {
        const {id,k}=rows[i]
        workspace.save()
        workspace.translate(...centres[i])
        workspace.rotate(k*angle)
        const w=data.span
        workspace.drawImage(atlas,(id%5)*size,Math.floor(id/5)*size,size,size,-w/2,-w/2,w,w)
        workspace.restore()
      }
      stale=false
    }
    ctx.resetTransform()
    ctx.clearRect(0,0,cell.width,cell.height)
    ctx.drawImage(base,0,0)
    sizeContext(ctx)
    const selected=hover??(cell.matches(':focus-visible')?active:null)
    if (selected!=null) {
      ctx.save()
      ctx.translate(...centres[selected])
      ctx.strokeStyle='#e77831'
      ctx.lineWidth=1.45
      ctx.stroke(template)
      ctx.restore()
    }
    if (!status.solved) {
      for (const [i,p] of status.loose) {
        ctx.fillStyle='white'
        ctx.strokeStyle='#b42311'
        ctx.lineWidth=1.8
        ctx.beginPath()
        ctx.arc(...mid(i,p),4.7,0,2*Math.PI)
        ctx.fill()
        ctx.stroke()
      }
    }
    if (ink>0 && status.solved) {
      const route=status.order, line=[]
      for (let j=0; j<route.length; j++) {
        const i=route[j], end=j===route.length-1 && !plan.closed
        const adjacent=centres[route[end?j-1:(j+1)%route.length]]
        const piece=data.arcs[rows[i].id].map(p=>position(i,p))
        const dist=p=>Math.hypot(...minus(p,adjacent))
        if ((dist(piece[0])<dist(piece.at(-1)))!==end) piece.reverse()
        line.push(...piece)
      }
      const l=Math.max(1,Math.floor(ink*(line.length-1)))
      ctx.beginPath()
      ctx.moveTo(...line[0])
      for(let j=1;j<=l;j++)ctx.lineTo(...line[j])
      ctx.lineWidth=2.9
      ctx.lineJoin='round'
      ctx.strokeStyle='#fff5cd'
      ctx.stroke()
      ctx.beginPath()
      ctx.arc(...line[l],4.7,0,Math.PI*2)
      ctx.fillStyle='#ffcf64'
      ctx.fill()
    }
  }
  function stop() {
    cancelAnimationFrame(anim)
    ink=0
    $('#follow').setAttribute('aria-pressed',false)
    $('#follow').textContent='Trace line'
  }
  function reset() {
    stop()
    plan=data.plans[select.value]
    current=select.value
    rows=plan.turns.map((k,id)=>({id,k}))
    centres=plan.sites.map(c=>point(c,data.radius))
    const [x,y]=[0,1].map(j=>centres.map(v=>v[j]))
    box={x:(Math.min(...x)+Math.max(...x))/2,y:(Math.min(...y)+Math.max(...y))/2,
      w:Math.max(...x)-Math.min(...x)+156,h:Math.max(...y)-Math.min(...y)+152}
    active=plan.closed?0:1
    hover=null
    update()
    fit()
  }
  function rotate(i,s) {
    stop()
    rows[i].k=(rows[i].k+s+6)%6
    active=i
    update()
    draw()
  }
  function hit(event) {
    const rect=cell.getBoundingClientRect()
    const x=(event.clientX-rect.left-rect.width/2)*(cell.width/rect.width)/scale+box.x
    const y=(event.clientY-rect.top-rect.height/2)*(cell.height/rect.height)/scale+box.y
    ctx.save()
    ctx.resetTransform()
    const i=centres.findIndex(([u,v])=>ctx.isPointInPath(template,x-u,y-v))
    ctx.restore()
    return i<0?null:i
  }
  cell.onclick=e=>{
    const i=hit(e)
    if (i!=null)rotate(i,e.shiftKey?-1:1)
  }
  cell.onpointermove=e=>{
    if (e.pointerType!=='mouse')return
    const i=hit(e)
    if (i!==hover) {
      hover=i
      cell.style.cursor=hover==null?'default':'pointer'
      draw()
    }
  }
  cell.onpointerleave=()=>{hover=null;draw()}
  cell.onblur=cell.onfocus=()=>draw()
  cell.onkeydown=e=>{
    if (e.key==='Enter'||e.key===' ')rotate(active,e.shiftKey?-1:1)
    else if (e.key==='Escape')reset()
    else if (e.key.startsWith('Arrow')) {
      hover=null
      active=(active+(['ArrowLeft','ArrowUp'].includes(e.key)?-1:1)+rows.length)%rows.length
      update()
      draw()
    } else return
    e.preventDefault()
  }
  $('#shuffle').onclick=()=>{
    stop()
    let fresh
    do {fresh=arrange(plan,data.ports)}
    while (fresh.every(({id,k},i)=>id===rows[i].id && k===(rows[i].k+6)%6))
    rows=fresh
    update()
    draw()
  }
  $('#follow').onclick=()=>{
    if (ink) { stop(); draw();return }
    const start=performance.now()
    const ms=current==='rose'||current==='tide'?3600:7600
    $('#follow').textContent='Hide trace'
    $('#follow').setAttribute('aria-pressed',true)
    const stepAt=now=>{
      ink=reduced.matches?1:Math.min(1,Math.max(.0001,(now-start)/ms))
      draw()
      if (ink<1)anim=requestAnimationFrame(stepAt)
    }
    stepAt(start)
  }
  select.disabled=false
  $('#restart').disabled=false
  select.onchange=reset
  $('#restart').onclick=reset
  cell.previousElementSibling.hidden=true
  cell.hidden=false
  cell.parentElement.setAttribute('aria-busy','false')
  reset()
  new ResizeObserver(fit).observe(cell)
}

async function start() {
  const atlas=new Image()
  atlas.src='assets/farlei.webp'
  try {
    const [data]=await Promise.all([fetch('assets/farlei.json').then(res=>res.json()),atlas.decode()])
    bind(data,atlas)
  } catch {
    cell.hidden=true
    cell.previousElementSibling.hidden=false
    cell.parentElement.setAttribute('aria-busy','false')
    report.textContent='The static view is available. Reload to try the controls.'
  }
}
const watch=new IntersectionObserver(entries=>{
  if (entries.some(item=>item.isIntersecting)) {
    watch.disconnect()
    start()
  }
},{rootMargin:'600px'})
watch.observe(cell.parentElement)
