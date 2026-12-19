// The canvas is a drawing surface only. A raster is sent only to our local worker.
import { readFiles } from "./import.js";

const $ = s => document.querySelector(s);
const SIZE = 1024;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const canvas = (w, h) => Object.assign(document.createElement("canvas"), {width:w, height:h});

export function rangeFill(el) {
  const part=(el.valueAsNumber-Number(el.min))/(Number(el.max)-Number(el.min));
  el.style.setProperty("--p",100*part+"%");
}

async function imageOf(data) {
  const url=URL.createObjectURL(new Blob([data], {type:"image/png"}));
  try {
    const img = new Image();
    img.src=url;
    await img.decode();
    return mask(img);
  } finally {
    URL.revokeObjectURL(url);
  }
}

// Match the alpha or dark-on-light foreground convention of the Python reader.
function mask(img) {
  const c=canvas(img.naturalWidth, img.naturalHeight);
  const x=c.getContext("2d", {willReadFrequently:true});
  x.drawImage(img, 0, 0);
  const rgba=x.getImageData(0,0,c.width,c.height);
  const p=rgba.data;
  let lo=255,hi=0,light=255,dark=0;
  const grey=new Uint8ClampedArray(p.length/4);
  for (let i=0;i<grey.length;i++) {
    const k=4*i;
    const g=grey[i]=.299*p[k]+.587*p[k+1]+.114*p[k+2];
    lo=Math.min(lo,p[k+3]);
    hi=Math.max(hi,p[k+3]);
    light=Math.min(light,g);
    dark=Math.max(dark,g);
  }
  if(hi<128 || (lo>=32 && light>248)) throw Error("No solid shape found. Try a darker drawing.");
  for(let i=0;i<grey.length;i++) {
    const k=i*4;
    if(lo>=32) p[k+3]=grey[i]<=(dark+light)/2 ? 255 : 0;
    p[k]=p[k+1]=p[k+2]=0;
  }
  x.putImageData(rgba,0,0);
  return c;
}

const fit=(ctx,img,rect)=>{
  const w=img.naturalWidth||img.width, h=img.naturalHeight||img.height;
  const k=Math.min(rect.w/w,rect.h/h);
  ctx.drawImage(img,rect.x+(rect.w-k*w)/2,rect.y+(rect.h-k*h)/2,k*w,k*h);
};

function allOnOne(images) {
  const grid=canvas(SIZE,SIZE);
  const ctx=grid.getContext("2d");
  const cols=Math.ceil(Math.sqrt(images.length));
  const rows=Math.ceil(images.length/cols);
  const cell=SIZE/cols;
  images.forEach((img,i)=>{
    const col=i%cols;
    const row=Math.floor(i/cols);
    const inRow=Math.min(cols,images.length-row*cols);
    const margin=cell*.07;
    fit(ctx,img,{x:cell*(col+(cols-inRow)*.5)+margin,
      y:cell*(row+(cols-rows)*.5)+margin,w:cell-2*margin,h:cell-2*margin});
  });
  return grid;
}

export function pad({changed, error, warm}) {
  const ink=$("#ink"), box=$("#pad"), size=$("#size"), cursor=$(".cursor");
  const ctx=ink.getContext("2d");
  const presets=Object.fromEntries([...document.querySelectorAll("[data-preset]")]
    .map(button=>[button.dataset.preset,button.querySelector("img")]));
  const empty=()=>({base:null,preset:null,strokes:[]});
  const sample=k=>({base:presets[k],preset:k,strokes:[]});
  let state=sample("figure"), history=[], future=[], active, revision=0, erase=false;
  const selected=()=>state.strokes.length ? null : state.preset;

  function tool(rubber) {
    erase=rubber;
    box.classList.toggle("eraser",erase);
    $("#pen").setAttribute("aria-pressed",String(!erase));
    $("#erase").setAttribute("aria-pressed",String(erase));
  }
  function width() {
    rangeFill(size);
    box.style.setProperty("--size",String(size.valueAsNumber/SIZE*100)+"%");
    $(".dot").style.setProperty("--dot",clamp(7+size.valueAsNumber*.2,7,27)+"px");
  }
  function mark(stroke, from=0) {
    const {points,d,erase}=stroke;
    ctx.globalCompositeOperation=erase?"destination-out":"source-over";
    ctx.fillStyle=ctx.strokeStyle="black";
    ctx.lineJoin=ctx.lineCap="round";
    ctx.lineWidth=d;
    const a=points[from];
    ctx.beginPath();
    if (points.length===1) {
      ctx.arc(a.x,a.y,d/2,0,Math.PI*2);
      ctx.fill();
    } else {
      ctx.moveTo(a.x,a.y);
      for (let i=from+1;i<points.length;++i) ctx.lineTo(points[i].x,points[i].y);
      ctx.stroke();
    }
    ctx.globalCompositeOperation="source-over";
  }
  function paint() {
    ctx.clearRect(0,0,SIZE,SIZE);
    if(state.base) {
      if(!state.preset) ctx.drawImage(state.base,0,0);
      else if(state.base.naturalWidth) {
        const s=.82*SIZE;
        fit(ctx,state.base,{x:(SIZE-s)/2,y:(SIZE-s)/2,w:s,h:s});
      }
    }
    for (const stroke of state.strokes) mark(stroke);
    $("#blank").hidden=!!(state.base || state.strokes.length);
    $("#undo").setAttribute("aria-disabled",String(!history.length));
    for (const [k,image] of Object.entries(presets))
      image.parentElement.setAttribute("aria-pressed",String(k===selected()));
  }
  function change(next, notify=true) {
    if (active) cancel();
    history.push(state);
    if(history.length>48)history.shift();
    future=[];
    state=next;
    revision++;
    paint();
    if(notify)changed();
  }
  function back(reverse=false) {
    if(active) cancel();
    const [src,dest]=reverse?[future,history]:[history,future];
    if(!src.length)return;
    dest.push(state);
    state=src.pop();
    revision++;
    paint();
    changed();
  }
  function point(e) {
    const rect=ink.getBoundingClientRect();
    const x=(e.clientX-rect.left)/rect.width, y=(e.clientY-rect.top)/rect.height;
    if(e.pointerType==="mouse" || e.pointerType==="pen") {
      cursor.hidden=x<0||y<0||x>1||y>1;
      cursor.style.left=x*100+"%";
      cursor.style.top=y*100+"%";
    }
    return {x:x*SIZE,y:y*SIZE};
  }
  function start(e) {
    if(!e.isPrimary || active || e.button!==0)return;
    e.preventDefault();
    ink.setPointerCapture(e.pointerId);
    if (selected() && !erase)ctx.clearRect(0,0,SIZE,SIZE);
    $("#blank").hidden=true;
    const stroke={points:[point(e)], d:size.valueAsNumber, erase};
    active={id:e.pointerId,stroke};
    mark(stroke);
    warm();
  }
  function move(e) {
    if(!active) {point(e);return}
    if(active.id!==e.pointerId)return;
    const stroke=active.stroke, prev=stroke.points.length-1;
    const batch=e.getCoalescedEvents?.();
    for(const ev of (batch?.length ? batch : [e])) {
      const q=point(ev), p=stroke.points.at(-1);
      if(Math.hypot(p.x-q.x,p.y-q.y)>.65) stroke.points.push(q);
    }
    if(stroke.points.length>prev+1)mark(stroke,prev);
  }
  function end(e) {
    if(active?.id!==e.pointerId)return;
    move(e);
    const {stroke}=active;
    active=null;
    const base=selected()&&!stroke.erase?empty():state;
    change({...base,strokes:[...base.strokes,stroke]});
    if (e.pointerType!=="mouse") cursor.hidden=true;
  }
  function cancel() {
    if(!active)return;
    active=null;
    paint();
  }
  ink.addEventListener("pointerdown",start);
  ink.addEventListener("pointermove",move);
  ink.addEventListener("pointerup",end);
  ink.addEventListener("pointercancel",cancel);
  ink.addEventListener("lostpointercapture",cancel);
  ink.addEventListener("pointerleave",()=>cursor.hidden=true);
  $("#pen").onclick=()=>tool(false);
  $("#erase").onclick=()=>tool(true);
  size.oninput=width;
  $("#undo").onclick=()=>back();
  $("#clear").onclick=()=>{tool(false);change(empty());warm()};
  for (const [k,img] of Object.entries(presets)) {
    img.parentElement.onclick=()=>{tool(false);change(sample(k))};
    img.addEventListener("load",()=>{if(!active && state.base===img)paint()});
  }
  document.addEventListener("keydown",e=>{
    if(e.target.matches("input,textarea,select") || e.altKey)return;
    const key=e.key.toLowerCase();
    if(e.metaKey||e.ctrlKey) {
      if(key==="z"){e.preventDefault();back(e.shiftKey)}
    } else if (document.activeElement===ink) {
      if(key==="e")tool(true);
      if(key==="b")tool(false);
    }
  });
  let ticket=0;
  async function add(files) {
    if(!files.length)return;
    const seq=++ticket;
    const rev=revision;
    warm();
    try {
      const images=await Promise.all((await readFiles(files)).map(imageOf));
      if(rev!==revision || seq!==ticket || active)return;
      tool(false);
      change({base:allOnOne(images),preset:null,strokes:[]});
    } catch(e) { if(seq===ticket && rev===revision)error(e.message) }
  }
  const input=$("#files");
  $("#add").onclick=()=>input.click();
  input.onchange=()=>{add([...input.files]);input.value=""};
  window.addEventListener("dragover",e=>{
    if(e.dataTransfer.types.includes("Files")) {
      e.preventDefault();
      box.classList.add("drop");
    }
  });
  window.addEventListener("dragleave",e=>{if(!e.relatedTarget)box.classList.remove("drop")});
  window.addEventListener("drop",e=>{
    e.preventDefault();
    box.classList.remove("drop");
    add([...e.dataTransfer.files]);
  });
  width();
  paint();
  return {
    get preset(){return selected()},
    get id(){return selected()||"pen-"+revision},
    get empty(){return !state.base&&!state.strokes.length},
    async mask() {
      const png=await new Promise(resolve=>ink.toBlob(resolve,"image/png"));
      if(!png)throw Error("The browser could not read this drawing.");
      return png.arrayBuffer();
    }
  };
}
