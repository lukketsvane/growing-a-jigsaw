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

export function pad({changed, error, warm}) {
  const ink=$("#ink"), box=$("#pad"), size=$("#size"), cursor=$(".cursor");
  const ctx=ink.getContext("2d");
  const presets=Object.fromEntries([...document.querySelectorAll("[data-preset]")]
    .map(button=>[button.dataset.preset,button.querySelector("img")]));
  const LIMIT=12;
  let nextId=0;
  const empty=()=>({base:null,preset:null,strokes:[],key:"empty"});
  const sample=k=>({base:presets[k],preset:k,strokes:[],key:k});
  const imported=image=>{
    const board=canvas(SIZE,SIZE);
    const d=.055*SIZE;
    fit(board.getContext("2d"),image,{x:d,y:d,w:SIZE-2*d,h:SIZE-2*d});
    return {base:board,preset:null,strokes:[],key:"shape-"+(++nextId)};
  };
  let pages=[sample("figure")], index=0, state=pages[index];
  let history=[], future=[], active, revision=0, erase=false;
  const blank=item=>!item.base&&!item.strokes.length;
  const included=()=>pages.filter(item=>!blank(item));
  const selected=()=>state.strokes.length ? null : state.preset;
  const stack=$("#shapes"), tabs=$("#swatches"), extra=$("#another");
  const saved=()=>({pages,index});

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
  function mark(stroke, from=0, surface=ctx) {
    const {points,d,erase}=stroke;
    surface.globalCompositeOperation=erase?"destination-out":"source-over";
    surface.fillStyle=surface.strokeStyle="black";
    surface.lineJoin=surface.lineCap="round";
    surface.lineWidth=d;
    const a=points[from];
    surface.beginPath();
    if (points.length===1) {
      surface.arc(a.x,a.y,d/2,0,Math.PI*2);
      surface.fill();
    } else {
      surface.moveTo(a.x,a.y);
      for (let i=from+1;i<points.length;++i) surface.lineTo(points[i].x,points[i].y);
      surface.stroke();
    }
    surface.globalCompositeOperation="source-over";
  }
  function render(surface,item) {
    surface.clearRect(0,0,SIZE,SIZE);
    if(item.base) {
      if(!item.preset) surface.drawImage(item.base,0,0);
      else if(item.base.naturalWidth) {
        const s=.82*SIZE;
        fit(surface,item.base,{x:(SIZE-s)/2,y:(SIZE-s)/2,w:s,h:s});
      }
    }
    for (const stroke of item.strokes) mark(stroke,0,surface);
  }
  function showPage(i) {
    if(active)cancel();
    index=i;
    revision++;
    tool(false);
    paint();
    ink.focus({preventScroll:true});
  }
  function thumbnails() {
    stack.hidden=pages.length===1;
    extra.disabled=pages.length>=LIMIT || blank(state);
    extra.title=pages.length>=LIMIT?"Up to twelve drawing pages":
      blank(state)?"Draw here first":"Keep this shape and start a new one";
    if(stack.hidden){tabs.replaceChildren();return}
    const buttons=pages.map((item,k)=>{
      const b=document.createElement("button");
      b.type="button";
      b.className="swatch";
      const label="Shape "+(k+1);
      b.setAttribute("aria-label",label+(blank(item)?", blank":""));
      b.title="Edit "+label.toLowerCase();
      b.setAttribute("aria-pressed",String(index===k));
      if(blank(item)) b.textContent=k+1;
      else {
        const c=canvas(112,112);
        const t=c.getContext("2d");
        t.scale(c.width/SIZE,c.height/SIZE);
        render(t,item);
        b.append(c);
      }
      b.onclick=()=>showPage(k);
      return b;
    });
    tabs.replaceChildren(...buttons);
    const chosen=buttons[index];
    tabs.scrollLeft=Math.max(0,chosen.offsetLeft+chosen.offsetWidth/2-tabs.clientWidth/2);
    $("#remove-shape").title="Remove shape "+(index+1);
    $("#shape-count").textContent=(index+1)+" / "+pages.length;
  }
  function paint() {
    state=pages[index];
    render(ctx,state);
    $("#blank").hidden=!blank(state);
    $("#blank").textContent=pages.length===1?"Draw your first shape":"Draw shape "+(index+1)+" or choose an example";
    $("#undo").setAttribute("aria-disabled",String(!history.length));
    $("#clear").title=pages.length===1?"Start on a blank page":"Clear only this shape";
    for (const [k,image] of Object.entries(presets))
      image.parentElement.setAttribute("aria-pressed",String(k===selected()));
    thumbnails();
  }
  function changeSet(next,i,notify=true) {
    if(active)cancel();
    history.push(saved());
    if(history.length>48)history.shift();
    future=[];
    pages=next;
    index=i;
    revision++;
    paint();
    if(notify)changed();
  }
  function change(next) {
    changeSet(pages.map((v,k)=>k===index?next:v),index);
  }
  function back(reverse=false) {
    if(active)cancel();
    const [src,dest]=reverse?[future,history]:[history,future];
    if(!src.length)return;
    dest.push(saved());
    ({pages,index}=src.pop());
    revision++;
    tool(false);
    paint();
    changed();
  }
  extra.onclick=()=>{
    if(blank(state)||pages.length>=LIMIT)return;
    const free=pages.findIndex(blank);
    if(free>=0){showPage(free);return}
    tool(false);
    changeSet([...pages,empty()],pages.length,false);
    ink.focus({preventScroll:true});
    warm();
  };
  $("#remove-shape").onclick=()=>{
    if(pages.length===1)return;
    tool(false);
    changeSet(pages.filter((v,k)=>k!==index),Math.min(index,pages.length-2));
  };
  $("#reset-shapes").onclick=()=>{tool(false);changeSet([empty()],0)};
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
    const next={...base,strokes:[...base.strokes,stroke],key:"shape-"+(++nextId)};
    if(stroke.erase){
      const pixels=ctx.getImageData(0,0,SIZE,SIZE).data;
      let visible=false;
      for(let i=3;i<pixels.length;i+=4) if(pixels[i]>127){visible=true;break}
      change(visible?next:empty());
    } else change(next);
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
    img.addEventListener("load",()=>{if(!active && pages.some(item=>item.base===img))paint()});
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
      // Replace the initial example or a blank page. Keep hand-drawn work.
      const keep=pages.filter((v,k)=>!(k===index&&(blank(v)||v.preset&&!v.strokes.length)));
      if(keep.length+images.length>LIMIT)throw Error("Keep up to twelve drawings in this set.");
      const at=Math.min(index+(keep.length===pages.length?1:0),keep.length);
      keep.splice(at,0,...images.map(imported));
      changeSet(keep,at);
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
    get preset(){
      const items=included();
      return items.length===1&&!items[0].strokes.length?items[0].preset:null;
    },
    get id(){return included().map(item=>item.key).join("+")||"empty"},
    get empty(){return included().length===0},
    get count(){return included().length},
    async masks() {
      const current=included();
      const buffers=[];
      const c=canvas(SIZE,SIZE);
      const surface=c.getContext("2d");
      for(const item of current){
        if(item.preset && !item.base.naturalWidth)await item.base.decode();
        render(surface,item);
        const png=await new Promise(resolve=>c.toBlob(resolve,"image/png"));
        if(!png)throw Error("The browser could not read this drawing.");
        buffers.push(await png.arrayBuffer());
      }
      return buffers;
    }
  };
}
