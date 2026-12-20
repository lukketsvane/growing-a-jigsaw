import {pad, rangeFill} from "./ink.js?v=limbs2";

const $=s=>document.querySelector(s);
const el={
  board:$("#board"), canvas:$("#canvas"), seeds:$("#seeds"), measure:$("#measure"),
  status:$("#feedback"), save:$("#save"), grow:$("#generate"), pattern:$("#pattern"),
  pieces:$("#pieces"), picker:$("#picker"), count:$("#count"), number:$("#number")
};
const names={figure:"Raised arms",boat:"Boat",animal:"Animal"};
let retry="", drawing, seed=9, count=36, serial=0, pending, shown, timer, worker, ready=false, stage="";
const cache=new Map();
const params=()=>({id:drawing.id, preset:drawing.preset, pattern:el.pattern.value, count, seed});
const key=s=>[s.id,s.pattern,s.count,s.seed].join("/");
const same=()=>shown&&key(shown.params)===key(params());

function say(message="",issue=false) {
  el.status.textContent=message;
  if(!$("#processing").hidden)$("#processing").textContent=message||"Preparing the puzzle…";
  el.status.classList.toggle("issue",issue);
}
function busy(value) {
  const stale=!same();
  el.canvas.classList.toggle("stale",stale || value);
  const call=$("#preview-grow");
  call.hidden=value || !stale || drawing.empty;
  call.textContent=drawing.count>1?"Grow "+drawing.count+" shapes":"Grow puzzle";
  $("#processing").hidden=!value;
  if(value)$("#processing").textContent="Preparing the puzzle…";
  el.save.disabled=value || stale;
  lift.disabled=el.seeds.disabled=value||stale;
  el.canvas.setAttribute("aria-busy",String(value));
  el.grow.classList.toggle("running",value);
  el.grow.disabled=value || drawing.empty;
  el.grow.setAttribute("aria-label",value?"Growing puzzle":"Grow");
}
function invalidate() {
  clearTimeout(timer);
  pending=null;
  serial++;
  busy(false);
}
function fail(message, anotherSeed=false) {
  retry=anotherSeed?key(params()):"";
  invalidate();
  say(message,true);
}
function path(d,style) {
  const x=document.createElementNS("http://www.w3.org/2000/svg","path");
  x.setAttribute("d",d);
  x.setAttribute("class",style);
  return x;
}
const lift=$("#lift");
let loose=false, selected=-1, tiles=[], places=[];
const transform=(tile,scale,x,y)=>"translate("+x+" "+y+") scale("+scale+") translate("+(-tile.cx)+" "+(-tile.cy)+")";
function inspectPiece(k) {
  if(!shown || !same() || pending)return;
  selected=selected===k?-1:k;
  if(selected===-1){
    el.board.classList.remove("solo");
    el.board.querySelector(".raised")?.remove();
    return;
  }
  const v=shown.data.preview, w=v.box[2], h=v.box[3];
  const tile=places[k];
  const x=path(v.tiles[k],"raised");
  x.setAttribute("transform",transform(tile,.78*Math.min(w/tile.w,h/tile.h),w/2,h/2));
  el.board.querySelector(".raised")?.remove();
  el.board.classList.add("solo");
  el.board.append(x);
}
function spread(on) {
  if(!tiles.length)return;
  if(selected!==-1)inspectPiece(selected);
  loose=on;
  if(loose){el.seeds.checked=false;el.board.classList.remove("reveal")}
  el.board.classList.toggle("loose",loose);
  lift.setAttribute("aria-pressed",String(loose));
  lift.title=loose?"Put the pieces back":"Lay out the pieces individually";
  tiles.forEach((p,i)=>{
    const t=places[i];
    p.setAttribute("transform",loose?transform(t,t.r,t.x,t.y):"translate(0 0)");
  });
}
function displayBoard(v) {
  el.board.classList.remove("solo","loose");
  el.board.replaceChildren();
  selected=-1;
  tiles=[];
  const keep=new Set(v.selected);
  const w=v.box[2],h=v.box[3];
  const cols=Math.ceil(Math.sqrt(v.tiles.length)),rows=Math.ceil(v.tiles.length/cols);
  const slot=Math.min(w/cols,h/rows);
  const group=document.createElementNS("http://www.w3.org/2000/svg","g");
  group.setAttribute("class","pieces");
  el.board.append(group);
  tiles=v.tiles.map((d,i)=>{
    const p=path(d,keep.has(i)?"tile anchor":"tile");
    p.dataset.piece=i;
    group.append(p);
    return p;
  });
  places=tiles.map((p,id)=>{
    const b=p.getBBox();
    return {id,cx:b.x+.5*b.width,cy:b.y+.5*b.height,w:b.width,h:b.height};
  });
  // Keep the relative order of the pieces within each row.
  const sorted=[...places].sort((a,b)=>a.cy-b.cy);
  for(let i=0;i<rows;i++){
    const row=sorted.slice(i*cols,(i+1)*cols).sort((a,b)=>a.cx-b.cx);
    row.forEach((t,j)=>{
      t.r=.88*slot/Math.max(t.w,t.h,.001);
      t.x=.5*w+slot*(j+.5-.5*row.length);
      t.y=.5*h+slot*(i+.5-.5*rows);
    });
  }
  el.board.append(path(v.seams.join(" ")+" "+v.border,"edges"),path(v.targets.join(" "),"targets"));
  spread(loose);
}
lift.onclick=()=>spread(!loose);
el.board.onclick=e=>{
  if(selected>=0)inspectPiece(selected);
  else if(e.target.dataset.piece!==undefined)inspectPiece(Number(e.target.dataset.piece));
};
el.board.addEventListener("keydown",event=>{
  if(event.key==="Escape"){
    if(selected>=0)inspectPiece(selected);
    else spread(false);
  } else if(event.key==="ArrowLeft"||event.key==="ArrowRight"){
    event.preventDefault();
    const diff=event.key==="ArrowLeft"?-1:1;
    inspectPiece(selected<0?0:(selected+diff+tiles.length)%tiles.length);
  } else if(event.key==="Enter"||event.key===" "){
    event.preventDefault();
    if(selected>=0)inspectPiece(selected);else spread(!loose);
  }
});
el.board.setAttribute("tabindex","0");
el.board.setAttribute("title","Select any piece to see its outline. Use the arrow keys to step through the pieces.");
function show(data) {
  const {preview:v,measurements:m}=data;
  if (m.pieces!==count || m.seed!==seed || m.pattern!==el.pattern.value) {
    fail("The drawing changed. Choose Grow to update the puzzle.");
    return;
  }
  retry="";
  shown={params:params(),data};
  cache.set(key(shown.params),data);
  while (cache.size>10)cache.delete(cache.keys().next().value);
  const title=names[drawing.preset]||(drawing.count>1?"Your "+drawing.count+" shapes":"Your drawing");
  el.board.setAttribute("viewBox",v.box.join(" "));
  el.board.setAttribute("aria-label",title+", "+m.pieces+" pieces. "+m.highlights+" highlighted shapes.");
  displayBoard(v);
  el.save.title="Save "+m.pieces+" pieces as SVG. Width checks cannot establish interlock.";
  el.measure.textContent=title+" · Seed "+m.seed+" · "+m.pieces+" pieces · "+m.width_mm+" mm square · "
    +(m.line_mm/1000).toFixed(2)+" m of lines. "+(m.pattern==="tabs"?m.tabs+" tabs. ":"")
    +m.width+" pieces pass the digital width check. A wide piece can still slide free.";
  pending=null;
  busy(false);
  if(m.width<m.pieces){
    const n=m.pieces-m.width;
    say(n+" "+(n===1?"piece needs":"pieces need")+" a width check. Try fewer pieces or a thicker stroke.",true);
  } else if(m.pattern==="tabs"&&!m.tabs) {
    say("This layout has no room for tabs. Try fewer pieces.");
  } else if (m.pattern==="paper") {
    say(m.gaps ? m.robust+" of "+m.gaps+" openings pass all three tests." : "These drawings have no measurable openings.");
  } else say();
}

function engine() {
  if(worker)return worker;
  const w=new Worker(new URL("./worker.js?v=paper1",import.meta.url),{type:"module"});
  worker=w;
  function reset(){
    w.terminate();
    worker=null;
    ready=false;
    stage="";
  }
  w.onmessage=({data})=>{
    if(worker!==w)return;
    if(data.type==="progress"){
      stage=data.stage;
      if(pending)say(stage);
    }else if(data.type==="ready") {
      ready=true;
    }else if(data.type==="design"&&pending===data.request){
      show(data.output);
    }else if(data.type==="error"){
      if(!ready) {
        reset();
        if(pending)fail("The model could not load. Check the connection and try again.");
      }else if(pending===data.request) {
        const nice=/^(Choose at least|Use wider|No (solid|foreground)|Open the holes)/.test(data.message);
        fail(nice ? data.message.replace(/drawing-\d+\.png/g,"the drawing") :
          "These shapes did not fit. Choose Grow to try another layout or use wider strokes.",!nice);
      }
    }
  };
  w.onerror=()=>{
    if(worker!==w)return;
    reset();
    if(pending)fail("The model could not start. Reload the page and try again.");
  };
  return w;
}
function warm() {
  if(!worker) {
    try {engine().postMessage({type:"load",request:0})} catch { /* Retry on Grow. */ }
  }
}

async function request() {
  clearTimeout(timer);
  if(drawing.empty){fail("Draw or import at least one shape.");return}
  if(drawing.count>count)setCount(drawing.count);
  const job=params(), ticket=++serial;
  pending=ticket;
  const cached=cache.get(key(job));
  if(cached){show(cached);return}
  busy(true);
  if(job.preset && job.count===36 && [9,37].includes(job.seed)) {
    try {
      const file=["assets/"+job.preset,job.pattern,job.seed].join("-")+".json?v=limbs2";
      const r=await fetch(file);
      if(r.ok) {
        const data=await r.json();
        if(ticket===serial)show(data);
        return;
      }
    } catch { /* The same worker can regenerate an offline example. */ }
  }
  if(ticket!==serial)return;
  say(ready?"Growing "+count+" pieces…":stage||"Loading the model…");
  try {
    const images=job.preset ? null : await drawing.masks();
    if(ticket!==serial)return;
    engine().postMessage({...job,images,type:"grow",request:ticket},images||[]);
  } catch(e) {if(ticket===serial)fail(e.message)}
}
function drawChanged() {
  seed=9;
  invalidate();
  if(drawing.preset || cache.has(key(params())))request();
  else if(drawing.empty)say("Draw a new shape, choose an example or import an SVG or PNG.");
  else say();
}
function setCount(n) {
  count=Number.isFinite(n)?Math.min(100,Math.max(4,Math.round(n))):count;
  el.pieces.querySelector("span").textContent=count+" pieces";
  el.number.value=count;
  el.count.value=count;
  rangeFill(el.count);
}
function editCount(n) {
  invalidate();
  setCount(n);
  el.save.disabled=!same();
  warm();
  if(!drawing.empty)timer=setTimeout(request,450);
}
function picker(on) {
  el.picker.hidden=!on;
  el.pieces.setAttribute("aria-expanded",String(on));
}
el.pieces.onclick=()=>picker(el.picker.hidden);
el.count.oninput=()=>editCount(el.count.valueAsNumber);
el.number.onchange=()=>editCount(el.number.valueAsNumber);
el.number.onkeydown=e=>{
  if(e.key==="Enter"){e.preventDefault();el.number.blur();picker(false);el.pieces.focus({preventScroll:true})}
};
document.addEventListener("pointerdown",e=>{if(!e.target.closest(".picker"))picker(false)});
document.addEventListener("focusin",e=>{if(!e.target.closest(".picker"))picker(false)});
document.addEventListener("keydown",e=>{
  if(e.key==="Escape"&&!el.picker.hidden){picker(false);el.pieces.focus()}
});
el.pattern.onchange=()=>{invalidate();if(!drawing.empty)request()};
el.grow.onclick=()=>{
  picker(false);
  if(same() || retry===key(params()))seed=(drawing.preset && seed===9&&count===36)?37:crypto.getRandomValues(new Uint32Array(1))[0]%1000000000;
  if(window.matchMedia("(max-width:760px)").matches) {
    $(".right").scrollIntoView({block:"center"});
  }
  request();
};
$("#preview-grow").onclick=()=>el.grow.click();
el.seeds.onchange=()=>{if(el.seeds.checked)spread(false);el.board.classList.toggle("reveal",el.seeds.checked)};
el.save.onclick=()=>{
  if (!same() || pending)return;
  const file=URL.createObjectURL(new Blob([shown.data.svg],{type:"image/svg+xml"}));
  const a=document.createElement("a");
  a.download=[drawing.preset||"jigsaw",count,el.pattern.value,seed].join("-")+".svg";
  a.href=file;
  document.body.append(a);
  a.click();
  a.remove();
  const m=shown.data.measurements;
  say(m.width+" of "+m.pieces+" pieces pass the width check. Even wide pieces can slide apart. Test the fit before cutting a full sheet.",m.width<m.pieces);
  setTimeout(()=>URL.revokeObjectURL(file),10000);
};

$("#cite").onclick=async()=>{
  const text=$("#cite span");
  try{
    const r=await fetch("citation.bib");
    if(!r.ok)throw Error();
    const bib=await r.text();
    try {
      await navigator.clipboard.writeText(bib);
      text.textContent="Copied";
      setTimeout(()=>text.textContent="Copy BibTeX",2200);
    }catch{
      const p=$("#citation");p.textContent=bib;p.hidden=false;
      const selection=getSelection();
      selection.selectAllChildren(p);
      text.textContent="Select BibTeX";
    }
  }catch{ text.textContent="Retry BibTeX" }
};

drawing=pad({changed:drawChanged,error:m=>say(m,true),warm});
setCount(count);
request();
