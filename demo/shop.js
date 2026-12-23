const $ = selector => document.querySelector(selector)
const profile = $('#profile'), dialog = $('dialog')
let mode = 'hybrid', request = 0, active, saved = []
let profiles=[], ratings=[]
const remaining=()=>3-ratings.length-profiles[Number(profile.value)].history.length
const bookmark = '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M5 3H19V21L12 16L5 21Z"/></svg>'
const display = {
  'B07GZFM1ZM': ["Fire TV Stick 4K","Streaming","stick"],
  'B08F1P3BCC': ["Echo Dot · Twilight Blue","Smart audio","dot"],
  'B08WJSHSLC': ["Fire TV Stick · 3rd Gen","Streaming","stick"],
  'B08YFJYD5Z': ["Fire HD 10","Tablets","tablet"],
  'B07H65KP63': ["Echo Dot · Charcoal","Smart audio","disc"],
  'B08DLSLCF3': ["Echo Dot with Clock","Smart audio","clock"],
  'B07TMJ8S5Z': ["Fire HD 8","Tablets","tablet"],
  'B08F9ZCTCL': ["Fire TV Stick Lite","Streaming","stick"],
  'B08XPWDSWW': ["TOZO T10 Earbuds","Audio","buds"],
  'B07ZPC9QD4': ["AirPods Pro","Audio","buds"],
  'B08DMXDPW5': ["Echo with Sengled Bulb","Smart home","dot"],
  'B0BWD4WGJB': ["Blink Mini","Home security","camera"],
  'B07VTK654B': ["Echo Auto","Car audio","disc"],
  'B08XNCHTCY': ["TOZO T6 Earbuds","Audio","buds"],
  'B0BW4PFM58': ["OontZ Angle 3","Speakers","speaker"],
  'B07HZLHPKP': ["Echo Show 5","Smart displays","screen"],
  'B08DPP3T9Z': ["Echo Show 10 with Blink Mini","Smart displays","screen"],
  'B07PWCN4LC': ["Syntech USB Adapter","Accessories","cable"],
  'B0BGS23YKX': ["JSAUX USB Cable","Accessories","cable"],
  'B0C1VP1GGK': ["Wyze Cam v3","Home security","camera"],
  'B07PXGQC1Q': ["AirPods · 2nd Gen","Audio","buds"],
  'B07FPP6TB5': ["Insignia Fire TV","Televisions","screen"],
  'B07VXXBTX4': ["Echo Show 8","Smart displays","screen"],
  'B08YFJ1D9V': ["Fire HD 10 Plus","Tablets","tablet"],
  'B08YGKCHNF': ["Echo Show 8 · 2nd Gen","Smart displays","screen"],
  'B09JF83P1H': ["Galaxy Buds Plus","Audio","buds"],
  'B0B6D4W3R7': ["Seagate Expansion","Storage","drive"],
  'B08T4FH9Y8': ["Ring Video Doorbell","Home security","bell"],
  'B08WHB73DK': ["CyvenSmart Charger","Accessories","cable"],
  'B0BMXP1S36': ["TOZO T12 Earbuds","Audio","buds"],
  'B07KGVB6D6': ["Fire TV Cube","Streaming","box"],
  'B094NDM6ZH': ["Sabrent Drive Enclosure","Storage","drive"],
  'B0BRZG5TK4': ["SanDisk Ultra microSD","Storage","card"],
  'B08J97GRK7': ["iPad · 8th Gen","Tablets","tablet"],
  'B074JT3698': ["Rove R2 Dash Cam","Car accessories","camera"],
  'B0BZLBL1L9': ["TP-Link Network Switch","Networking","box"],
  'B08F6GPRH6': ["Blink Home Bundle","Home security","bell"],
  'B08XVF418R': ["Echo Show 5 · 2nd Gen","Smart displays","screen"],
  'B07N8VFFNS': ["Fire 7","Tablets","tablet"],
  'B07LG5WBTS': ["Micro Center microSD","Storage","card"],
  'B09V1FT19S': ["SanDisk Extreme microSD","Storage","card"],
}
function describe(item) {
  return display[item.item] || [item.title.split(/[,|]/)[0].split(' ').slice(0,6).join(' '),'Electronics','box']
}
// Original category illustrations. Full catalog wording stays in the detail view.
function art(kind) {
  const slate = '#e8edf5', peach = '#fce6da', lilac = '#ede7fa', mint = '#d9f2ee'
  const key = 'paint'+(++art.serial)
  const dark = 'url(#'+key+')', sky = 'url(#'+key+'s)'
  const rect = (x,y,w,h,r,c=dark) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${c}"/>`
  const circle = (x,y,r,c) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`
  const turn = (a,s) => `<g transform="rotate(${a} 110 75)">${s}</g>`
  const lens = circle(110,52,23,'#0c101b')+circle(110,52,14,'#3e5271')+circle(110,52,9,'#171e35')+circle(114,48,3,'#afbfd0')
  const screen = rect(33,25,154,100,12)+rect(40,32,140,86,6,sky)+'<path d="M40 101Q125 25 180 72V112Q180 118 174 118H46Q40 118 40 112" fill="#30329b" opacity=".7"/><path d="M40 68Q104 127 180 65V112Q180 118 174 118H46Q40 118 40 112" fill="#09236f" opacity=".65"/>'
  const artMap = {
    pair:[mint, [72,148].map(x=>rect(x-34,23,68,105,15)+circle(x,82,28,'#0b1423')+circle(x,82,22,dark)+circle(x,82,11,'#162332')+circle(x,40,9,'#10192a')+circle(x,40,5,'#687794')).join('')],
    speaker:[peach,rect(30,43,160,72,12)+circle(73,79,27,dark)+circle(147,79,27,dark)],
    case:[lilac,turn(14,rect(68,12,84,126,8)+rect(76,12,3,126,1,'#8799ba'))],
    stick:[peach,turn(27,rect(72,15,24,24,2,'#a9b4c2')+rect(62,37,44,99,6)+rect(124,6,33,130,16)+circle(140,36,11,'#747d89')+circle(140,36,8,'#262a33')+circle(140,16,4,'#51bcfc')+[58,71,84,97].map(y=>rect(131,y,18,6,3,'#8a95a0')).join(''))],
    dot:[mint,circle(110,76,60,'url(#'+key+'d)')+rect(81,130,58,5,3,'#13baff')],
    disc:[lilac,rect(44,56,132,59,24)+'<ellipse cx="110" cy="58" rx="66" ry="24" fill="#50586a" stroke="#17cbef" stroke-width="4"/>'+circle(96,58,4,'#adb4c4')+circle(124,58,4,'#adb4c4')],
    tablet:[lilac,turn(-12,screen)],
    screen:[peach,rect(62,68,96,67,9)+screen],
    bell:[slate,rect(81,9,58,132,16)+lens+circle(110,108,17,'#47bbff')+circle(110,108,14,'#202837')],
    camera:[mint,rect(67,91,86,35,14)+rect(60,14,100,87,22)+lens],
    buds:[lilac,rect(53,30,114,91,35)+rect(61,36,98,67,29,'#11182a')+circle(86,69,20,dark)+circle(134,69,20,dark)+circle(110,110,3,'#52d0fd')],
    game:[lilac,'<path d="M58 43Q110 53 162 43C184 40 210 131 183 125L146 96H74L37 125C10 131 36 40 58 43" fill="'+dark+'"/>'+rect(50,68,26,8,2,'white')+rect(59,59,8,26,2,'white')+circle(151,67,6,'#86e3fb')+circle(166,78,6,'#c8a3ff')],
    card:[peach,turn(-12,rect(68,15,84,116,6)+rect(68,15,84,41,5,'#cf4047')+rect(82,72,51,5,2,'white'))],
    drive:[slate,turn(14,rect(68,12,84,126,8)+rect(80,22,30,3,1,'#76ddff'))],
    pen:[mint,turn(40,rect(102,3,16,125,8,'#fff')+'<path d="M102 122h16l-8 21Z" fill="#b8c1d5"/>')],
    cable:[peach,'<path d="M54 50V74a56 56 0 0 0 112 0V50" fill="none" stroke="#243348" stroke-width="8"/>'+rect(44,20,20,38,4)+rect(153,20,26,38,4)],
    box:[slate,'<path d="M50 45L110 16L170 45V106L110 136L50 106Z" fill="#627391"/><path d="M50 45L110 75L170 45L110 16Z" fill="#aebcd4"/><path d="M110 75L170 45V106L110 136Z" fill="#354259"/>']
  }
  artMap.clock=[slate,artMap.dot[1]+'<text x="110" y="94" font-size="24" font-family="monospace" text-anchor="middle" fill="white">07:30</text>']
  const [tint,drawing]=artMap[kind]
  return `<svg class="art" aria-hidden="true" viewBox="0 0 220 150" style="--tint:${tint}"><defs>
  <linearGradient id="${key}" x2="1" y2=".4"><stop stop-color="#69788f"/><stop offset=".45" stop-color="#303c50"/><stop offset="1" stop-color="#111624"/></linearGradient>
  <linearGradient id="${key}s" x2=".8" y2="1"><stop stop-color="#fd9a76"/><stop offset=".52" stop-color="#c889fa"/><stop offset="1" stop-color="#2f9feb"/></linearGradient>
  <radialGradient id="${key}d" cx=".34" cy=".16" r=".86"><stop stop-color="#7e99c1"/><stop offset=".72" stop-color="#34476a"/><stop offset="1" stop-color="#0b1d3c"/></radialGradient></defs>
  <ellipse cx="110" cy="137" rx="62" ry="6" fill="#122854" opacity=".09"/>${drawing}</svg>`
}
art.serial=0

const isSaved = p => saved.some(x => x.item===p.item)
const storageKey = () => 'signal.h.saved.'+profile.value
function toggle(p){
  const remove=isSaved(p)
  saved=remove?saved.filter(x=>x.item!==p.item):[p,...saved]
  try {localStorage.setItem(storageKey(),JSON.stringify(saved))}
  catch {$('#message').textContent='Saved changes will last until you leave this page.'}
  updateSave(p)
  if(mode==='saved')render(saved)
}
function updateSave(p){
  const flag=isSaved(p), label=flag?'Remove from Saved':'Save'
  const btn=$('#save-'+p.item)
  if(btn){
    btn.setAttribute('aria-label',label+' · '+describe(p)[0])
    btn.setAttribute('aria-pressed',String(flag))
  }
  $('#keep').textContent=label
}
function render(items){
  $('#grid').replaceChildren()
  $('#empty').hidden=items.length!==0
  for(const p of items){
    const [title,category,kind]=describe(p)
    const card=document.createElement('article')
    card.innerHTML='<button class="open">'+art(kind)+'<span class="category"></span><b></b><span></span></button><button class="save">'+bookmark+'</button>'
    card.querySelector('b').textContent=title
    card.querySelector('.category').textContent=category
    card.querySelector('span:last-child').textContent=p.reason
    card.querySelector('.open').onclick=()=>{
      active=p
      $('#visual').innerHTML=art(kind)
      $('#product').textContent=title
      $('#detail').textContent=p.title.length>=160?p.title.slice(0,155).replace(/\s+\S*$/,'')+'…':p.title
      $('#why').textContent=p.reason+'.'
      $('#rate').hidden=remaining()===0 || ratings.some(r=>r.item===p.item) || profiles[Number(profile.value)].history.includes(p.item)
      updateSave(p)
      dialog.showModal()
    }
    const btn=card.querySelector('.save')
    btn.id='save-'+p.item
    btn.onclick=()=>toggle(p)
    $('#grid').append(card)
    updateSave(p)
  }
}
function fail(){$('#message').textContent='Couldn’t load your picks. Refresh to try again.'}
async function refresh(){
  const id=++request
  const shopper=profiles[Number(profile.value)]
  const liked=[...shopper.history,...ratings.filter(r=>r.stars>=4).map(r=>r.item)]
  const names=liked.map(k=>display[k]?.[0]||'a favorite')
  const personal=names.length?'Inspired by '+names.join(' · '):'Start with popular picks. Rate an item to make this collection yours.'
  const [heading,sub]={
    hybrid:[shopper.id?'For '+shopper.name:'For you',personal],
    recent:['Trending','Popular with electronics shoppers. Your rated products stay out of the list.'],
    saved:['Saved','Bookmarks for this shopper stay on this device.']
  }[mode]
  $('h1').textContent=heading
  $('#intro').textContent=sub
  $('#try').hidden=mode!=='hybrid'||!!shopper.id||!!ratings.length
  $('#reset').hidden=ratings.length===0
  $('#message').textContent=ratings.length?(remaining()?'Rating added. Your picks are up to date.':'You’ve tried all the ratings. Reset to start again.'):''
  $('#grid').replaceChildren()
  $('#empty').hidden=true
  if(mode==='saved')return render(saved)
  try{
    const res=await fetch('/api/picks',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({profile:shopper.id,ratings,mode})})
    if(!res.ok)throw Error()
    const data=await res.json()
    if(id===request)render(data.items)
  }catch{if(id===request)fail()}
}
function changeShopper(){
  ratings=[]
  try{saved=JSON.parse(localStorage.getItem(storageKey())||'[]')}
  catch{saved=[]}
  refresh()
}
for(const b of document.querySelectorAll('nav button'))b.onclick=()=>{
  if(profile.disabled)return
  for(const sibling of b.parentNode.children)sibling.setAttribute('aria-pressed',String(sibling===b))
  mode=b.value
  scrollTo(0,0)
  refresh()
}
$('#keep').onclick=()=>{toggle(active);dialog.close()}
$('#browse').onclick=()=>$('nav button').click()
function rate(item,stars){
  ratings.push({item,stars})
  dialog.close()
  $('nav button').click()
}
for(let n=1;n<=5;n++){
  const b=document.createElement('button')
  b.textContent='★'
  b.setAttribute('aria-label',n+(n===1?' star':' stars'))
  b.onclick=()=>rate(active.item,n)
  $('#stars').append(b)
}
$('#try').onclick=()=>rate('B08XNCHTCY',5)
$('#reset').onclick=()=>{ratings=[];refresh()}
profile.onchange=changeShopper
fetch('/api/overview').then(r=>r.json()).then(data=>{
  profiles=data.profiles
  for(const p of profiles)profile.add(new Option(p.name,p.id))
  profile.disabled=false
  changeShopper()
}).catch(fail)
