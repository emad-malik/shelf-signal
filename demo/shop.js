const $ = selector => document.querySelector(selector)
const profile = $('#profile'), dialog = $('dialog')
let mode = 'hybrid', request = 0, active, saved = []
const bookmark = '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M5 3H19V21L12 16L5 21Z"/></svg>'
const display = {
  110297: ['JBL GTO Car Speakers','Car audio','pair'],
  59110: ['Kindle Paperwhite','Reading','tablet'],
  64161: ['Selens Flash Bracket','Photography','box'],
  113397: ['Fintie Kindle Cover','Reading','case'],
  115873: ['Vantrue Dash Cam Mount','Car accessories','box'],
  123528: ['Echo Show 5 · First Generation','Smart displays','screen'],
  150296: ['Cheetah TV Wall Mount','Home theater','box'],
  159610: ['Echo with Sengled Bulb','Smart home','dot'],
  171346: ['Fire TV Cube','Streaming','box'],
  171407: ['TOZO T10 Wireless Earbuds','Audio','buds'],
  174263: ['Anker Soundcore Speaker','Audio','speaker'],
  183245: ['AirPods Pro','Audio','buds'],
  207580: ['TAGRY Wireless Earbuds','Audio','buds'],
  211522: ['OontZ Angle Portable Speaker','Audio','speaker'],
  211654: ['Blink Mini Camera','Home security','camera'],
  170884: ['Fire TV Stick with Remote Cover','Streaming','stick'],
  215462: ['Fire TV Stick 4K','Streaming','stick'],
  105745: ['Fire TV Stick with Alexa Remote','Streaming','stick'],
  178986: ['Fire TV Gaming Bundle','Gaming','game'],
  159933: ['Echo Dot in Twilight Blue','Smart audio','dot'],
  159582: ['Echo Dot with Clock','Smart audio','clock'],
  122249: ['Echo Dot in Charcoal','Smart audio','disc'],
  171473: ['Echo Show 5','Smart displays','screen'],
  171894: ['Fire HD 10 Tablet','Tablets','tablet'],
  171374: ['TOZO T6 Wireless Earbuds','Audio','buds'],
  187020: ['TOZO A1 Mini Earbuds','Audio','buds'],
  205828: ['Blink Video Doorbell','Home security','bell'],
  160111: ['Blink Home Security Bundle','Home security','camera'],
  209674: ['SanDisk Ultra microSD','Storage','card'],
  197024: ['Seagate Expansion Drive','Storage','drive'],
  202781: ['JSAUX USB-C Cable','Accessories','cable'],
  204036: ['Apple Pencil','Accessories','pen'],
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
const storageKey = () => 'signal.saved.'+profile.value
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
      $('#detail').textContent=p.title
      $('#why').textContent=p.reason+'.'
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
async function get(path){
  const res=await fetch('/api/'+path)
  if(!res.ok)throw Error()
  return res.json()
}
function fail(){$('#message').textContent='We couldn’t load your picks. Please refresh and try again.'}
async function refresh(){
  const id=++request
  const name=profile.selectedOptions[0].textContent
  const [heading,sub]={
    hybrid:['For you, '+name,'A mix of recent favorites and picks from shoppers with similar tastes.'],
    recent:['Trending','Electronics shoppers have been enjoying lately.'],
    saved:['Saved','Your collection on this device.']
  }[mode]
  $('h1').textContent=heading
  $('#intro').textContent=sub
  $('#message').textContent=''
  $('#grid').replaceChildren()
  $('#empty').hidden=true
  if(mode==='saved')return render(saved)
  try{
    const data=await get('recommendations/'+profile.value+'?mode='+mode)
    if(id===request)render(data.items)
  }catch{if(id===request)fail()}
}
function changeShopper(){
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
profile.onchange=changeShopper
get('overview').then(({profiles})=>{
  for(const p of profiles)profile.add(new Option(p.name,p.id))
  profile.disabled=false
  changeShopper()
}).catch(fail)
