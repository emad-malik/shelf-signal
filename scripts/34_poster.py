"""Render the A0 landscape poster with embedded fonts and vector artwork."""
import csv
from pathlib import Path

import reportlab
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPDF
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A0, A1, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

root = Path(__file__).resolve().parents[1]
folder = root / "results/hybrid"
with (root/"results/phase2/experiment_h.csv").open() as file:
    rows = {r["model"]:r for r in csv.DictReader(file)}
for face, filename in [("Book","Vera.ttf"),("Bold","VeraBd.ttf")]:
    pdfmetrics.registerFont(TTFont(face, str(Path(reportlab.__file__).parent/"fonts"/filename)))

W,H = landscape(A1)
c = Canvas(str(folder/"Emad_Iqbal_Poster.pdf"), pagesize=landscape(A0), invariant=1)
c.setTitle("Can personal taste improve a trending list?")
c.setAuthor("Emad Iqbal")
ink, muted, paper, white = "#102C35","#344F55","#FAF7EE","#FFFFFF"
teal, mint, gold = "#006759","#8CEAC7","#FFCC65"


def rect(x,y,w,h,color,r=0):
    c.setFillColor(HexColor(color))
    c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=0)


def dot(x,y,r,color):
    c.setFillColor(HexColor(color))
    c.circle(x,H-y,r,stroke=0,fill=1)


def text(x,y,s,size=28,color=ink,bold=False,width=None):
    font = "Bold" if bold else "Book"
    if width:
        size = min(size, size*width/pdfmetrics.stringWidth(s,font,size))
    assert pdfmetrics.stringWidth(s,font,size)+x < W-28, s
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    c.drawString(x,H-y,s)


def paragraph(x,y,s,width,size=29,color=muted):
    line = ""
    for word in s.split():
        attempt = (line+" "+word).strip()
        if pdfmetrics.stringWidth(attempt,"Book",size)>width:
            text(x,y,line,size,color)
            line = word
            y += size*1.35
        else:
            line = attempt
    text(x,y,line,size,color)
    return y


def headphones():
    # A single review, drawn as a pair of headphones and five stars.
    dot(2096,207,163,gold)
    c.setStrokeColor(HexColor(ink))
    c.setLineWidth(24)
    c.arc(2002,H-280,2190,H-83,0,180)
    for x in [1991,2145]:
        rect(x,173,56,83,ink,18)
        rect(x+8,178,40,62,teal,12)
    import math
    for x in range(2016,2177,40):
        star = c.beginPath()
        for i in range(10):
            a = math.pi*i/5
            radius = 17 if i%2==0 else 7.6
            (star.lineTo if i else star.moveTo)(x+radius*math.sin(a),H-297+radius*math.cos(a))
        star.close()
        c.setFillColor(HexColor(ink))
        c.drawPath(star,stroke=0,fill=1)


c.saveState()
c.scale(landscape(A0)[0]/W,landscape(A0)[1]/H)
rect(0,0,W,H,paper)
rect(0,0,W,310,ink)
text(78,58,"APPLIED MACHINE LEARNING     /     AMAZON REVIEWS 2023     /     ELECTRONICS",26,mint,True)
text(72,146,"Can personal taste improve",82,white,True)
text(72,228,"a trending list?",84,gold,True)
text(78,278,"Emad Iqbal    /    00000582353    /    School of Interdisciplinary Engineering and Sciences (SINES), NUST",26,white,False,1770)
headphones()

for left,tag,title,body in [
    (78,"01   THE PROBLEM","One rating, no neighbor",
     "If I like a pair of earbuds, what should I see next? Matching me to shoppers with two products in common fails after my first review."),
    (844,"02   THE FIRST ATTEMPT","Group similar shoppers",
     "I clustered shoppers by rating habits and categories. The groups gave no clear ranking gain. I then restored all 13.1 million training reviews."),
    (1610,"03   THE NEW QUESTION","Do interests outlast trends?",
     "I tested whether product descriptions could carry a shopper’s interests across years while popular products change over days.")]:
    text(left,371,tag,24,teal,True)
    text(left,418,title,36,ink,True,688)
    assert paragraph(left,464,body,682,26)<607

def arrow(x,y,xx,yy):
    c.setLineWidth(4)
    c.setStrokeColor(HexColor(teal))
    c.line(x,H-y,xx,H-yy)
    import math
    angle=math.atan2(yy-y,xx-x)
    for a in (angle-.48,angle+.48):
        c.line(xx,H-yy,xx-17*math.cos(a),H-yy+17*math.sin(a))

def step(x,y,w,title,detail,dark=False):
    rect(x,y,w,115,ink if dark else "#E0F4EB",17)
    text(x+23,y+45,title,29,white if dark else teal,True,w-46)
    text(x+23,y+85,detail,24,mint if dark else ink,False,w-46)

rect(68,612,2250,409,white,30)
text(106,668,"04   HOW I BUILT THE TEN PICKS",25,teal,True)
step(106,703,505,"Shopper’s favorites","Earlier four- and five-star reviews")
step(106,840,505,"Everyone’s favorites","Earlier positive reviews by product")
step(683,703,548,"MiniLM text embeddings","Weight past interests with a 730-day half-life")
step(683,840,548,"Recent popularity","Halve each review’s weight every 10 days")
step(1310,771,466,"Personalized score","Boost similar products",True)
step(1848,771,431,"Top ten","Exclude all reviewed items",True)
for y in (760,897):
    arrow(612,y,674,y)
    arrow(1232,y,1301,828)
arrow(1777,828,1839,828)
text(1310,726,"When cosine similarity reaches 0.5, multiply popularity by 1 + 2 × similarity.",23,muted,False,960)
text(1310,937,"No positive history? Start with the same 10-day popularity list.",24,muted,False,958)

text(80,1084,"05   WHAT COUNTED AS A HIT?",25,teal,True)
text(80,1138,"210 of 5,000 shoppers",47,ink,True)
assert paragraph(80,1186,"I hid later reviews and made ten picks per shopper. A hit meant at least one pick later earned four or five stars. The 10-day trend alone reached 200 shoppers.",900,27)<1338
assert paragraph(80,1370,"I compared 288 personalized settings. I chose one per trend window before scoring these 5,000 separate validation shoppers.",907,26)<1478

rect(1044,1055,1274,419,white,26)
text(1080,1105,"06   DOES PERSONALIZATION HELP AT EACH WINDOW?",24,teal,True)
text(1080,1150,"NDCG@10 rewards earlier matches. Higher scores are better.",25,muted)
for x,label in [(1080,"Half-life"),(1280,"Trend"),(1495,"Personalized"),(1780,"Gain and 95% interval")]:
    text(x,1200,label,24,ink,True)
def axis(v):
    return 1950+v*226000
rect(1060,1271,1240,49,"#FFF1CF",8)
rect(1949,1219,2,203,"#637A79")
for j,d in enumerate([7,10,14,21]):
    a,b=rows[f"pop_{d}"],rows[f"semantic_{d}"]
    y=1252+j*52
    for x,label in [(1080,f"{d} days"),(1280,a["ndcg10"]),(1495,b["ndcg10"])]:
        text(x,y,label,26,ink,d==10)
    l,r=[axis(float(b[key])) for key in ("lo_matched","hi_matched")]
    rect(l,y-12,r-l,5,teal)
    dot(axis(float(b["gain_matched"])),y-10,11,teal)
text(1770,1447,"−0.0007",19,muted)
text(1943,1447,"0",19,muted)
text(2200,1447,"+0.0014",19,muted)
rect(0,1506,W,H-1506,ink)
text(80,1564,"I chose the 10-day model for the storefront.",41,gold,True)
assert paragraph(80,1610,"NDCG rose 5.7% over 10-day popularity in this exploratory comparison. The planned 14-day comparison was inconclusive. I found no clear lead over 14-day popularity for the selected model either.",1990,25,white)<1680
url="https://github.com/emad-malik/shelf-signal"
qr=QrCodeWidget(url,barWidth=136,barHeight=136)
drawing=Drawing(136,136)
drawing.add(qr)
rect(2165,1527,136,136,white,6)
renderPDF.draw(drawing,c,2165,H-1663)
c.linkURL(url,(2165,H-1663,2301,H-1527))
c.restoreState()
c.save()
import pypdfium2 as pdfium
doc=pdfium.PdfDocument(str(folder/"Emad_Iqbal_Poster.pdf"))
doc[0].render(scale=2000/doc[0].get_width()).to_pil().save(folder/"preview.png")
doc.close()
