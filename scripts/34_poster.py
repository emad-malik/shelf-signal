"""Render the A1 landscape poster with embedded fonts and vector artwork."""
import json
from pathlib import Path

import reportlab
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPDF
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A1, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

root = Path(__file__).resolve().parents[1]
folder = root / "results/hybrid"
report = json.loads((folder/"replay.json").read_text())
rows = report["rows"]
assert report["selection"]["fixed"] == "dec_k10/0.25"
assert not report["paired"]["fixed-control"]["sparse_recall"]["ci_excludes_zero"]
assert rows["trending"]["all"]["ndcg"] == max(r["all"]["ndcg"] for r in rows.values())
for face, filename in [("Book","Vera.ttf"),("Bold","VeraBd.ttf")]:
    pdfmetrics.registerFont(TTFont(face, str(Path(reportlab.__file__).parent/"fonts"/filename)))

W,H = landscape(A1)
c = Canvas(str(folder/"Emad_Iqbal_Poster.pdf"), pagesize=(W,H), invariant=1)
c.setTitle("One review. What should we recommend next?")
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


rect(0,0,W,H,paper)
rect(0,0,W,410,ink)
text(78,67,"APPLIED MACHINE LEARNING    /    AMAZON REVIEWS 2023    /    ELECTRONICS",27,mint,True)
text(75,176,"One review.",96,gold,True)
text(75,275,"What should we recommend next?",88,white,True,1780)
text(78,355,"Emad Iqbal    /    00000582353    /    School of Interdisciplinary Engineering and Sciences (SINES), NUST",28,white,False,1770)
headphones()

steps = [
    ("01   THE SHOPPER","A great pair of headphones",
     "Imagine a shopper who left one five-star review. Our original system needed two products in common to find a similar reviewer. With one review, it had no match."),
    ("02   THE IDEA","Find people with similar tastes",
     "We grouped people by what they reviewed and how they rated it. Even without a shared product, a shopper could get picks from the group’s recent favorites."),
    ("03   THE RESULT","Recent favorites ranked best",
     f"Across {rows['fixed']['all']['users']:,} shoppers, one pick from similar reviewers widened the range from {rows['trending']['products']} products to {rows['control']['products']:,}. Grouping showed no clear gain for shoppers with little history.")
]
for x,(label,title,body) in zip([78,847,1616],steps):
    text(x,483,label,26,teal,True)
    text(x,546,title,39,ink,True,685)
    assert paragraph(x,603,body,681,29)<803
for x in (805,1574):
    rect(x,468,2,290,"#D4D9CE")

def arrow(x1, x2, y):
    """Rightward connection in poster coordinates."""
    rect(x1, y-3, x2-x1-16, 6, teal)
    tip = c.beginPath()
    tip.moveTo(x2, H-y)
    tip.lineTo(x2-21, H-y+13)
    tip.lineTo(x2-21, H-y-13)
    tip.close()
    c.setFillColor(HexColor(teal))
    c.drawPath(tip, stroke=0, fill=1)


rect(55,810,W-110,814,white,32)
text(100,894,"How the hybrid recommender builds a list",54,ink,True,1800)
text(103,954,"We split 990,029 reviews by date and checked our picks against later four- and five-star reviews.",29,muted)

# One history feeds three independent signals. A shopper can have no eligible neighbor.
rect(100,1096,384,400,"#FFF1CF",26)
for i in range(3):
    y = 1140+i*30
    rect(220,y,142,32,ink)
    c.setFillColor(HexColor(ink))
    c.ellipse(220,H-y-46,362,H-y-18,stroke=0,fill=1)
    c.setStrokeColor(HexColor("#FFF1CF"))
    c.setLineWidth(4)
    c.ellipse(220,H-y-14,362,H-y+14,stroke=1,fill=1)
text(140,1318,"Past reviews",39,ink,True,304)
text(140,1379,"Star ratings",30,muted)
text(140,1422,"Product categories",30,muted)
text(140,1465,"Review dates",30,muted)

rect(531,1113,6,395,teal)
rect(484,1293,52,6,teal)
for y in (1113,1334,1508):
    arrow(531,583,y)
    arrow(1657,1744,y)
dot(534,1296,9,teal)

rect(590,1007,1067,229,"#E1F5EC",22)
text(625,1059,"Group shoppers by taste",36,teal,True)
text(625,1104,"PCA reduced each shopper’s profile to 20 components.",29,ink)
text(625,1148,"We tested K-means, Gaussian mixture models (GMM), HDBSCAN,",28,ink)
text(625,1192,"autoencoder + K-means and deep embedded clustering (DEC).",28,ink)

rect(590,1257,1067,155,"#E1F5EC",22)
text(625,1309,"Rank recent favorites",36,teal,True)
text(625,1352,"Count four- and five-star reviews within each group and across",29,ink)
text(625,1389,"all shoppers. Halve each review’s weight every 60 days.",29,ink)

rect(590,1433,1067,149,"#E1F5EC",22)
text(625,1483,"User-based collaborative filtering",36,teal,True)
text(625,1525,"Compare ratings with people who reviewed at least two of the",29,ink)
text(625,1562,"same products. Skip this step if there’s no match.",29,ink)

rect(1752,1007,532,575,ink,26)
text(1790,1079,"Ten new picks",45,gold,True)
text(1790,1144,"First pick",31,mint,True)
paragraph(1790,1189,"Use one suggestion from similar reviewers if a match exists.",454,29,white)
text(1790,1328,"Remaining picks",31,mint,True)
assert paragraph(1790,1373,"Validation favored DEC with ten groups. Blend the group’s favorites (25%) with overall trends (75%). Exclude items already reviewed.",454,28,white)<1564

url = "https://github.com/emad-malik/amazon-reviews-ml"
text(1874,908,"Code & results",25,teal,True,230)
qr = QrCodeWidget(url,barWidth=162,barHeight=162)
drawing = Drawing(162,162)
drawing.add(qr)
renderPDF.draw(drawing,c,2125,H-986)
c.linkURL(url,(1874,H-986,2287,H-824))
c.save()
