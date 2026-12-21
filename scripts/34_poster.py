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
assert rows["control"]["products"] == rows["fixed"]["products"] == 4753
assert not report["paired"]["fixed-control"]["sparse_recall"]["ci_excludes_zero"]
assert not report["paired"]["adaptive-fixed"]["ndcg"]["ci_excludes_zero"]
assert rows["trending"]["all"]["ndcg"] == max(r["all"]["ndcg"] for r in rows.values())
for face, filename in [("Book","Vera.ttf"),("Bold","VeraBd.ttf")]:
    pdfmetrics.registerFont(TTFont(face, str(Path(reportlab.__file__).parent/"fonts"/filename)))

W,H = landscape(A1)
c = Canvas(str(folder/"Emad_Iqbal_Poster.pdf"), pagesize=(W,H), invariant=1)
c.setTitle("One review. What should we recommend next?")
c.setAuthor("Emad Iqbal")
ink, muted, paper, white = "#102C35","#344F55","#FAF7EE","#FFFFFF"
teal, mint, gold, orange = "#006759","#8CEAC7","#FFCC65","#B14421"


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
text(78,67,"APPLIED MACHINE LEARNING    /    AMAZON ELECTRONICS",27,mint,True)
text(75,176,"One review.",96,gold,True)
text(75,275,"What should we recommend next?",88,white,True,1780)
text(78,355,"Emad Iqbal    /    00000582353    /    School of Interdisciplinary Engineering and Sciences (SINES), NUST",28,white,False,1770)
headphones()

steps = [
    ("01   THE SHOPPER","A great pair of headphones",
     "Imagine a shopper who left one five-star review. Our original system needed two products in common to find a similar reviewer. With one review, it had no match."),
    ("02   THE IDEA","Find people with similar tastes",
     "We grouped people by what they reviewed and how they rated it. Even without a shared product, a shopper could get picks from the group’s recent favorites."),
    ("03   THE TEST","Look ahead in time",
     "Using past reviews, we made a list of ten new picks for each of 53,508 people. We counted a hit when someone later gave a product on their list four or five stars.")
]
for x,(label,title,body) in zip([78,847,1616],steps):
    text(x,483,label,26,teal,True)
    text(x,546,title,39,ink,True,685)
    assert paragraph(x,603,body,681,29)<803
for x in (805,1574):
    rect(x,468,2,290,"#D4D9CE")

rect(55,816,W-110,474,white,28)
text(96,891,"Recent favorites predicted the most hits with just 17 products",47,ink,True,2170)
text(97,950,"Across all ten-item lists",26,muted,True)
text(840,950,"People with a hit",26,muted,True)
text(1610,950,"Different products shown",26,muted,True)
for i,(label,key) in enumerate([("Recent favorites","trending"),
                                ("Add one pick from similar reviewers*","control"),
                                ("Also use customer groups","fixed")]):
    y = 1005+78*i
    row = rows[key]
    text(96,y+14,label,31,ink,True,700)
    for x,value,maximum,color in [(840,row["all"]["hit_users"],1800,teal),
                                  (1610,row["products"],5000,orange)]:
        rect(x,y-15,462,32,"#EBEFEC",5)
        rect(x,y-15,462*value/maximum,32,color)
        text(x+485,y+14,f"{value:,}",36,color,True)
text(96,1248,"* When a match existed, one pick came from similar reviewers. This change alone expanded the range from 17 products to 4,753.",26,muted,False,2185)

rect(0,1330,W,H-1330,ink)
text(78,1398,"Did groups help shoppers with little history?",42,mint,True,1730)
a,b = [rows[k]["1-2"]["recall"] for k in ("control","fixed")]
body = (f"For 4,251 people with one or two reviews, the average share of future favorites we predicted rose from {a:.2%} to {b:.2%} "
        "when we added groups. That difference could be due to chance. Start with recent favorites and add a neighbor pick when variety matters.")
assert paragraph(78,1454,body,1920,29,white)<1555
text(78,1591,"We tested K-means, Gaussian mixtures, HDBSCAN, autoencoder + K-means and DEC. Validation chose 25% DEC group weight and 75% recent trends.",22,mint,False,1950)
text(78,1626,"Review weight halved every 60 days. Changing weights by history gave no clear gain. DEC reached its training limit. This test period was used before.",22,white,False,1950)
text(78,1660,"Source  /  McAuley Lab, Amazon Reviews 2023 · Electronics sample · 990,029 reviews · Paired 95% bootstrap intervals · Reviews are a proxy for interest.",22,white,False,1950)
url = "https://github.com/emad-malik/amazon-reviews-ml"
rect(2074,1373,213,213,white,10)
qr = QrCodeWidget(url,barWidth=210,barHeight=210)
drawing = Drawing(210,210)
drawing.add(qr)
renderPDF.draw(drawing,c,2075,H-1584)
c.linkURL(url,(2074,H-1586,2287,H-1373))
text(2074,1630,"Code & results",26,gold,True,213)
c.save()
