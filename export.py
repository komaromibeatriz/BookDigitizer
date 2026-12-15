import json, textwrap
import cv2
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
from config import OUTPUT

def safe(text):
    return text.encode("cp1252",errors="replace").decode("cp1252")

def reading_text(words,paragraphs=False):
    """Rejoin line-end syllables without changing boxes on the scanned page."""
    parts=[]
    prev=None
    for word in words:
        if prev is not None:
            if (prev.line != word.line and prev.text.endswith("-")
                    and prev.text[:-1].isalpha() and word.text[:1].islower()):
                parts[-1]=parts[-1][:-1]
            elif paragraphs and prev.line[:2] != word.line[:2]:
                parts.append("\n")
            else:
                parts.append(" ")
        parts.append(word.text)
        prev=word
    return "".join(parts)

def export(pages,marks,fallbacks=None):
    fallbacks=fallbacks or {}
    OUTPUT.mkdir(exist_ok=True)
    folder=OUTPUT/"pages"; folder.mkdir(exist_ok=True)
    for old in folder.glob("page_*.png"): old.unlink()
    pdf=canvas.Canvas(str(OUTPUT/"book.pdf"),pagesize=A4)
    W,H=A4
    for i,p in enumerate(pages):
        img=p.image.copy()
        layer=img.copy()
        for (page_id,group),t in marks.items():
            if page_id!=i or group<0: continue
            by_line={}
            for j in p.groups[group]:
                word=p.words[j]
                by_line.setdefault(word.line,[]).append(word)
            for row in by_line.values():
                start=(min(w.x for w in row)-5,min(w.y for w in row)-3)
                end=(max(w.x+w.w for w in row)+5,max(w.y+w.h for w in row)+3)
                cv2.rectangle(layer,start,end,(100,240,255),-1)
        img=cv2.min(img,layer)
        cv2.imwrite(str(folder/f"page_{i+1:03}.png"),img)
        h,w=img.shape[:2]; s=min((W-36)/w,(H-55)/h)
        x=(W-w*s)/2; y=(H-h*s)/2+8
        pdf.drawImage(ImageReader(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))),x,y,w*s,h*s)
        # Invisible OCR layer: search and copy text from the scanned page.
        obj=pdf.beginText(); obj.setTextRenderMode(3)
        for word in p.words:
            obj.setFont("Helvetica",max(1,word.h*s*.8))
            obj.setTextOrigin(x+word.x*s,y+(h-word.y-word.h)*s)
            obj.textOut(safe(word.text)+" ")
        pdf.drawText(obj)
        pdf.setFont("Helvetica",9); pdf.drawCentredString(W/2,15,f"Book page {p.number if p.number is not None else i+1}")
        pdf.showPage()
    entries=[]
    pdf.setFont("Helvetica-Bold",20); pdf.drawString(35,H-50,"My Reading Highlights")
    y=H-80
    for (i,g),t in sorted(marks.items(),key=lambda z:z[1]):
        if g<0: continue
        p=pages[i]; text=reading_text(p.words[j] for j in p.groups[g])
        entries.append(dict(page=p.number if p.number is not None else i+1,time_seconds=round(t,2),text=text))
        lines=textwrap.wrap(safe(text),90)
        for k,line in enumerate([f"Page {p.number if p.number is not None else i+1} | {t:.1f} s"]+lines):
            if y<45:
                pdf.showPage(); y=H-45
            pdf.setFont("Helvetica-Bold" if k==0 else "Helvetica",10)
            pdf.drawString(35,y,line); y-=15
        y-=15
    if not entries and fallbacks:
        pdf.setFont("Helvetica",10)
        pdf.drawString(35,y,"Selected area above the fingertip on the scanned page")
    if not entries and not fallbacks:
        pdf.setFont("Helvetica",11); pdf.drawString(35,y,"No confirmed highlights.")
    for (i,_), (frame,tip,when) in fallbacks.items():
        # A low-confidence OCR match should never erase the user's selection.
        # Keep the clean scan for context and crop before drawing the overlay.
        h0,w0=frame.shape[:2]
        x=int(tip[0]*w0); y0=int(tip[1]*h0)
        overlay=frame.copy()
        x1=max(0,x-int(.26*w0)); x2=min(w0,x+int(.26*w0))
        y1=max(0,y0-int(.035*h0)); y2=min(h0,y0)
        crop=frame[y1:y2,x1:x2].copy()
        cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,235,255),-1)
        frame=cv2.addWeighted(overlay,.24,frame,.76,0)
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,170,255),max(2,w0//250))
        cv2.circle(frame,(x,y0+10),8,(0,0,255),-1)
        fallback_path=OUTPUT/"highlight_fallback.png"
        cv2.imwrite(str(fallback_path),frame)
        crop_path=OUTPUT/"highlight_crop.png"
        if not cv2.imwrite(str(crop_path),crop):
            raise OSError(f"Could not save highlight crop: {crop_path}")
        s=min((W-50)/w0,(H-105)/h0)
        pdf.drawImage(ImageReader(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))),
                      (W-w0*s)/2,25,w0*s,h0*s)
        pdf.showPage()
        pdf.setFont("Helvetica-Bold",14)
        pdf.drawString(35,H-50,"Selected passage crop")
        crop_h,crop_w=crop.shape[:2]
        crop_scale=min((W-70)/crop_w,(H-110)/crop_h)
        pdf.drawImage(ImageReader(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))),
                      (W-crop_w*crop_scale)/2,H-75-crop_h*crop_scale,
                      crop_w*crop_scale,crop_h*crop_scale)
        entries.append(dict(page=pages[i].number if pages[i].number is not None else i+1,
                            time_seconds=round(when,2),text="Visual selection from scanned page",
                            fallback_image=fallback_path.name,crop_image=crop_path.name))
    pdf.showPage(); pdf.save()
    (OUTPUT/"highlights.json").write_text(json.dumps(entries,indent=2,ensure_ascii=False),encoding="utf-8")
    sections=[]
    for i,p in enumerate(pages):
        body=(w for w in p.words if not w.is_footer)
        sections.append(f"--- PAGE {p.number or i+1} ---\n"+reading_text(body,paragraphs=True))
    (OUTPUT/"extracted_text.txt").write_text("\n\n".join(sections),encoding="utf-8")
