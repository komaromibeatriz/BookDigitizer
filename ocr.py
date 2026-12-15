import re
import cv2
import numpy as np
from difflib import SequenceMatcher
from dataclasses import dataclass
import pytesseract
from pytesseract import Output
from config import TESSERACT, LANG, TEXT_SIMILARITY
from pathlib import Path

if Path(TESSERACT).exists():
    pytesseract.pytesseract.tesseract_cmd=TESSERACT

@dataclass
class Word:
    text: str
    x: int
    y: int
    w: int
    h: int
    line: tuple
    confidence: float = 100
    is_footer: bool = False

def _read_footer(gray):
    """Isolate a small centered page number, excluding decorative dashes."""
    h,w = gray.shape
    x0,y0 = int(.35*w),int(.91*h)
    roi = gray[y0:,x0:int(.65*w)]
    stats = cv2.connectedComponentsWithStats(np.uint8(roi < 207))[2][1:]
    digits = [(x,y,x+b,y+a) for x,y,b,a,area in stats
              if .006*h < a < .025*h and b < .035*w and area > 30]
    if not 1 <= len(digits) <= 4:
        return None
    x,y = np.min(digits,axis=0)[:2]
    right,bottom = np.max(digits,axis=0)[2:]
    if right-x > .10*w or bottom-y > .025*h:
        return None
    crop = roi[max(0,y-8):bottom+8,max(0,x-12):right+12]
    crop = cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
    text = pytesseract.image_to_string(crop,lang=LANG,
              config="--psm 8 -c tessedit_char_whitelist=0123456789").strip()
    if not re.fullmatch(r"[0-9]{1,4}",text) or len(text) < len(digits):
        return None
    return Word(text,int(x0+x),int(y0+y),int(right-x),int(bottom-y),(-1,0,0),is_footer=True)

def _retry_word(gray,word):
    """Recheck a possible stem mistaken for a slash, bar or bracket."""
    if word.confidence >= 85 or not re.fullmatch(
            r"[|/\\\[{][a-zA-Z]{3,}|[a-zA-Z]{3,}[|\]}]",word.text):
        return
    pad = round(.3*word.h)
    crop = gray[max(0,word.y-pad):word.y+word.h+pad,
                max(0,word.x-pad):word.x+word.w+pad]
    data = pytesseract.image_to_data(crop,lang=LANG,config="--psm 8",output_type=Output.DICT)
    for candidate,score in zip(data["text"],data["conf"]):
        if (float(score) > word.confidence and candidate.isalpha()
                and len(candidate) == len(word.text)
                and sum(a != b for a,b in zip(candidate,word.text)) == 1):
            word.text,word.confidence = candidate,float(score)
            return

def read_page(page):
    gray=cv2.cvtColor(page,cv2.COLOR_BGR2GRAY)
    footer=_read_footer(gray)
    # Strengthen fine serifs while retaining grayscale edges for Tesseract.
    ink=cv2.erode(gray,np.ones((2,2),np.uint8))
    ink=cv2.GaussianBlur(ink,(5,5),1.2)
    data=pytesseract.image_to_data(ink,lang=LANG,
                                   config="--psm 3",output_type=Output.DICT)
    words=[]
    for i,raw in enumerate(data["text"]):
        text=raw.strip()
        if not text or (float(data["conf"][i])<20 and not re.search(r"[a-zA-Z]{3}",text)):
            continue
        if text in ("‘","’","'") and float(data["conf"][i]) < 50:
            continue
        line=tuple(data[k][i] for k in ("block_num","par_num","line_num"))
        word=Word(text,*[int(data[k][i]) for k in ("left","top","width","height")],
                  line,float(data["conf"][i]))
        if (footer and abs(word.y-footer.y) < 1.5*footer.h and
                abs(word.x+word.w/2-gray.shape[1]/2) < .15*gray.shape[1]):
            continue
        _retry_word(gray,word)
        words.append(word)
    if footer:
        words.append(footer)
    return words

def normalize(text):
    return re.sub(r"[^a-z0-9]","",text.lower())

def same_text(a,b):
    a,b=normalize(a),normalize(b)
    if min(len(a),len(b))<100: return False
    return SequenceMatcher(None,a,b,autojunk=False).ratio() >= TEXT_SIMILARITY

def sentences(words):
    result=[]; start=0
    for i,w in enumerate(words):
        if re.search(r'[.!?][”"’\']*$',w.text):
            # Keep a question/exclamation and its short dialogue tag together.
            if (re.search(r'[!?][”"]$',w.text) and i+2 < len(words)
                    and words[i+2].line == w.line
                    and words[i+1].text.isalpha()
                    and re.fullmatch(r'(said|asked|whispered|replied|shouted|murmured)[.,]?',
                                     words[i+2].text,re.I)):
                continue
            result.append(list(range(start,i+1))); start=i+1
    if start<len(words): result.append(list(range(start,len(words))))
    return result

def sentence_at(words, groups, point):
    """Choose the closest line above the visible tip, then the word at its x."""
    x,y = point
    lines = {}
    for group,indices in enumerate(groups):
        for i in indices:
            w = words[i]
            if w.h > 0 and any(c.isalnum() for c in w.text):
                lines.setdefault(w.line,[]).append((w,group))
    best = None
    for line in lines.values():
        height = np.median([w.h for w,_ in line])
        bottom = np.median([w.y+w.h for w,_ in line])
        gap = y-bottom
        if not -.18*height <= gap <= 1.8*height:
            continue
        dx,group = min((max(w.x-x,0,x-w.x-w.w),g) for w,g in line)
        if dx > 2.5*height:
            continue
        rank = (abs(gap),dx,group)
        if best is None or rank < best:
            best = rank
    return best[2] if best is not None else None

def printed_number(words):
    from config import PAGE_WIDTH, PAGE_HEIGHT
    for word in words:
        if word.is_footer:
            return int(word.text)
    candidates = [w for w in words if re.fullmatch(r"[0-9]{1,4}",w.text)
                  and w.y > .83*PAGE_HEIGHT
                  and .25*PAGE_WIDTH < w.x+w.w/2 < .75*PAGE_WIDTH
                  and sum(v.line==w.line for v in words)==1]
    return int(max(candidates,key=lambda w:w.y).text) if candidates else None

def partial_match(a,b):
    # Shared character shingles tolerate cropped edges and OCR errors.
    a,b=normalize(a),normalize(b)
    if min(len(a),len(b))<180: return False
    def grams(s): return {s[i:i+7] for i in range(len(s)-6)}
    x,y=grams(a),grams(b)
    return len(x&y)/max(1,min(len(x),len(y)))>.48

def quality(words):
    from config import PAGE_WIDTH, PAGE_HEIGHT
    body=[w for w in words if w.y<.85*PAGE_HEIGHT]
    if len(body)<45: return None
    clipped=sum(w.x<.015*PAGE_WIDTH or w.x+w.w>.985*PAGE_WIDTH
                or w.y<.015*PAGE_HEIGHT for w in body)
    if clipped>max(3,.035*len(body)): return None
    number=printed_number(words)
    if min(w.y for w in body)<.025*PAGE_HEIGHT: return None
    return len(body)+ (100 if number is not None else 0)-clipped*8
