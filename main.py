import argparse
from dataclasses import dataclass
import cv2
import numpy as np
from config import *
from vision import *
from ocr import read_page, same_text, partial_match, printed_number, sentences, sentence_at
from gesture import HandTracker, Hold, fingertip
from export import export

@dataclass
class Page:
    image: np.ndarray
    words: list
    groups: list
    features: tuple
    text: str
    number: int | None
    score: float
    correction: np.ndarray | None = None

def frames(video):
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise RuntimeError(f"Cannot open {video}")
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    step=max(1,round(fps/SAMPLE_FPS))
    index=0
    try:
        while cap.grab():
            index+=1
            if (index-1)%step: continue
            ok,frame=cap.retrieve()
            if ok:
                scale=min(1.,PREVIEW_WIDTH/frame.shape[1])
                yield (index-1)/fps, frame, cv2.resize(frame,None,fx=scale,fy=scale),scale
    finally:
        cap.release()

def scan(frame,small,scale):
    quads,edges=detect_pages(small)
    result=[]
    for q in quads:
        # Reject degenerate or implausibly wide page candidates.
        width=(np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2
        height=(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2
        if height<1 or not .42<width/height<1.1: continue
        img,H=warp_page(frame,q/scale)
        H=H@np.diag([1/scale,1/scale,1.])
        result.append((img,H,q))
    return result,edges

def save_candidate(img,pages):
    # Register video frames in the original perspective-corrected coordinates.
    # Only the chosen scans need the more expensive nonlinear text correction.
    f = features(img)
    flat,correction = flatten_page(img)
    words = read_page(flat)
    number = printed_number(words)
    # A supporting thumb can leave a pale outline in a blank footer corner.
    # Keep any corner containing print or other high-contrast content.
    if number is not None:
        for corner in (flat[int(.905*PAGE_HEIGHT):,:PAGE_WIDTH//3],
                       flat[int(.905*PAGE_HEIGHT):,2*PAGE_WIDTH//3:]):
            if np.mean(corner[:,:,0] < 145) < .001:
                corner[:] = 255
    for word in words:
        if number is not None and word.text == str(number) and word.y > .83*PAGE_HEIGHT:
            word.is_footer = True
    body = [i for i,w in enumerate(words) if not w.is_footer]
    readable = [words[i] for i in body if words[i].confidence >= 55
                and any(c.isalpha() for c in words[i].text)]
    if len(readable) < 30:
        print("Rejected: too little readable page text",flush=True)
        return
    text = " ".join(words[i].text for i in body)
    groups = [[body[j] for j in g] for g in sentences([words[i] for i in body])]
    score = sum(w.confidence for w in readable)/100 + min(sharpness(img),500)/50
    if number is not None:
        score += 5
    new = Page(flat,words,groups,f,text,number,score,correction)
    for i,p in enumerate(pages):
        if (number is not None and number == p.number or partial_match(text,p.text)
                or same_text(text,p.text) or register(f,p.features)[0] is not None):
            if score > p.score:
                pages[i] = new
                print(f"Improved page {number or i+1}",flush=True)
            return
    pages.append(new)
    print(f"Saved page {number or len(pages)}",flush=True)

def capture(video,preview):
    pages=[]; prev=None; start=None; last=-10; stable_count=None
    best=[]; scores=[]
    for t,frame,small,scale in frames(video):
        _,blur,_,_=preprocess(small)
        motion=0 if prev is None else cv2.absdiff(blur,prev).mean()
        prev=blur
        current,edges=scan(frame,small,scale)
        if motion>MOTION_THRESHOLD or len(current)!=2:
            start=None; stable_count=None; best=[]; scores=[]
        else:
            if start is None or stable_count!=len(current):
                start=t; stable_count=len(current)
                best=[None]*len(current); scores=[-1]*len(current)
            for i,(img,H,q) in enumerate(current):
                val=sharpness(img)
                if val>scores[i]: best[i]=img; scores[i]=val
            if t-start>=STABLE_SECONDS and t-last>=1.0:
                for img in best:
                    if img is not None: save_candidate(img,pages)
                last=t; best=[]; scores=[]; start=None; stable_count=None
                if EXPECTED_PAGES and len(pages)>=EXPECTED_PAGES:
                    break
        if preview:
            for img,H,q in current: cv2.polylines(small,[q.astype(int)],True,(0,255,0),2)
            cv2.putText(small,f"SCAN | Pages {len(pages)} | Motion {motion:.1f}",(10,30),0,.55,(0,255,0),2)
            cv2.imshow("Book digitizer",small)
            cv2.imshow("Canny and Hough",draw_lines(cv2.cvtColor(blur,cv2.COLOR_GRAY2BGR),edges))
            if cv2.waitKey(1)&255==ord("q"): break
    if all(p.number is not None for p in pages): pages.sort(key=lambda p:p.number)
    return pages

def locate_pointer(frame,small,scale,tip,pages):
    """Project the live fingertip onto the clean scan before looking up text."""
    quads,_ = detect_pages(small)
    for q in quads:
        if cv2.pointPolygonTest(q,tuple(map(float,tip)),False) < 0:
            continue
        img,H = warp_page(frame,q/scale)
        point = transform_point(H,tip/scale)
        if not .05*PAGE_HEIGHT < point[1] < .90*PAGE_HEIGHT:
            continue
        f = features(img)
        matches = [register(f,page.features) for page in pages]
        i = max(range(len(matches)),key=lambda k:matches[k][1])
        registration,_ = matches[i]
        if registration is None:
            continue
        page = pages[i]
        x,y = flatten_point(transform_point(registration,point),page.correction)
        if .07*PAGE_WIDTH < x < .95*PAGE_WIDTH and .05*PAGE_HEIGHT < y < .90*PAGE_HEIGHT:
            group = sentence_at(page.words,page.groups,(x,y))
            return i,group,(x,y)
    return None

def highlight(video,pages,preview):
    tracker = HandTracker()
    hold = Hold()
    marks,fallbacks = {},{}
    try:
        for t,frame,small,scale in frames(video):
            hands = tracker.detect(small)
            selection = None
            for pts,pointing in hands:
                if not pointing:
                    continue
                tip = fingertip(small,pts)
                selection = locate_pointer(frame,small,scale,tip,pages)
                if selection is not None:
                    break
            key = None
            if selection is not None:
                i,g,(x,y) = selection
                key = (i,g)
                if preview:
                    cv2.circle(small,tuple(np.rint(tip).astype(int)),4,(0,255,255),-1)
            if hold.update(key,t) and key is not None and not marks:
                if g is not None:
                    marks[key] = t
                    fallbacks.clear()
                    print(f"{t:.1f}s: OCR highlight on page {pages[i].number or i+1}",flush=True)
                    if not preview:
                        break
                elif not fallbacks:
                    # Crop the clean scan in page coordinates, without the hand.
                    fallbacks[(i,-1)] = (pages[i].image,(x/PAGE_WIDTH,y/PAGE_HEIGHT),t)
            if preview:
                label = f"HIGHLIGHT | Hands {len(hands)} | Marks {len(marks)}"
                cv2.putText(small,label,(10,30),0,.55,(0,255,0),2)
                if selection is not None and g is not None:
                    phrase = " ".join(pages[i].words[j].text for j in pages[i].groups[g])
                    cv2.putText(small,phrase[:65],(10,60),0,.45,(0,255,255),1)
                cv2.imshow("Book digitizer",small)
                if cv2.waitKey(1)&255 == ord("q"):
                    break
    finally:
        tracker.close()
    return marks,fallbacks

def run(video,preview):
    print("PASS 1: scan",flush=True)
    try:
        pages=capture(video,preview)
        if not pages:
            print("No pages were captured. Check the video path and make sure the book is open and visible.")
            return
        if EXPECTED_PAGES and len(pages)!=EXPECTED_PAGES:
            print(f"Warning: found {len(pages)} distinct pages; expected {EXPECTED_PAGES}.",flush=True)
        print("PASS 2: highlights",flush=True)
        marks,fallbacks=highlight(video,pages,preview)
        export(pages,marks,fallbacks)
        print(f"Done: {len(pages)} pages, {len(marks)+len(fallbacks)} highlight(s). {OUTPUT}")
    finally:
        if preview: cv2.destroyAllWindows()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--video",default=None,help="Path to the source MP4/MOV video")
    parser.add_argument("--no-preview",action="store_true")
    args=parser.parse_args()
    video=args.video
    if video is None:
        video = VIDEO
        if not video.is_file():
            options = [p for p in (ROOT/"videos").iterdir()
                       if p.suffix.lower() in (".mp4",".mov") and p.is_file()]
            if len(options) == 1:
                video = options[0]
            else:
                parser.error(f'Video not found: {VIDEO}. Pass --video "full path".')
    run(video,SHOW_PREVIEW and not args.no_preview)
