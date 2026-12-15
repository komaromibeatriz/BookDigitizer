import cv2
import mediapipe as mp
import numpy as np
from config import HOLD_SECONDS

def fingertip(frame,points):
    """Find the upper edge of the index finger near MediaPipe's nail landmark."""
    x,y = points[8]
    length = np.linalg.norm(points[8]-points[7])
    if length < 8:
        return points[8]
    # Measure chroma relative to the paper above the finger. This avoids
    # treating the dark strokes of the print as the top of the finger.
    h,w = frame.shape[:2]
    x0,x1 = max(0,round(x-.20*length)),min(w,round(x+.20*length))
    y0,y1 = max(0,round(y-.95*length)),min(h,round(y+.35*length))
    if x1 <= x0 or y1-y0 < length:
        return points[8]
    cr = cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2YCrCb)[:,:,1]
    profile = cr.mean(axis=1)
    window = max(2,round(.08*length))
    paper = np.median(profile[:2*window])
    finger = np.percentile(profile[-4*window:],75)
    edge = y-.22*length
    if finger-paper >= 2.5:
        mask = profile > paper+.48*(finger-paper)
        runs = np.flatnonzero(np.convolve(mask,np.ones(window),'valid') == window)
        if len(runs) and y-.74*length <= y0+runs[0] <= y+.15*length:
            edge = y0+runs[0]
    return np.float32((x,edge))

class HandTracker:
    def __init__(self):
        self.hands=mp.solutions.hands.Hands(
            static_image_mode=False,max_num_hands=2,
            min_detection_confidence=.35,min_tracking_confidence=.35)
    def detect(self,frame):
        result=self.hands.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        h,w=frame.shape[:2]; found=[]
        for hand in result.multi_hand_landmarks or []:
            pts=np.float32([(v.x*w,v.y*h) for v in hand.landmark])
            def extended(tip,pip):
                return np.linalg.norm(pts[tip]-pts[0]) > 1.04*np.linalg.norm(pts[pip]-pts[0])
            pointing=extended(8,6) and sum(extended(t,p) for t,p in [(12,10),(16,14),(20,18)])<=2
            found.append((pts,pointing))
        return found
    def close(self): self.hands.close()

class Hold:
    def __init__(self): self.key=None; self.start=0
    def update(self,key,t):
        if key is None or key!=self.key:
            self.key=key; self.start=t; return False
        return t-self.start>=HOLD_SECONDS
