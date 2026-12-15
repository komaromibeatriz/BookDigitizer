import cv2
import numpy as np
from config import PAGE_WIDTH, PAGE_HEIGHT

def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    return gray, blur, edges, closed

def draw_lines(frame, edges):
    result = frame.copy()
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 80,
                            minLineLength=60,maxLineGap=20)
    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0]:
            cv2.line(result,(x1,y1),(x2,y2),(0,255,0),1)
    return result

def _spread_edges(gray):
    """Intersect the two covers and the spine with the four paper edges."""
    h,w = gray.shape
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(gray)[0]
    if segments is None:
        return []
    vertical, horizontal = [], []
    lines = segments[:,0]
    lines = lines[np.max(np.abs(lines[:,:2]-lines[:,2:]),axis=1) > .06*min(w,h)]
    for x1,y1,x2,y2 in lines:
        dx,dy = x2-x1,y2-y1
        if abs(dy) > .06*h and abs(dx) < .30*abs(dy):
            vertical.append((abs(dy), (x1+x2)/2, (y1+y2)/2, dx/dy, x1-y1*dx/dy))
        if abs(dx) > .10*w and abs(dy) < .30*abs(dx):
            horizontal.append((abs(dx), min(x1,x2), max(x1,x2), dy/dx, y1-x1*dy/dx))

    # Each vertical is x = m*y + b. The gutter usually ends at the thumb.
    spine = max((v for v in vertical if .32*w < v[1] < .68*w), default=None)
    if spine is None or spine[0] < .18*h:
        return []
    length,mid,cy,_,_ = spine
    sides = [max((v for v in vertical if sign*(v[1]-mid) > .23*w
                  and abs(v[2]-cy) < .45*length), default=None) for sign in (-1,1)]
    if None in sides:
        return []
    left,right = sides
    anchor = max(left,spine,right)

    def corner(v, line):
        m,b = v[-2:]
        a,c = line[-2:]
        y = (a*b+c)/(1-a*m)
        return [m*y+b,y]

    rows = []
    for sign in (-1,1):
        y = anchor[2]+sign*anchor[0]/2
        candidates = [s for s in horizontal
                      if abs(s[3]*mid+s[4]-y) < .13*anchor[0]
                      and abs(s[3]*(s[1]+s[2])/2+s[4]-y) < .16*anchor[0]]
        def edge(a,b):
            def overlap(s):
                return min(b,s[2])-max(a,s[1])
            best = max(candidates,key=overlap,default=None)
            return best if best and overlap(best) > .24*(b-a) else None
        l,r = edge(left[1],mid),edge(mid,right[1])
        if l is None and r is None:
            return []
        # A pointing hand can hide one bottom edge. Continue the other edge
        # across the gutter instead of tracing the hand or sleeve.
        l,r = l or r,r or l
        inner = np.mean([corner(spine,l),corner(spine,r)],axis=0)
        rows.append([corner(left,l),inner,corner(right,r)])
    top,bottom = rows
    return [np.float32([top[i],top[i+1],bottom[i+1],bottom[i]]) for i in (0,1)]

def detect_pages(frame):
    gray,blur,edges,_ = preprocess(frame)
    quads = _spread_edges(gray)
    if not quads:
        quads,_ = _detect_bright_pages(frame,blur,edges)
    # A threshold through the text or the shadow at the spine can cut off
    # half the page. Never stretch those partial contours to the full height.
    for tl,tr,br,bl in quads:
        if (abs(tl[1]-tr[1]) > .3*(tr[0]-tl[0]) or
                abs(bl[1]-br[1]) > .3*(br[0]-bl[0])):
            return [],edges
    return quads,edges

def _detect_bright_pages(frame, blur, edges):
    """Estimate the two page quadrilaterals in a bright, open book."""
    h,w = frame.shape[:2]
    # Paper is brighter than the background in the supplied video.
    otsu,_ = cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    level=max(otsu, float(np.percentile(blur,90))-20)
    mask=np.uint8(blur>=level)*255
    # Limit to the book band, not the bright sleeve below the book.
    coverage=(mask>0).mean(axis=1)
    coverage=np.convolve(coverage,np.ones(21)/21,mode="same")
    valid=np.flatnonzero(coverage>.55)
    if not len(valid): return [],edges
    runs=np.split(valid,np.where(np.diff(valid)>1)[0]+1)
    band=max(runs,key=len)
    if len(band)<.16*h: return [],edges
    top,bottom=int(band[0]),int(band[-1])
    mask[:max(0,top-int(.08*h))]=0
    mask[min(h,bottom+int(.035*h)):]=0
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((13,13),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return [], edges
    c = max(contours,key=cv2.contourArea)
    x,y,bw,bh = cv2.boundingRect(c)
    if bw < .45*w or bh < .20*h or bw*bh > .85*w*h: return [],edges
    paper = np.zeros_like(mask)
    cv2.drawContours(paper,[c],-1,255,-1)
    # Estimate horizontal extent using the upper-middle paper band,
    # away from the sleeve and pointing hand.
    col_coverage=(paper[top+int(.15*(bottom-top)):top+int(.55*(bottom-top))]>0).mean(axis=0)
    cols=np.flatnonzero(col_coverage>.65)
    if len(cols)>.45*w:
        x=int(cols[0]); bw=int(cols[-1])-x+1
    mid = x+bw//2
    # Fit the top and bottom page boundaries independently, allowing a curved spine.
    quads=[]
    for a,b in [(x,mid),(mid,x+bw-1)]:
        def boundary(left,right):
            tops=[]; bottoms=[]
            for col in range(max(0,left),min(w,right)):
                ys=np.flatnonzero(paper[:,col])
                if len(ys) > .35*bh:
                    tops.append(ys[0]); bottoms.append(ys[-1])
            if not tops: return None
            return float(np.median(tops)),float(min(np.median(bottoms),bottom+int(.018*h)))
        margin=max(3,int((b-a)*.09))
        left=boundary(a+margin,a+2*margin)
        right=boundary(b-2*margin,b-margin)
        if left is None or right is None: return [],edges
        q=np.float32([[a,left[0]],[b,right[0]],[b,right[1]],[a,left[1]]])
        quads.append(q)
    return quads,edges

def warp_page(frame, quad):
    dst=np.float32([[0,0],[PAGE_WIDTH-1,0],[PAGE_WIDTH-1,PAGE_HEIGHT-1],[0,PAGE_HEIGHT-1]])
    H=cv2.getPerspectiveTransform(quad.astype(np.float32),dst)
    return cv2.warpPerspective(frame,H,(PAGE_WIDTH,PAGE_HEIGHT),
                               flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE),H

def sharpness(page):
    h,w = page.shape[:2]
    body = page[h//16:9*h//10,w//12:-w//12]
    return cv2.Laplacian(cv2.cvtColor(body,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()

def _row_correction(gray):
    """Estimate a smooth vertical displacement from the baselines of long rows."""
    h,w = gray.shape
    ink = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV,41,23)
    joined = cv2.dilate(ink,np.ones((5,max(3,w//36)),np.uint8))
    contours,_ = cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for contour in contours:
        x,y,bw,bh = cv2.boundingRect(contour)
        if bw < .30*w or not .007*h < bh < .065*h or y < .025*h or y+bh > .95*h:
            continue
        # Sample the lower part of the letters in small horizontal intervals.
        # Descenders and punctuation should not determine the baseline.
        mask = np.zeros((bh,bw),np.uint8)
        cv2.drawContours(mask,[contour],-1,255,-1,offset=(-x,-y))
        iy,ix = np.nonzero(mask & ink[y:y+bh,x:x+bw])
        samples = []
        bins = ix//(w//20)
        for k in np.unique(bins):
            use = bins == k
            if use.sum() >= 40:
                samples.append((x+ix[use].mean(),y+np.percentile(iy[use],90)))
        if len(samples) >= 6:
            rows.append(np.array(samples))
    if len(rows) < 3:
        return None

    # Fit a cubic across the width. The tilt can be different at the top,
    # center and bottom. Only fit that variation on a well populated page.
    varying = len(rows) >= 10 and np.ptp([r[:,1].mean() for r in rows]) > .55*h
    equations = []
    for row in rows:
        u = 2*row[:,0]/w-1
        terms = np.column_stack((u,u**2,u**3))
        if varying:
            v = 2*row[:,1].mean()/h-1
            terms = np.column_stack((terms,terms*v,terms*v*v))
        eq = np.column_stack((terms,row[:,1]))
        equations.append(eq-eq.mean(axis=0))
    eq = np.vstack(equations)
    A,b = eq[:,:-1],eq[:,-1]
    keep = np.ones(len(b),bool)
    for _ in range(3):
        coeff = np.linalg.lstsq(A[keep],b[keep],rcond=None)[0]
        keep = np.abs(A@coeff-b) < .003*h
        if keep.mean() < .65:
            return None
    u = np.linspace(-1,1,w,dtype=np.float32)
    basis = np.stack((u,u**2,u**3))
    correction = np.zeros((3,w),np.float32)
    correction[:len(coeff)//3] = coeff.reshape(-1,3)@basis
    a,b,c = correction
    if max(np.max(np.abs(a+b*v+c*v*v)) for v in (-1,0,1)) > .06*h:
        return None
    return correction

def flatten_page(page):
    gray = cv2.cvtColor(page,cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    correction = _row_correction(gray)
    if correction is not None:
        a,b,c = correction
        x,y = np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        v = 2*y/h-1
        gray = cv2.remap(gray,x,y+a+v*(b+v*c),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    # Estimate the paper brightness locally to compensate for gutter shadows.
    background = cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((29,29),np.uint8))
    background = cv2.GaussianBlur(background,(31,31),0)
    clean = cv2.divide(gray,background,scale=255)
    blurred = cv2.GaussianBlur(clean,(0,0),1.2)
    clean = cv2.addWeighted(clean,2.2,blurred,-.85,-77)
    # Suppress the thin strips of table and page edges left by the warp.
    clean[:h//32] = clean[-h//32:] = 255
    clean[:,:w//32] = clean[:,-w//32:] = 255
    return cv2.cvtColor(clean,cv2.COLOR_GRAY2BGR),correction

def flatten_point(point,correction):
    if correction is None:
        return point
    x,y = point
    a,b,c = correction[:,np.clip(round(x),0,correction.shape[1]-1)]
    # Invert the same output-to-source sampling used by cv2.remap.
    flat = y
    for _ in range(4):
        v = 2*flat/PAGE_HEIGHT-1
        flat = y-a-v*(b+v*c)
    return x,flat

def transform_point(H, point):
    return cv2.perspectiveTransform(np.float32([[point]]),H)[0,0]

ORB=cv2.ORB_create(nfeatures=2200)
MATCHER=cv2.BFMatcher(cv2.NORM_HAMMING)

def features(page):
    gray=cv2.cvtColor(page,cv2.COLOR_BGR2GRAY)
    small=cv2.resize(gray,(PAGE_WIDTH//2,PAGE_HEIGHT//2),interpolation=cv2.INTER_AREA)
    k,d=ORB.detectAndCompute(small,None)
    return np.float32([z.pt for z in k]).reshape(-1,2),d

def register(source, target):
    """Map current page onto stored page; reject weak or localized matches."""
    a,da=source; b,db=target
    if da is None or db is None or len(db)<2: return None,0
    pairs=MATCHER.knnMatch(da,db,k=2)
    good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance < .75*n.distance]
    if len(good)<22: return None,0
    src=np.float32([a[m.queryIdx] for m in good])
    dst=np.float32([b[m.trainIdx] for m in good])
    H,mask=cv2.findHomography(src,dst,cv2.RANSAC,4)
    if H is None or mask is None: return None,0
    ok=mask.ravel().astype(bool); count=int(ok.sum())
    if count<20 or count/len(good)<.45: return None,0
    spread=np.ptp(src[ok],axis=0)
    if spread[0]<150 or spread[1]<220: return None,0
    S=np.diag([2.,2.,1.])
    return S@H@np.linalg.inv(S),count
