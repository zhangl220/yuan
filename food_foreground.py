"""Refine coarse visual food outlines using image edges; never changes nutrition."""
import base64
import io
from PIL import Image


def refine_food_foreground(image_url, scene):
    import cv2
    import numpy as np
    outlines=scene.get('food_regions')
    if not outlines:
        return scene
    image=Image.open(io.BytesIO(base64.b64decode(image_url.split(',',1)[-1]))).convert('RGB')
    image.thumbnail((640,640))
    rgb=np.asarray(image);height,width=rgb.shape[:2]
    coarse=np.zeros((height,width),np.uint8)
    cv2.fillPoly(coarse,[np.array([[round(x*width),round(y*height)] for x,y in polygon],np.int32)
                         for polygon in outlines],1)
    outside=cv2.distanceTransform(1-coarse,cv2.DIST_L2,5)
    inside=cv2.distanceTransform(coarse,cv2.DIST_L2,5)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    texture=cv2.blur(np.abs(cv2.Laplacian(gray,cv2.CV_32F)),(9,9))
    size=min(width,height)
    mask=np.where(coarse,cv2.GC_PR_FGD,cv2.GC_PR_BGD).astype(np.uint8)
    mask[(outside>size*.16)&(hsv[:,:,1]<100)]=cv2.GC_BGD
    # White food inside the supplied silhouette must not become ceramic.
    mask[(coarse==0)&(hsv[:,:,1]<16)&(hsv[:,:,2]>215)]=cv2.GC_BGD
    mask[inside>size*.06]=cv2.GC_FGD
    # Preserve detailed food peaks cropped out by a coarse polygon, but do not
    # promote the smooth, defocused background merely for sharing food colours.
    nearby=outside<size*.40
    mask[nearby&(hsv[:,:,1]>110)&(hsv[:,:,2]>50)&(texture>4)]=cv2.GC_FGD
    warm=(rgb[:,:,0].astype(float)>rgb[:,:,1]*1.03)&(rgb[:,:,1].astype(float)>rgb[:,:,2]*1.02)
    # Pale cooked meat has softer texture than peppers/vegetables; requiring
    # the same sharpness would erase it when a coarse outline misses the edge.
    mask[nearby&warm&(hsv[:,:,1]>25)&(texture>1.8)]=cv2.GC_FGD
    # A coarse outline can also admit defocused objects behind the meal. Keep
    # smooth regions connected to the top image border as background when they
    # lie above and outside the semantic food outline. Saturated food peaks and
    # all white food inside the outline remain protected.
    top_limit=min(point[1] for polygon in outlines for point in polygon)
    backdrop=((coarse==0)&(np.arange(height)[:,None]<top_limit*height)&
              (hsv[:,:,1]<150)&(texture<2.5)).astype(np.uint8)
    _,backdrop_labels=cv2.connectedComponents(backdrop,connectivity=8)
    border_band=max(1,round(height*.05))
    border_labels=np.unique(backdrop_labels[:border_band][backdrop[:border_band]==1])
    if len(border_labels):
        mask[np.isin(backdrop_labels,border_labels)&(backdrop==1)]=cv2.GC_BGD
    excluded=np.zeros_like(coarse)
    if scene.get('non_food_regions'):
        cv2.fillPoly(excluded,[np.array([[round(x*width),round(y*height)] for x,y in polygon],np.int32)
                              for polygon in scene['non_food_regions']],1)
        mask[excluded==1]=cv2.GC_BGD
    if not np.any(mask==cv2.GC_BGD) or not np.any(mask==cv2.GC_FGD):
        return scene
    cv2.grabCut(rgb,mask,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),4,cv2.GC_INIT_WITH_MASK)
    food=((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(food,8)
    for label in range(1,count):
        region=labels==label
        if stats[label,cv2.CC_STAT_AREA]<max(6,width*height*.00012) or not np.any(coarse[region]):
            food[region]=0
    # Fill only tiny artefact holes, never large plate gaps or explicit exclusions.
    count,labels,stats,_=cv2.connectedComponentsWithStats(1-food,8)
    for label in range(1,count):
        left,top,w,h,area=stats[label]
        if left>0 and top>0 and left+w<width and top+h<height and area<width*height*.0002:
            food[labels==label]=1
    food[excluded==1]=0
    # A refinement that loses most supplied evidence is discarded.
    if food.sum()<coarse.sum()*.35:
        return scene
    scale=min(1,256/max(width,height))
    small=cv2.resize(food,(max(1,round(width*scale)),max(1,round(height*scale))),interpolation=cv2.INTER_NEAREST)
    flat=small.ravel();runs=[];previous=0;length=0
    for value in flat:
        if value==previous:
            length+=1
        else:
            runs.append(length);length=1;previous=int(value)
    runs.append(length)
    return {**scene,'foreground_mask':{'width':small.shape[1],'height':small.shape[0],'runs':runs},
            'source':'visual_outline_edge_refinement'}
