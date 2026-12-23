"""Generate local PNG reports using only OpenCV and NumPy."""
import cv2
import numpy as np

INK = (57, 39, 21)
TEAL = (133, 126, 0)
ORANGE = (46, 101, 205)
WHITE = (255, 255, 255)


def canvas(height):
    return np.full((height, 1100, 3), 255, np.uint8)


def text(img, label, x, y, size=.65, color=INK, bold=1):
    cv2.putText(img, str(label), (x,y), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, bold, cv2.LINE_AA)


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def matrix(summary):
    m = summary["pooled"]
    img = canvas(560)
    text(img,"Lamp state  /  Confusion matrix",40,53,1,INK,2)
    text(img,f"{summary['mode']}    |    {m['n']} held-out crops    |    Positive class: ON",40,92)
    for i, label in enumerate(["OFF","ON"]):
        text(img, "Pred. "+label, 200+i*200,155)
        text(img, "True "+label, 34,250+i*146)
    for i, key in enumerate(["TN","FP","FN","TP"]):
        x,y = 150+i%2*200,175+i//2*146
        cv2.rectangle(img,(x,y),(x+194,y+140), TEAL if key[0]=="T" else ORANGE,-1)
        text(img,key,x+16,y+34,.62,WHITE)
        text(img,m[key],x+62,y+98,1.38,WHITE,2)
    for i, name in enumerate(["accuracy","precision","recall","f1"]):
        val=m[name]
        text(img,name.title(),650,218+i*68,.8)
        text(img,"N/A" if val is None else f"{val:.2%}",886,218+i*68,.9,TEAL,2)
    text(img,"Each prediction uses a threshold fitted on other rooms.",40,520)
    return img


def histograms(folds, predictions):
    img=canvas(124+len(folds)*345)
    text(img,"Mean grayscale intensity  /  Held-out crops",40,55,1,INK,2)
    text(img,"OFF",42,96,.7,TEAL,2)
    text(img,"ON",116,96,.7,ORANGE,2)
    text(img,"Bar height = count   |   Bin width = 8   |   Line = training threshold",206,96,.58)
    for i, fold in enumerate(folds):
        y=124+345*i
        t=fold["threshold"]
        text(img,f"Holdout: {fold['fold']}     n = {fold['n']}     threshold = {t:.2f}",42,y+24,.68,INK,2)
        group=[r for r in predictions if r["fold"]==fold["fold"]]
        hist=[np.histogram([r["mean_gray"] for r in group if r["decision"]==label],
                           bins=32,range=(0,256))[0] for label in ["OFF","ON"]]
        step=max(1,int(np.ceil(np.max(hist)/4)))
        bottom=y+271
        for j in range(5):
            h=bottom-j*52
            cv2.line(img,(82,h),(1042,h),(230,227,224))
            text(img,j*step,32,h+5,.5)
        for k, series in enumerate(hist):
            for j,count in enumerate(series):
                if count:
                    x=82+30*j+k*14
                    cv2.rectangle(img,(x,bottom-round(count*52/step)),(x+12,bottom),
                                  [TEAL,ORANGE][k],-1)
        for j in range(9):
            text(img,min(255,j*32),74+j*120,bottom+27,.52)
        x=82+round(960*t/256)
        cv2.line(img,(x,y+46),(x,bottom),INK,2)
    return img


def gallery(hard, folders):
    img=canvas(140+170*max(1,(min(12,len(hard))+2)//3))
    text(img,"Hard negatives  /  OFF predicted ON",32,46,.98,INK,2)
    text(img,f"{len(hard)} false positives. Showing up to 12 ranked by brightness above threshold.",32,85)
    if not hard:
        text(img,"No false positives in this evaluation.",32,180)
    for i,r in enumerate(hard[:12]):
        crop=cv2.imread(str(folders[r["batch"]-1]/r["path"]))
        h,w=crop.shape[:2]
        scale=min(316/w,88/h)
        a,b=max(1,round(w*scale)),max(1,round(h*scale))
        x,y=30+i%3*356,112+i//3*170
        left,top=x+(316-a)//2,y+(88-b)//2
        img[top:top+b,left:left+a]=cv2.resize(crop,(a,b))
        text(img,f"{r['room']}   {r['crop_id']}",x,y+113,.53)
        text(img,f"Gray {r['mean_gray']:.1f}   |   Cut {r['threshold']:.1f}   |   +{r['margin']:.1f}",x,y+138,.51,ORANGE)
    return img


def plot_results(dest, folds, predictions, summary, hard, folders):
    save(dest/"confusion_matrix.png",matrix(summary))
    save(dest/"brightness_distribution.png",histograms(folds,predictions))
    save(dest/"hard_negatives.png",gallery(hard,folders))

