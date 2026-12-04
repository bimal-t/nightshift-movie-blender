"""sheet.py out.png img... : tile frames into a labelled contact sheet (4 across)"""
import sys, cv2, numpy as np, os
out, files = sys.argv[1], sorted(sys.argv[2:])
ims = []
for f in files:
    im = cv2.imread(f); im = cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1])))
    cv2.putText(im, os.path.basename(f)[:-4], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    ims.append(im)
while len(ims) % 4: ims.append(np.zeros_like(ims[0]))
rows = [np.hstack(ims[i:i + 4]) for i in range(0, len(ims), 4)]
cv2.imwrite(out, np.vstack(rows))
