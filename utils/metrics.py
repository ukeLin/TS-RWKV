import numpy as np
import torch
import torch.nn.functional as F
import cv2
from sklearn.metrics import roc_auc_score
from skimage.morphology import skeletonize


class AverageMeter(object):
    def __init__(self):
        self.initialized = False
        self.val = None
        self.avg = None
        self.sum = None
        self.count = None

    def initialize(self, val, weight):
        self.val = val
        self.avg = val
        self.sum = np.multiply(val, weight)
        self.count = weight
        self.initialized = True

    def update(self, val, weight=1):
        if not self.initialized:
            self.initialize(val, weight)
        else:
            self.add(val, weight)

    def add(self, val, weight):
        self.val = val
        self.sum = np.add(self.sum, np.multiply(val, weight))
        self.count = self.count + weight
        self.avg = self.sum / self.count

    @property
    def value(self):
        return np.round(self.val, 4)

    @property
    def average(self):
        return np.round(self.avg, 4)


def soft_skel(img, iter_=3):
    """Soft skeletonization using morphological operations"""
    def soft_erode(img):
        if len(img.shape) == 4:
            p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
            p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
            return torch.min(p1, p2)
        elif len(img.shape) == 3:
            p1 = -F.max_pool2d(-img.unsqueeze(0), (3, 1), (1, 1), (1, 0)).squeeze(0)
            p2 = -F.max_pool2d(-img.unsqueeze(0), (1, 3), (1, 1), (0, 1)).squeeze(0)
            return torch.min(p1, p2)
    
    def soft_dilate(img):
        if len(img.shape) == 4:
            return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
        elif len(img.shape) == 3:
            return F.max_pool2d(img.unsqueeze(0), (3, 3), (1, 1), (1, 1)).squeeze(0)
    
    def soft_open(img):
        return soft_dilate(soft_erode(img))
    
    img1 = soft_open(img)
    skel = F.gelu(img - img1)
    for j in range(iter_):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.gelu(img - img1)
        skel = skel + F.gelu(delta - skel * delta)
    return skel


def compute_cldice(predict, target, iter_=3, smooth=1.0):
    """
    Compute clDice metric using the correct formula:
    Tprec(SP, VL) = |SP ∩ VL| / |SP|
    Tsens(SL, VP) = |SL ∩ VP| / |SL|
    clDice(VP, VL) = 2 * (Tprec * Tsens) / (Tprec + Tsens)
    """
    try:
        # Convert to torch tensors if needed
        if isinstance(predict, np.ndarray):
            predict = torch.from_numpy(predict).float()
        if isinstance(target, np.ndarray):
            target = torch.from_numpy(target).float()
        
        # Handle different input shapes
        if len(predict.shape) == 4:  # (B, C, H, W)
            predict = predict[0, 0]  # Take first batch and channel
        elif len(predict.shape) == 3:  # (C, H, W) or (H, W, C)
            if predict.shape[0] == 1:  # (1, H, W)
                predict = predict[0]
            else:  # (H, W, 1)
                predict = predict[:, :, 0]
        elif len(predict.shape) == 2:  # (H, W)
            pass  # Already correct
        
        if len(target.shape) == 4:
            target = target[0, 0]
        elif len(target.shape) == 3:
            if target.shape[0] == 1:
                target = target[0]
            else:
                target = target[:, :, 0]
        elif len(target.shape) == 2:
            pass
        
        # Convert to binary masks for skeletonization
        pred_binary = (predict > 0.5).cpu().numpy().astype(np.uint8)
        target_binary = (target > 0.5).cpu().numpy().astype(np.uint8)
        
        # Extract skeletons using skimage
        SP = skeletonize(pred_binary).astype(np.float32)  # Skeleton from predicted mask
        SL = skeletonize(target_binary).astype(np.float32)  # Skeleton from ground truth mask
        
        # Convert back to torch tensors
        SP = torch.from_numpy(SP)
        SL = torch.from_numpy(SL)
        
        # Calculate Tprec: |SP ∩ VL| / |SP|
        intersection_prec = torch.sum(SP * target)
        tprec = (intersection_prec + smooth) / (torch.sum(SP) + smooth)
        
        # Calculate Tsens: |SL ∩ VP| / |SL|
        intersection_sens = torch.sum(SL * predict)
        tsens = (intersection_sens + smooth) / (torch.sum(SL) + smooth)
        
        # Calculate clDice: 2 * (Tprec * Tsens) / (Tprec + Tsens)
        cldice = 2.0 * (tprec * tsens) / (tprec + tsens + smooth)
        
        return float(cldice)
        
    except Exception as e:
        # If computation fails, return 0.0
        print(f"clDice computation error: {e}")
        return 0.0


def get_metrics(predict, target, threshold=None, predict_b=None):
    # Handle case where predict is a tuple (from deep supervision)
    if isinstance(predict, (tuple, list)):
        predict = predict[0]
    
    # Keep original shape for clDice calculation
    predict_orig = torch.sigmoid(predict).cpu().detach().numpy()
    if torch.is_tensor(target):
        target_orig = target.cpu().detach().numpy()
    else:
        target_orig = target
    
    # Flatten for other metrics
    predict = predict_orig.flatten()
    target = target_orig.flatten()
    
    # Handle case where only one class is present
    try:
        auc = roc_auc_score(target, predict)
    except ValueError:
        auc = 0.5  # Default value when AUC cannot be computed
    if predict_b is not None:
        predict_b = predict_b.flatten()
    else:
        predict_b = np.where(predict >= threshold, 1, 0)
    tp = (predict_b * target).sum()
    tn = ((1 - predict_b) * (1 - target)).sum()
    fp = ((1 - target) * predict_b).sum()
    fn = ((1 - predict_b) * target).sum()
    eps = 1e-7
    acc = (tp + tn) / (tp + fp + fn + tn + eps)
    pre = tp / (tp + fp + eps)
    sen = tp / (tp + fn + eps)
    spe = tn / (tn + fp + eps)
    iou = tp / (tp + fp + fn + eps)
    f1 = 2 * pre * sen / (pre + sen + eps)
    
    # Calculate clDice for tubular structure connectivity
    # Use original shape for skeletonization
    cldice = compute_cldice(predict_orig, target_orig)
    
    return {
        "AUC": np.round(auc, 4),
        "F1": np.round(f1, 4),
        "Acc": np.round(acc, 4),
        "Sen": np.round(sen, 4),
        "Spe": np.round(spe, 4),
        "pre": np.round(pre, 4),
        "IOU": np.round(iou, 4),
        "clDice": np.round(cldice, 4),
    }


def count_connect_component(predict, target, threshold=None, connectivity=8):
    if threshold != None:
        predict = torch.sigmoid(predict).cpu().detach().numpy()
        predict = np.where(predict >= threshold, 1, 0)
    if torch.is_tensor(target):
        target = target.cpu().detach().numpy()
    pre_n, _, _, _ = cv2.connectedComponentsWithStats(np.asarray(
        predict, dtype=np.uint8)*255, connectivity=connectivity)
    gt_n, _, _, _ = cv2.connectedComponentsWithStats(np.asarray(
        target, dtype=np.uint8)*255, connectivity=connectivity)
    return pre_n/gt_n
