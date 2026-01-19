import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from skimage.morphology import skeletonize


def soft_erode(img):
    if len(img.shape) == 4:
        p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
        return torch.min(p1, p2)
    elif len(img.shape) == 5:
        p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
        p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
        p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
        return torch.min(torch.min(p1, p2), p3)


def soft_dilate(img):
    if len(img.shape) == 4:
        return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
    elif len(img.shape) == 5:
        return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skel(img, iter_):
    img1 = soft_open(img)
    skel = F.gelu(img - img1)
    for j in range(iter_):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.gelu(img - img1)
        skel = skel + F.gelu(delta - skel * delta)
    return skel


def soft_dice(y_true, y_pred):
    smooth = 1
    intersection = torch.sum((y_true * y_pred))
    coeff = (2. * intersection + smooth) / (torch.sum(y_true) + torch.sum(y_pred) + smooth)
    return 1. - coeff


class soft_dice_cldice(nn.Module):
    def __init__(self, iter_=3, alpha=0.5, smooth=1.):
        super(soft_dice_cldice, self).__init__()
        self.iter = iter_
        self.smooth = smooth
        self.alpha = alpha

    def forward(self, y_true, y_pred):
        dice = soft_dice(y_true, y_pred)
        skel_pred = soft_skel(y_pred, self.iter)
        skel_true = soft_skel(y_true, self.iter)
        tprec = (torch.sum(torch.multiply(skel_pred, y_true)) + self.smooth) / (
                    torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(torch.multiply(skel_true, y_pred)) + self.smooth) / (
                    torch.sum(skel_true) + self.smooth)
        cl_dice = 1. - 2.0 * (tprec * tsens) / (tprec + tsens)
        return (1.0 - self.alpha) * dice + self.alpha * cl_dice


class FocalLoss(nn.Module):
    def __init__(self, gamma=2, alpha=None, ignore_index=255, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.CE_loss = nn.CrossEntropyLoss(
            reduction=reduction, ignore_index=ignore_index, weight=alpha)

    def forward(self, output, target):
        logpt = self.CE_loss(output, target)
        pt = torch.exp(-logpt)
        loss = ((1 - pt) ** self.gamma) * logpt
        if self.reduction == 'mean':
            return loss.mean()
        return loss.sum()


class BCELoss(nn.Module):
    def __init__(self, reduction="mean", pos_weight=1.0):
        pos_weight = torch.tensor(pos_weight).cuda()
        super(BCELoss, self).__init__()
        self.bce_loss = nn.BCEWithLogitsLoss(
            reduction=reduction, pos_weight=pos_weight)

    def forward(self, prediction, targets):
        return self.bce_loss(prediction, targets)


class CELoss(nn.Module):
    def __init__(self, weight=[1, 1], ignore_index=-100, reduction='mean'):
        super(CELoss, self).__init__()
        weight = torch.tensor(weight).cuda()
        self.CE = nn.CrossEntropyLoss(
            weight=weight, ignore_index=ignore_index, reduction=reduction)

    def forward(self, output, target):
        loss = self.CE(output, target.squeeze(1).long())
        return loss


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-8):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, prediction, target):
        prediction = torch.sigmoid(prediction)
        intersection = 2 * torch.sum(prediction * target) + self.smooth
        union = torch.sum(prediction) + torch.sum(target) + self.smooth
        loss = 1 - intersection / union
        return loss


class CE_DiceLoss(nn.Module):
    def __init__(self, reduction="mean", D_weight=0.5):
        super(CE_DiceLoss, self).__init__()
        self.DiceLoss = DiceLoss()
        self.BCELoss = BCELoss(reduction=reduction)
        self.D_weight = D_weight

    def forward(self, prediction, targets):
        return self.D_weight * self.DiceLoss(prediction, targets) + (1 - self.D_weight) * self.BCELoss(prediction,
                                                                                                       targets)


class TverskyLoss(nn.Module):
    """Tversky Loss - 可调节FP和FN的权重，对血管分割更友好"""
    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-8):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha  # FP权重
        self.beta = beta    # FN权重，beta > alpha 更关注漏检
        self.smooth = smooth

    def forward(self, prediction, target):
        prediction = torch.sigmoid(prediction)
        prediction = prediction.view(-1)
        target = target.view(-1)
        
        TP = (prediction * target).sum()
        FP = ((1 - target) * prediction).sum()
        FN = (target * (1 - prediction)).sum()
        
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return 1 - tversky


class BCE_Tversky_Loss(nn.Module):
    """BCE + Tversky组合损失，更适合血管分割"""
    def __init__(self, reduction="mean", tversky_weight=0.5, alpha=0.3, beta=0.7):
        super(BCE_Tversky_Loss, self).__init__()
        self.TverskyLoss = TverskyLoss(alpha=alpha, beta=beta)
        self.BCELoss = BCELoss(reduction=reduction)
        self.tversky_weight = tversky_weight

    def forward(self, prediction, targets):
        return self.tversky_weight * self.TverskyLoss(prediction, targets) + \
               (1 - self.tversky_weight) * self.BCELoss(prediction, targets)


class TPCLoss(nn.Module):
    """
    Topology-Preserving Connectivity (TPC) Loss for vessel segmentation.
    Combines three components:
    1. BCE Loss (lambda_bce) - standard pixel-wise supervision
    2. Skeleton Increment Loss (lambda_skel) - centerline-focused supervision
    3. Topology Loss (lambda_topo) - tolerant clDice + constrained EMST rectification
    """
    def __init__(self, 
                 lambda_bce=0.8,      # weight for standard BCE loss (DOMINANT)
                 lambda_skel=0.1,     # weight for skeleton increment loss (mild)
                 lambda_topo=0.1,     # weight for topology loss (very mild)
                 tolerance_radius=1,   # tolerance radius for clDice (pixels)
                 cldice_iter=3,        # iterations for soft skeleton extraction
                 warmup_epochs=20,     # epochs before enabling topology loss (extended)
                 enable_emst=False,    # disable EMST by default to avoid CUDA issues
                 reduction="mean",
                 use_fast_skeleton=True):  # use fast GPU-based skeleton extraction
        super(TPCLoss, self).__init__()
        self.lambda_bce = lambda_bce
        self.lambda_skel = lambda_skel
        self.lambda_topo = lambda_topo
        self.tolerance_radius = tolerance_radius
        self.cldice_iter = cldice_iter
        self.warmup_epochs = warmup_epochs
        self.enable_emst = enable_emst
        self.reduction = reduction
        self.use_fast_skeleton = use_fast_skeleton
        self.current_epoch = 0
        
        self.bce_loss = nn.BCEWithLogitsLoss(reduction=reduction)
        self.bce_loss_none = nn.BCEWithLogitsLoss(reduction='none')
        
    def set_epoch(self, epoch):
        """Set current epoch for warm-up control"""
        self.current_epoch = epoch
    
    def soft_dilate(self, img, radius=1):
        """Soft dilation for tolerance"""
        kernel_size = 2 * radius + 1
        return F.max_pool2d(img, kernel_size, stride=1, padding=radius)
    
    def extract_skeleton_fast(self, mask_tensor):
        """
        Fast GPU-based skeleton extraction using morphological operations.
        Args:
            mask_tensor: binary mask (H, W) tensor on GPU
        Returns:
            skeleton tensor (H, W)
        """
        # Simple approximation: use erosion to get medial axis
        kernel_size = 3
        padding = kernel_size // 2
        
        # Add batch and channel dimensions for pooling
        mask_4d = mask_tensor.unsqueeze(0).unsqueeze(0)
        
        # Single erosion (more conservative to avoid empty skeleton)
        eroded = -F.max_pool2d(-mask_4d, kernel_size, stride=1, padding=padding)
        
        # Skeleton as boundary: original - eroded
        skeleton = mask_4d - eroded
        skeleton = torch.clamp(skeleton * 3.0, 0, 1)  # Amplify and clamp
        
        # Remove dimensions
        skeleton = skeleton.squeeze(0).squeeze(0)
        
        # Ensure skeleton is not empty (fallback to dilated mask)
        if skeleton.sum() < 5:
            skeleton = (mask_tensor > 0.5).float() * 0.3
        
        return skeleton
    
    def extract_skeleton(self, mask):
        """
        Extract skeleton from binary mask using morphological thinning.
        Args:
            mask: binary mask (H, W) numpy array
        Returns:
            skeleton: binary skeleton (H, W) numpy array
        """
        if mask.sum() < 10:  # too few pixels
            return np.zeros_like(mask)
        try:
            skeleton = skeletonize(mask > 0.5).astype(np.float32)
            return skeleton
        except:
            return np.zeros_like(mask)
    
    def soft_skeletonize(self, pred):
        """
        Differentiable soft skeletonization using morphological operations.
        Args:
            pred: predicted probability map (B, 1, H, W)
        Returns:
            soft skeleton (B, 1, H, W)
        """
        # Use max pooling to simulate dilation, then subtract to get boundaries
        kernel_size = 3
        padding = kernel_size // 2
        
        # Erosion approximation
        eroded = -F.max_pool2d(-pred, kernel_size, stride=1, padding=padding)
        
        # Skeleton as difference between original and eroded
        skeleton = pred - eroded
        
        # Apply threshold to focus on centerlines
        skeleton = torch.clamp(skeleton * 5.0, 0, 1)
        
        return skeleton
    
    def compute_emst(self, skeleton):
        """
        Compute Euclidean Minimum Spanning Tree to connect skeleton endpoints.
        Args:
            skeleton: binary skeleton (H, W) numpy array
        Returns:
            rectified skeleton with connected endpoints
        """
        skeleton_copy = skeleton.copy()
        
        # Find skeleton pixels
        coords = np.argwhere(skeleton > 0.5)
        if len(coords) < 2:
            return skeleton_copy
        
        # Find endpoints (pixels with only 1 neighbor)
        endpoints = []
        for coord in coords:
            y, x = coord
            neighbors = 0
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < skeleton.shape[0] and 0 <= nx < skeleton.shape[1]:
                        if skeleton[ny, nx] > 0.5:
                            neighbors += 1
            if neighbors == 1:
                endpoints.append([y, x])
        
        # If we have multiple disconnected endpoints, connect them
        if len(endpoints) >= 2:
            endpoints = np.array(endpoints)
            
            # Compute pairwise distances
            distances = squareform(pdist(endpoints, metric='euclidean'))
            
            # Compute MST
            mst = minimum_spanning_tree(distances).toarray()
            
            # Draw lines between connected endpoints
            for i in range(len(endpoints)):
                for j in range(i + 1, len(endpoints)):
                    if mst[i, j] > 0 or mst[j, i] > 0:
                        # Draw line from endpoint i to j
                        y1, x1 = endpoints[i]
                        y2, x2 = endpoints[j]
                        
                        # Bresenham's line algorithm
                        num_points = max(abs(y2 - y1), abs(x2 - x1)) + 1
                        ys = np.linspace(y1, y2, num_points).astype(int)
                        xs = np.linspace(x1, x2, num_points).astype(int)
                        
                        for y, x in zip(ys, xs):
                            if 0 <= y < skeleton.shape[0] and 0 <= x < skeleton.shape[1]:
                                skeleton_copy[y, x] = 1.0
        
        return skeleton_copy
    
    def forward(self, prediction, target):
        """
        Args:
            prediction: raw logits (B, 1, H, W) or tuple of logits
            target: ground truth binary mask (B, 1, H, W)
        Returns:
            total_loss = lambda_bce * BCE + lambda_skel * Skel_Increment + lambda_topo * (tclDice + EMST)
        """
        # Handle case where prediction is a tuple (from deep supervision)
        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]
        
        pred_prob = torch.sigmoid(prediction)
        B, C, H, W = target.shape
        
        # 1. Standard BCE Loss
        loss_bce = self.bce_loss(prediction, target)
        
        # 2. Skeleton Increment Loss (only on skeleton regions)
        # Extract GT skeleton
        if self.use_fast_skeleton:
            skeleton_mask = torch.zeros_like(target)
            for b in range(B):
                skeleton_mask[b, 0] = self.extract_skeleton_fast(target[b, 0])
        else:
            skeleton_mask = torch.zeros_like(target)
            for b in range(B):
                gt_mask = target[b, 0].detach().cpu().numpy()
                gt_skeleton = self.extract_skeleton(gt_mask)
                gt_skeleton_tensor = torch.from_numpy(gt_skeleton).to(target.device)
                skeleton_mask[b, 0] = gt_skeleton_tensor
        
        # Skeleton increment: BCE only on skeleton pixels
        bce_raw = self.bce_loss_none(prediction, target)
        skel_sum = skeleton_mask.sum() + 1e-7
        loss_skel = (skeleton_mask * bce_raw).sum() / skel_sum
        
        # 3. Topology Loss (tolerant clDice + optional constrained EMST)
        loss_topo = torch.tensor(0.0, device=prediction.device)
        
        if self.current_epoch >= self.warmup_epochs:
            try:
                # 3a. Tolerant clDice
                # Extract soft skeleton from prediction
                skel_pred = soft_skel(pred_prob, self.cldice_iter)
                
                # Dilate target and prediction for tolerance
                target_dilated = self.soft_dilate(target, self.tolerance_radius)
                pred_dilated = self.soft_dilate(pred_prob, self.tolerance_radius)
                
                # Tolerant precision: skeleton_pred intersect with dilated_target
                tprec_num = torch.sum(skel_pred * target_dilated) + 1.0
                tprec_den = torch.sum(skel_pred) + 1.0
                tprec = torch.clamp(tprec_num / tprec_den, 0, 1)
                
                # Tolerant sensitivity: skeleton_gt intersect with dilated_pred
                tsens_num = torch.sum(skeleton_mask * pred_dilated) + 1.0
                tsens_den = torch.sum(skeleton_mask) + 1.0
                tsens = torch.clamp(tsens_num / tsens_den, 0, 1)
                
                # Tolerant clDice
                tclDice = 2.0 * (tprec * tsens) / (tprec + tsens + 1e-7)
                loss_tclDice = 1.0 - tclDice
                
                # 3b. Constrained EMST rectification (optional, disabled by default)
                loss_emst = torch.tensor(0.0, device=prediction.device)
                if self.enable_emst:
                    try:
                        # Only compute for first sample to save time and avoid CUDA issues
                        skel_pred_np = skel_pred[0, 0].detach().cpu().numpy()
                        admissible_region = (pred_dilated[0, 0] > 0.5).detach().cpu().numpy().astype(np.uint8)
                        
                        # Compute constrained EMST with safety checks
                        skel_rect = self.compute_constrained_emst(skel_pred_np, admissible_region)
                        
                        if skel_rect is not None and skel_rect.sum() > 0:
                            skel_rect_tensor = torch.from_numpy(skel_rect).float().to(prediction.device)
                            skel_pred_clamp = torch.clamp(skel_pred[0, 0], 1e-7, 1-1e-7)
                            loss_emst = -torch.sum(skel_rect_tensor * torch.log(skel_pred_clamp)) / (skel_rect_tensor.sum() + 1e-7)
                    except Exception as e:
                        loss_emst = torch.tensor(0.0, device=prediction.device)
                
                # Combine topology losses (clDice dominant, EMST very mild)
                loss_topo = loss_tclDice + 0.05 * loss_emst
            except Exception as e:
                # If any topology computation fails, just use zero
                loss_topo = torch.tensor(0.0, device=prediction.device)
        
        # Total loss
        total_loss = (self.lambda_bce * loss_bce + 
                     self.lambda_skel * loss_skel + 
                     self.lambda_topo * loss_topo)
        
        return total_loss
    
    def compute_constrained_emst(self, skeleton, admissible_region):
        """
        Compute EMST only within admissible region to avoid unrealistic connections.
        Args:
            skeleton: predicted skeleton (H, W) numpy array
            admissible_region: binary mask (H, W) defining valid connection region
        Returns:
            rectified skeleton with connected endpoints, or None if fails
        """
        try:
            skeleton_copy = skeleton.copy()
            
            # Safety check
            if skeleton.sum() < 5 or admissible_region.sum() < 10:
                return None
            
            # Find skeleton pixels
            coords = np.argwhere(skeleton > 0.3)
            if len(coords) < 2:
                return None
            
            # Limit number of coords to avoid memory issues
            if len(coords) > 500:
                coords = coords[::len(coords)//500]  # Subsample
            
            # Find endpoints (pixels with only 1 neighbor)
            endpoints = []
            for coord in coords:
                y, x = coord
                neighbors = 0
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < skeleton.shape[0] and 0 <= nx < skeleton.shape[1]:
                            if skeleton[ny, nx] > 0.3:
                                neighbors += 1
                if neighbors == 1:
                    endpoints.append([y, x])
            
            # Connect endpoints using MST, but only draw lines within admissible region
            if len(endpoints) >= 2 and len(endpoints) <= 50:  # Limit endpoints to avoid explosion
                endpoints = np.array(endpoints)
                distances = squareform(pdist(endpoints, metric='euclidean'))
                mst = minimum_spanning_tree(distances).toarray()
                
                for i in range(len(endpoints)):
                    for j in range(i + 1, len(endpoints)):
                        if mst[i, j] > 0 or mst[j, i] > 0:
                            y1, x1 = endpoints[i]
                            y2, x2 = endpoints[j]
                            
                            # Only connect if distance is reasonable
                            dist = np.sqrt((y2-y1)**2 + (x2-x1)**2)
                            if dist > 100:  # Skip very long connections
                                continue
                            
                            # Draw line only through admissible region
                            num_points = int(min(dist + 1, 100))  # Limit points
                            ys = np.linspace(y1, y2, num_points).astype(int)
                            xs = np.linspace(x1, x2, num_points).astype(int)
                            
                            for y, x in zip(ys, xs):
                                if 0 <= y < skeleton.shape[0] and 0 <= x < skeleton.shape[1]:
                                    # Only connect if within admissible region
                                    if admissible_region[y, x] > 0:
                                        skeleton_copy[y, x] = 1.0
            
            return skeleton_copy
        except Exception as e:
            return None
